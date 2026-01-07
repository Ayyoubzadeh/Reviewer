#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script to analyze articles using Ollama local GPT-OSS model
and create a CSV file with Title, Status, and دلیل حذف columns
"""

import re
import csv
import json
import requests
import time
import threading
from typing import List, Dict, Optional

# Try to import Flask for web GUI
try:
    from flask import Flask, render_template, jsonify, request
    try:
        from flask_cors import CORS
    except ImportError:
        # flask-cors is optional, create a dummy CORS class
        class CORS:
            def __init__(self, app):
                pass
    GUI_AVAILABLE = True
except ImportError:
    GUI_AVAILABLE = False
    Flask = None
    CORS = None

# Ollama API configuration
OLLAMA_BASE_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gpt-oss:20b"

# Research criteria
RESEARCH_QUESTION = """سوال پژوهش: نظرات و دیدگاه کاربران در مورد بکارگیری هوش مصنوعی مولد و مدل‌های زبانی بزرگ در زمینه آموزش پزشکی شامل چه چیزهایی بوده و به چه شکل است؟"""

#POPULATION = """A) Professional, Faculty, Teachers, Medical Faculty Members, Medical Teachers, Medical Education, Medical Teaching, Learner, Educator, Curriculum, Evidence-Based Medicine, Medical School, Medical Training, Medical Education Assessment, Medical Examination"""

#CONCEPT = """B) Challenges, Barriers, Limitations, Opportunities, Advantages, Ethical Framework, Instructions, Boundary, Ethical, Ethics, View, Opinion, Viewpoint, Perspective, Belief, Thought, Standpoint, Faculty Perceptions, Consideration, Interview"""

#CONTEXT = """D) Artificial Intelligence, Large Language Models, LLMs, Chat GPT, GPT, AI Models, Generative AI, Generative Language Model, Machine Learning"""


def parse_articles(file_path: str) -> List[Dict[str, str]]:
    """
    Parse articles.txt file and extract title and content for each article.
    
    Returns a list of dictionaries with 'title' and 'content' keys.
    """
    articles = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    current_article = None
    current_content = []
    
    for i, line in enumerate(lines):
        stripped = line.strip()
        
        # Check if line is a citation (starts with author name pattern)
        # Pattern: Author, et al. (Year). "Title." Journal
        # Also handle cases with single author: Author and Author (Year). "Title."
        # Use a more flexible pattern that finds (Year). "Title"
        citation_pattern = r'\((\d{4})\)\.\s+"([^"]+)"'
        match = re.search(citation_pattern, stripped)
        
        if match:
            # Save previous article if exists
            if current_article:
                current_article['content'] = '\n'.join(current_content).strip()
                if current_article['content']:  # Only add if has content
                    articles.append(current_article)
            
            # Start new article
            title = match.group(2)  # Title is now group 2
            current_article = {
                'title': title,
                'content': ''
            }
            current_content = []
        elif current_article:
            # Content lines (may start with tab or be indented)
            if stripped:  # Skip empty lines
                # Remove leading tabs/spaces but keep some structure
                cleaned = line.lstrip('\t').strip()
                if cleaned:
                    current_content.append(cleaned)
    
    # Don't forget the last article
    if current_article:
        current_article['content'] = '\n'.join(current_content).strip()
        if current_article['content']:  # Only add if has content
            articles.append(current_article)
    
    return articles


def call_ollama(prompt: str, max_retries: int = 3) -> Optional[str]:
    """
    Call Ollama API to generate response.
    
    Args:
        prompt: The prompt to send to the model
        max_retries: Maximum number of retry attempts
    
    Returns:
        Generated response text or None if failed
    """
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(
                OLLAMA_BASE_URL,
                json=payload,
                timeout=120  # 2 minutes timeout
            )
            response.raise_for_status()
            result = response.json()
            return result.get('response', '').strip()
        except requests.exceptions.RequestException as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # Exponential backoff
            else:
                print(f"Failed to get response after {max_retries} attempts")
                return None
    
    return None


def analyze_article(title: str, content: str) -> Dict[str, str]:
    """
    Analyze an article using Ollama to determine Status, دلیل حذف, and detailed reason.
    
    Returns a dictionary with 'status', 'reason', and 'detailed_reason' keys.
    """
    # Limit content to avoid token limits (keep first 2000 characters)
    content_limited = content[:2000] if len(content) > 2000 else content
    
    prompt = f"""You are a research assistant screen title and abstract of papers for a scoping review.

Research Question (in Persian):
{RESEARCH_QUESTION}

Paper to Evaluate:
Title: {title}
Abstract: {content_limited}

Task: Determine if this paper should be included based on whether it addresses researchers' opinions/viewpoints about using generative AI and large language models in medical education.

Provide your answer as JSON only:
{{
    "status": "Include" or "Maybe" or "Exclude",
    "reason": "",
    "detailed_reason": ""
}}

Status Guidelines:
- "Include": Paper directly presents researchers' opinions/viewpoints on generative AI/LLMs in medical education
- "Maybe": Paper is related but may not fully address opinions/viewpoints
- "Exclude": Paper does not address the research question

If status is "Exclude", set reason to one of these EXACT strings:
- "کاملا غیر مرتبط"
- "تاحدودی مرتبط - قابل بررسی بیشتر"  
- "نزدیک بودن موضوع اما نداشتن ارتباط با اهداف ما"

If status is "Include" or "Maybe", set reason to empty string "".

For detailed_reason, provide a detailed explanation (in Persian) explaining why this paper was included/excluded/maybe. This should explain:
- How the paper relates to the research question
- Specific details from the paper that support your decision
- Any relevant considerations

Respond with ONLY the JSON object, no other text."""

    max_retries = 3
    last_error = None
    
    for attempt in range(max_retries):
        response = call_ollama(prompt)
        
        if not response:
            if attempt < max_retries - 1:
                print(f"  Warning: No response from Ollama (attempt {attempt + 1}/{max_retries}), retrying...")
                time.sleep(1)  # Wait before retry
                continue
            else:
                print(f"  Warning: No response from Ollama after {max_retries} attempts for article: {title[:50]}...")
                return {
                    'status': 'Maybe',
                    'reason': '',
                    'detailed_reason': 'No response from Ollama API after retries'
                }
        
        # Try to extract JSON from response
        try:
            # Look for JSON object in the response (handle nested braces)
            json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                result = json.loads(json_str)
                status = result.get('status', 'Maybe').strip()
                reason = result.get('reason', '').strip()
                detailed_reason = result.get('detailed_reason', '').strip()
                
                # Validate status
                if status not in ['Exclude', 'Include', 'Maybe']:
                    print(f"  Warning: Invalid status '{status}', defaulting to 'Maybe'")
                    status = 'Maybe'
                
                # Validate reason if Exclude
                if status == 'Exclude':
                    valid_reasons = [
                        'کاملا غیر مرتبط',
                        'تاحدودی مرتبط - قابل بررسی بیشتر',
                        'نزدیک بودن موضوع اما نداشتن ارتباط با اهداف ما'
                    ]
                    if reason not in valid_reasons:
                        print(f"  Warning: Invalid reason, using default")
                        reason = 'تاحدودی مرتبط - قابل بررسی بیشتر'
                else:
                    reason = ''
                
                # Ensure detailed_reason is not empty
                if not detailed_reason:
                    if status == 'Include':
                        detailed_reason = 'Paper directly addresses researchers\' opinions/viewpoints on generative AI/LLMs in medical education'
                    elif status == 'Maybe':
                        detailed_reason = 'Paper is related but may not fully address opinions/viewpoints'
                    else:
                        detailed_reason = f'Excluded: {reason}'
                
                return {
                    'status': status,
                    'reason': reason,
                    'detailed_reason': detailed_reason
                }
        except (json.JSONDecodeError, KeyError) as e:
            last_error = e
            if attempt < max_retries - 1:
                print(f"  Error parsing JSON (attempt {attempt + 1}/{max_retries}): {e}")
                print(f"  Response preview: {response[:300]}")
                print(f"  Retrying...")
                time.sleep(1)  # Wait before retry
                continue
            else:
                print(f"  Error parsing JSON after {max_retries} attempts: {e}")
                print(f"  Response preview: {response[:300]}")
    
    # Default fallback after all retries failed
    return {
        'status': 'Maybe',
        'reason': '',
        'detailed_reason': f'Error parsing response from Ollama after {max_retries} attempts: {str(last_error) if last_error else "Unknown error"}'
    }


def check_ollama_connection() -> bool:
    """Check if Ollama is running and accessible."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        return response.status_code == 200
    except:
        return False


def save_progress(results: List[Dict], output_file: str):
    """Save current progress to CSV file."""
    with open(output_file, 'w', newline='', encoding='utf-8-sig') as csvfile:
        fieldnames = ['Title', 'Status', 'دلیل حذف', 'Detailed Reason']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(result)


def load_progress(output_file: str) -> Dict[str, Dict]:
    """Load existing progress from CSV file."""
    progress = {}
    try:
        with open(output_file, 'r', encoding='utf-8-sig') as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                progress[row['Title']] = {
                    'Status': row['Status'],
                    'دلیل حذف': row.get('دلیل حذف', ''),
                    'Detailed Reason': row.get('Detailed Reason', '')
                }
    except FileNotFoundError:
        pass
    return progress


# Global state for Flask app
analysis_state = {
    'is_running': False,
    'articles': [],
    'results': [],
    'progress': {},
    'status_counts': {'Include': 0, 'Maybe': 0, 'Exclude': 0},
    'current_index': 0,
    'processed_count': 0,
    'current_article': {
        'title': '',
        'status': '',
        'abstract': '',
        'detailed_reason': '',
        'reason': ''
    },
    'output_file': 'articles_analysis.csv',
    'message': '',
    'log': [],  # List of log entries
    'detailed_reasons_history': []  # List of previous detailed reasons
}

# Create Flask app (only if Flask is available)
if GUI_AVAILABLE:
    app = Flask(__name__)
    CORS(app)
else:
    app = None

if GUI_AVAILABLE and app:
    @app.route('/')
    def index():
        """Main page."""
        return render_template('index.html')

    @app.route('/api/status')
    def get_status():
        """Get current analysis status."""
        return jsonify({
            'is_running': analysis_state['is_running'],
            'status_counts': analysis_state['status_counts'],
            'current_index': analysis_state['current_index'],
            'total_articles': len(analysis_state['articles']),
            'processed_count': analysis_state['processed_count'],
            'current_article': analysis_state['current_article'],
            'message': analysis_state['message'],
            'log': analysis_state.get('log', [])[-50:],  # Return last 50 log entries
            'detailed_reasons_history': analysis_state.get('detailed_reasons_history', [])[-20:]  # Return last 20 detailed reasons
        })

    @app.route('/api/start', methods=['POST'])
    def start_analysis():
        """Start the analysis."""
        data = request.get_json() or {}
        resume = data.get('resume', False)
        
        if analysis_state['is_running']:
            return jsonify({'success': False, 'message': 'Analysis already running'})
        
        # Check Ollama connection
        if not check_ollama_connection():
            return jsonify({'success': False, 'message': 'Cannot connect to Ollama! Please make sure Ollama is running on http://localhost:11434'})
        
        # Check model
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            models = [m['name'] for m in response.json().get('models', [])]
            if MODEL_NAME not in models:
                if not data.get('continue_anyway', False):
                    return jsonify({'success': False, 'message': f"Model '{MODEL_NAME}' not found", 'need_confirmation': True})
        except Exception as e:
            pass  # Continue anyway
        
        # Parse articles
        try:
            analysis_state['articles'] = parse_articles('articles.txt')
            if not analysis_state['articles']:
                return jsonify({'success': False, 'message': 'No articles found in articles.txt'})
        except Exception as e:
            return jsonify({'success': False, 'message': f'Error reading articles.txt: {e}'})
        
        # Load progress
        analysis_state['progress'] = load_progress(analysis_state['output_file'])
        if not resume and analysis_state['progress']:
            analysis_state['progress'] = {}
        
        # Initialize
        analysis_state['results'] = []
        analysis_state['status_counts'] = {'Include': 0, 'Maybe': 0, 'Exclude': 0}
        analysis_state['current_index'] = 0
        analysis_state['processed_count'] = 0
        analysis_state['is_running'] = True
        analysis_state['message'] = ''
        analysis_state['log'] = []  # Clear log
        analysis_state['detailed_reasons_history'] = []  # Clear history
        from datetime import datetime
        analysis_state['log'].append(f"[{datetime.now().strftime('%H:%M:%S')}] Analysis started")
        
        # Start analysis in background thread
        thread = threading.Thread(target=run_analysis_thread, daemon=True)
        thread.start()
        
        return jsonify({'success': True, 'message': 'Analysis started'})

    @app.route('/api/stop', methods=['POST'])
    def stop_analysis():
        """Stop the analysis."""
        analysis_state['is_running'] = False
        save_progress(analysis_state['results'], analysis_state['output_file'])
        analysis_state['message'] = f'Analysis stopped. Progress saved to {analysis_state["output_file"]}'
        return jsonify({'success': True, 'message': analysis_state['message']})

    def run_analysis_thread():
        """Run the analysis process (called in background thread)."""
        try:
            for i, article in enumerate(analysis_state['articles'], 1):
                if not analysis_state['is_running']:
                    break
                    
                analysis_state['current_index'] = i
                title = article['title']
                
                # Skip if already processed
                if title in analysis_state['progress']:
                    prev_status = analysis_state['progress'][title]['Status']
                    prev_reason = analysis_state['progress'][title]['دلیل حذف']
                    prev_detailed_reason = analysis_state['progress'][title].get('Detailed Reason', '')
                    
                    # Update state
                    abstract_snippet = article['content'][:300] if article['content'] else 'No abstract available'
                    if len(article['content']) > 300:
                        abstract_snippet += '...'
                    
                    analysis_state['current_article'] = {
                        'title': title,
                        'status': prev_status,
                        'abstract': abstract_snippet,
                        'detailed_reason': prev_detailed_reason,
                        'reason': prev_reason
                    }
                    
                    if prev_status in analysis_state['status_counts']:
                        analysis_state['status_counts'][prev_status] += 1
                    
                    analysis_state['results'].append({
                        'Title': title,
                        'Status': prev_status,
                        'دلیل حذف': prev_reason,
                        'Detailed Reason': prev_detailed_reason
                    })
                    
                    # Add to log
                    from datetime import datetime
                    analysis_state['log'].append(f"[{datetime.now().strftime('%H:%M:%S')}] [{i}/{len(analysis_state['articles'])}] SKIPPED: {title[:60]}... - Status: {prev_status}")
                    continue
                
                # Update state - show processing
                abstract_snippet = article['content'][:300] if article['content'] else 'No abstract available'
                if len(article['content']) > 300:
                    abstract_snippet += '...'
                analysis_state['current_article'] = {
                    'title': title,
                    'status': 'Processing...',
                    'abstract': abstract_snippet,
                    'detailed_reason': 'Analyzing article...',
                    'reason': ''
                }
                
                # Add to log - processing
                from datetime import datetime
                analysis_state['log'].append(f"[{datetime.now().strftime('%H:%M:%S')}] [{i}/{len(analysis_state['articles'])}] PROCESSING: {title[:60]}...")
                
                try:
                    analysis = analyze_article(title, article['content'])
                    
                    status = analysis['status']
                    reason = analysis['reason']
                    detailed_reason = analysis['detailed_reason']
                    
                    # Update status counts
                    if status in analysis_state['status_counts']:
                        analysis_state['status_counts'][status] += 1
                    
                    # Update state
                    analysis_state['current_article'] = {
                        'title': title,
                        'status': status,
                        'abstract': abstract_snippet,
                        'detailed_reason': detailed_reason,
                        'reason': reason
                    }
                    
                    analysis_state['results'].append({
                        'Title': title,
                        'Status': status,
                        'دلیل حذف': reason,
                        'Detailed Reason': detailed_reason
                    })
                    
                    analysis_state['processed_count'] += 1
                    
                    # Add to log - completed
                    log_msg = f"[{datetime.now().strftime('%H:%M:%S')}] [{i}/{len(analysis_state['articles'])}] COMPLETED: {title[:60]}... - Status: {status}"
                    if status == 'Exclude' and reason:
                        log_msg += f" - {reason}"
                    analysis_state['log'].append(log_msg)
                    
                    # Add to detailed reasons history
                    analysis_state['detailed_reasons_history'].append({
                        'timestamp': datetime.now().strftime('%H:%M:%S'),
                        'index': i,
                        'total': len(analysis_state['articles']),
                        'title': title,
                        'status': status,
                        'reason': reason,
                        'detailed_reason': detailed_reason
                    })
                    
                    # Save progress every 10 articles
                    if analysis_state['processed_count'] % 10 == 0:
                        save_progress(analysis_state['results'], analysis_state['output_file'])
                        analysis_state['log'].append(f"[{datetime.now().strftime('%H:%M:%S')}] Progress saved ({analysis_state['processed_count']} articles processed)")
                    
                    time.sleep(0.5)
                    
                except Exception as e:
                    error_msg = f'Error processing article: {str(e)}'
                    analysis_state['current_article'] = {
                        'title': title,
                        'status': 'Error',
                        'abstract': abstract_snippet,
                        'detailed_reason': error_msg,
                        'reason': ''
                    }
                    analysis_state['results'].append({
                        'Title': title,
                        'Status': 'Maybe',
                        'دلیل حذف': '',
                        'Detailed Reason': error_msg
                    })
                    # Add error to log
                    from datetime import datetime
                    analysis_state['log'].append(f"[{datetime.now().strftime('%H:%M:%S')}] [{i}/{len(analysis_state['articles'])}] ERROR: {title[:60]}... - {error_msg}")
            
            # Final save
            if analysis_state['is_running']:
                save_progress(analysis_state['results'], analysis_state['output_file'])
                analysis_state['message'] = f"Analysis Complete! Total articles: {len(analysis_state['articles'])}, New articles processed: {analysis_state['processed_count']}, Results saved to: {analysis_state['output_file']}"
                from datetime import datetime
                analysis_state['log'].append(f"[{datetime.now().strftime('%H:%M:%S')}] Analysis complete! Total: {len(analysis_state['articles'])}, Processed: {analysis_state['processed_count']}")
            
        except Exception as e:
            analysis_state['message'] = f'Analysis error: {e}'
            from datetime import datetime
            analysis_state['log'].append(f"[{datetime.now().strftime('%H:%M:%S')}] ERROR: {str(e)}")
        finally:
            analysis_state['is_running'] = False
            from datetime import datetime
            analysis_state['log'].append(f"[{datetime.now().strftime('%H:%M:%S')}] Analysis stopped")


def main():
    """Main function to process articles and create CSV."""
    # Check if console mode is requested, otherwise use GUI
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--console':
        # Run in console mode (existing code continues below)
        pass
    else:
        # Run in GUI mode (default) if available
        if not GUI_AVAILABLE:
            print("=" * 60)
            print("Web GUI not available (Flask not installed)")
            print("Running in console mode instead...")
            print("=" * 60)
            print("\nTo install web GUI support, run:")
            print("  pip install flask flask-cors")
            print("\nOr run with --console flag to skip this message")
            print("=" * 60)
            # Continue with console mode
        else:
            # Run in web GUI mode
            print("=" * 60)
            print("Starting Article Analysis Web Interface")
            print("=" * 60)
            print("\nOpen your browser and navigate to:")
            print("  http://localhost:5000")
            print("\nPress Ctrl+C to stop the server")
            print("=" * 60)
            try:
                app.run(host='0.0.0.0', port=5000, debug=False)
                return
            except Exception as e:
                print(f"Error starting web server: {e}")
                print("Falling back to console mode...")
                print("=" * 60)
                # Continue with console mode
    
    print("=" * 60)
    print("Article Analysis Script using Ollama GPT-OSS")
    print("=" * 60)
    
    # Check Ollama connection
    print("\nChecking Ollama connection...")
    if not check_ollama_connection():
        print("ERROR: Cannot connect to Ollama!")
        print("Please make sure Ollama is running on http://localhost:11434")
        print("You can start it with: ollama serve")
        return
    print("[OK] Ollama is running")
    
    # Check if model exists
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        models = [m['name'] for m in response.json().get('models', [])]
        if MODEL_NAME not in models:
            print(f"\nWARNING: Model '{MODEL_NAME}' not found in Ollama.")
            print(f"Available models: {', '.join(models) if models else 'None'}")
            print(f"Please pull the model with: ollama pull {MODEL_NAME}")
            user_input = input("\nContinue anyway? (y/n): ")
            if user_input.lower() != 'y':
                return
    except Exception as e:
        print(f"Warning: Could not check for model: {e}")
    
    # Parse articles
    print("\nReading articles.txt...")
    articles = parse_articles('articles.txt')
    print(f"Found {len(articles)} articles")
    
    # Load existing progress if any
    output_file = 'articles_analysis.csv'
    progress = load_progress(output_file)
    if progress:
        print(f"Found {len(progress)} previously analyzed articles")
        resume = input("Resume from previous analysis? (y/n): ")
        if resume.lower() != 'y':
            progress = {}
    
    results = []
    processed_count = 0
    status_counts = {'Include': 0, 'Maybe': 0, 'Exclude': 0}
    
    for i, article in enumerate(articles, 1):
        title = article['title']
        
        # Skip if already processed
        if title in progress:
            prev_status = progress[title]['Status']
            prev_reason = progress[title]['دلیل حذف']
            prev_detailed_reason = progress[title].get('Detailed Reason', '')
            print(f"\n[{i}/{len(articles)}] Skipping (already processed): {title[:60]}...")
            print(f"  Status: {prev_status}", end="")
            if prev_status == 'Exclude' and prev_reason:
                print(f" - {prev_reason}")
            else:
                print()
            # Update status counts for skipped articles too
            if prev_status in status_counts:
                status_counts[prev_status] += 1
            results.append({
                'Title': title,
                'Status': prev_status,
                'دلیل حذف': prev_reason,
                'Detailed Reason': prev_detailed_reason
            })
            continue
        
        print(f"\n[{i}/{len(articles)}] Processing: {title[:60]}...")
        
        try:
            analysis = analyze_article(title, article['content'])
            
            status = analysis['status']
            reason = analysis['reason']
            detailed_reason = analysis['detailed_reason']
            
            # Print status to console
            print(f"  Status: {status}", end="")
            if status == 'Exclude' and reason:
                print(f" - {reason}")
            else:
                print()
            
            # Update status counts
            if status in status_counts:
                status_counts[status] += 1
            
            # Extract abstract snippet (first 250 characters of content)
            abstract_snippet = article['content'][:250] if article['content'] else 'No abstract available'
            if len(article['content']) > 250:
                abstract_snippet += '...'
            
            # Print running summary with abstract and detailed reason
            print(f"  Summary so far: Include={status_counts['Include']}, Maybe={status_counts['Maybe']}, Exclude={status_counts['Exclude']}")
            print(f"  Abstract: {abstract_snippet}")
            print(f"  Detailed Reason: {detailed_reason}")
            
            results.append({
                'Title': title,
                'Status': status,
                'دلیل حذف': reason,
                'Detailed Reason': detailed_reason
            })
            
            processed_count += 1
            
            # Save progress every 10 articles
            if processed_count % 10 == 0:
                save_progress(results, output_file)
                print(f"  Progress saved ({processed_count} new articles processed)")
            
            # Small delay to avoid overwhelming the API
            time.sleep(0.5)
            
        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Saving progress...")
            save_progress(results, output_file)
            print(f"Progress saved to {output_file}")
            return
        except Exception as e:
            print(f"  ERROR processing article: {e}")
            results.append({
                'Title': title,
                'Status': 'Maybe',
                'دلیل حذف': '',
                'Detailed Reason': f'Error processing article: {str(e)}'
            })
    
    # Final save
    print(f"\nWriting final results to {output_file}...")
    save_progress(results, output_file)
    
    print(f"\n{'='*60}")
    print("Analysis Complete!")
    print(f"{'='*60}")
    print(f"Total articles: {len(articles)}")
    print(f"New articles processed: {processed_count}")
    print(f"\nResults saved to: {output_file}")
    
    # Summary statistics
    print(f"\nSummary by Status:")
    status_counts = {}
    for result in results:
        status = result['Status']
        status_counts[status] = status_counts.get(status, 0) + 1
    
    for status in ['Include', 'Maybe', 'Exclude']:
        count = status_counts.get(status, 0)
        percentage = (count / len(results) * 100) if results else 0
        print(f"  {status}: {count} ({percentage:.1f}%)")
    
    # Exclude reasons breakdown
    exclude_reasons = {}
    for result in results:
        if result['Status'] == 'Exclude' and result['دلیل حذف']:
            reason = result['دلیل حذف']
            exclude_reasons[reason] = exclude_reasons.get(reason, 0) + 1
    
    if exclude_reasons:
        print(f"\nExclusion Reasons:")
        for reason, count in exclude_reasons.items():
            print(f"  {reason}: {count}")


if __name__ == '__main__':
    main()

