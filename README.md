# Article Analysis Script

This script analyzes research articles from `articles.txt` using Ollama's local GPT-OSS model and creates a CSV file with article classifications.

## Requirements

1. **Ollama** must be installed and running
   - Download from: https://ollama.ai
   - Start Ollama: `ollama serve`
   - Pull the model: `ollama pull gpt-oss`

2. **Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Make sure Ollama is running with the `gpt-oss` model available
2. Place your `articles.txt` file in the same directory
3. Run the script:
   ```bash
   python analyze_articles.py
   ```

## Output

The script creates `articles_analysis.csv` with three columns:
- **Title**: Article title
- **Status**: One of `Include`, `Maybe`, or `Exclude`
- **دلیل حذف**: Exclusion reason (only if Status is `Exclude`)

### Status Values
- **Include**: Paper directly addresses researchers' opinions/viewpoints on generative AI/LLMs in medical education
- **Maybe**: Paper is related but may not fully address the research question
- **Exclude**: Paper does not address the research question

### Exclusion Reasons (دلیل حذف)
If Status is `Exclude`, the reason will be one of:
- `کاملا غیر مرتبط` (completely unrelated)
- `تاحدودی مرتبط - قابل بررسی بیشتر` (somewhat related - needs further review)
- `نزدیک بودن موضوع اما نداشتن ارتباط با اهداف ما` (topic is close but not related to our objectives)

## Features

- **Progress saving**: The script saves progress every 10 articles and can resume from where it left off
- **Error handling**: Continues processing even if individual articles fail
- **Connection checking**: Verifies Ollama is running before starting

## Research Criteria

The analysis is based on:
- **Research Question**: Opinions and viewpoints of researchers regarding the use of generative AI and large language models in medical education
- **Population**: Medical professionals, faculty, teachers, students, educators
- **Concept**: Views, opinions, perspectives, challenges, barriers, opportunities, ethics
- **Context**: Artificial Intelligence, Large Language Models, LLMs, ChatGPT, GPT, Generative AI

