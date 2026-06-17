# AI Resume Screening & Job Matching System

An industry-style NLP and data science project for screening resumes, extracting skills, matching candidates to job descriptions, ranking applicants, and producing recruiter-ready decision summaries.

## Project Structure

```text
AI_RESUME_SCREENING_SYSTEM/
|
|-- data/
|   |-- raw/
|   |   |-- job_roles.csv
|   |   |-- skills_database.json
|   |   |-- skills_list.csv
|   |   |-- test_resumes.json
|   |   `-- training_data.csv
|   `-- processed/
|
|-- notebooks/
|   `-- AI_Resume_Screening_System.ipynb
|
|-- src/
|   |-- __init__.py
|   |-- data_loader.py
|   |-- preprocessing.py
|   |-- skill_extractor.py
|   |-- matcher.py
|   |-- scoring.py
|   |-- recommendations.py
|   `-- visualization.py
|
|-- outputs/
|   |-- reports/
|   |-- charts/
|   `-- ranked_candidates.csv
|
|-- app/
|   `-- app.py
|
|-- models/
|-- config/
|   `-- config.yaml
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## Dataset

This project is designed for the Kaggle resume dataset:

https://www.kaggle.com/datasets/trendcart/resume-dataset

Place raw files inside `data/raw/`.

## Setup

Install project dependencies:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The notebook uses `sentence-transformers` with `all-MiniLM-L6-v2` for semantic matching. If `sentence-transformers` is not installed, the notebook shows a clear installation message and only uses TF-IDF as an emergency fallback.

## Run The Notebook

Open and run:

```text
notebooks/AI_Resume_Screening_System.ipynb
```

The notebook is path-safe on Windows and detects the project root whether Jupyter starts from the root folder or the `notebooks/` folder.

## What The Notebook Does

- Loads all raw data files from `data/raw/`.
- Automatically detects resume text, role/category, skills, experience, education, and candidate ID columns.
- Inspects shape, columns, data types, missing values, duplicates, sample rows, text lengths, and role/category distributions.
- Cleans resume text by removing URLs, emails, phone numbers, special characters, and extra spaces.
- Applies spaCy tokenization, stopword removal, punctuation removal, and lemmatization.
- Builds a regex and phrase-based skill extraction engine.
- Creates sample job descriptions for Data Scientist, Machine Learning Engineer, NLP Engineer, Data Analyst, and Python Developer.
- Compares TF-IDF cosine similarity with Sentence Transformer semantic similarity.
- Calculates a weighted final candidate score.
- Ranks candidates, labels recommendations, and generates recruiter decision summaries.
- Produces skill gap analysis, resume improvement suggestions, interview questions, and role prediction.
- Creates visualizations for role distribution, top skills, scores, candidates, and missing skills.
- Exports cleaned resumes and ranked candidates to `outputs/`.

## Streamlit Next Step

The `app/app.py` file is a starter shell for the future Streamlit conversion. The validated functions in `src/` can be reused directly for upload workflows, interactive job descriptions, scoring controls, charts, and CSV exports.

## Constraints

This version intentionally does not use FAISS, LangChain, Ollama, or Llama models. It stays notebook-first, transparent, and easy to convert into Streamlit.
