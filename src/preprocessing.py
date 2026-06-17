import re

import pandas as pd
import spacy


def clean_resume_text(text) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " ", text)
    text = re.sub(r"(\+?\d[\d\s().-]{7,}\d)", " ", text)
    text = re.sub(r"[^a-zA-Z0-9+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def load_spacy_model(model_name: str = "en_core_web_sm"):
    try:
        return spacy.load(model_name, disable=["parser", "ner"])
    except OSError:
        print(f"spaCy model `{model_name}` is not installed. Using `spacy.blank('en')` fallback.")
        print(f"For best lemmatization quality, run: python -m spacy download {model_name}")
        return spacy.blank("en")


def preprocess_texts_with_spacy(texts, nlp, batch_size: int = 128) -> list[str]:
    processed_texts = []
    for doc in nlp.pipe(texts, batch_size=batch_size):
        tokens = []
        for token in doc:
            if token.is_space or token.is_punct or token.is_stop:
                continue
            lemma = token.lemma_.strip().lower() if token.lemma_ else token.text.strip().lower()
            if lemma and len(lemma) > 1:
                tokens.append(lemma)
        processed_texts.append(" ".join(tokens))
    return processed_texts


def clean_resume_dataframe(df: pd.DataFrame, resume_text_col: str) -> pd.DataFrame:
    cleaned = df.drop_duplicates().reset_index(drop=True).copy()
    for column in cleaned.columns:
        if cleaned[column].dtype == "object":
            cleaned[column] = cleaned[column].fillna("")
        else:
            fallback = cleaned[column].median() if cleaned[column].notna().any() else 0
            cleaned[column] = cleaned[column].fillna(fallback)

    cleaned["cleaned_text"] = cleaned[resume_text_col].apply(clean_resume_text)
    cleaned["text_char_length"] = cleaned["cleaned_text"].str.len()
    cleaned["text_word_count"] = cleaned["cleaned_text"].str.split().str.len()
    return cleaned

