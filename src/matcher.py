import os

os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TORCH"] = "1"

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


TENSORFLOW_KERAS_CONFLICT_MESSAGE = """Caught TensorFlow/Keras conflict. This project uses PyTorch only. Run:
C:\\Users\\udit\\AppData\\Local\\Programs\\Python\\Python311\\python.exe -m pip uninstall keras tensorflow tensorflow-intel tf-keras -y
Then manually delete any leftover folder like:
C:\\Users\\udit\\AppData\\Local\\Programs\\Python\\Python311\\Lib\\site-packages\\~ensorflow
Restart VS Code and restart the notebook kernel."""

SENTENCE_TRANSFORMERS_INSTALL_MESSAGE = (
    "sentence-transformers is not installed. Install it with `pip install sentence-transformers torch` "
    "or run `pip install -r requirements.txt`. TF-IDF fallback should only be used for emergency execution."
)


def _exception_mentions_tensorflow_keras(exc: Exception) -> bool:
    message = f"{type(exc).__name__}: {exc}".lower()
    return any(term in message for term in ["keras", "tensorflow", "tf_keras"])


def _format_sentence_transformer_error(exc: Exception) -> str:
    details = f"{type(exc).__name__}: {exc}"
    if _exception_mentions_tensorflow_keras(exc):
        return f"{details}\n\n{TENSORFLOW_KERAS_CONFLICT_MESSAGE}"
    return f"{details}\n\n{SENTENCE_TRANSFORMERS_INSTALL_MESSAGE}"


def is_sentence_transformers_available():
    try:
        from sentence_transformers import SentenceTransformer  # noqa: F401

        return True, None
    except Exception as exc:
        print(f"Sentence Transformers import failed: {type(exc).__name__}: {exc}")
        if _exception_mentions_tensorflow_keras(exc):
            print(TENSORFLOW_KERAS_CONFLICT_MESSAGE)
        else:
            print(SENTENCE_TRANSFORMERS_INSTALL_MESSAGE)
        return False, exc


def compute_tfidf_similarity(candidate_texts, job_text, max_features: int = 20000):
    corpus = list(candidate_texts) + [job_text]
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=1)
    tfidf_matrix = vectorizer.fit_transform(corpus)
    candidate_matrix = tfidf_matrix[:-1]
    job_vector = tfidf_matrix[-1]
    similarities = cosine_similarity(candidate_matrix, job_vector).ravel()
    return similarities, vectorizer


def load_sentence_transformer(model_name: str = "all-MiniLM-L6-v2"):
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name)
    except Exception as exc:
        raise RuntimeError(_format_sentence_transformer_error(exc)) from exc


def compute_sentence_transformer_similarity(candidate_texts, job_text, model_name: str = "all-MiniLM-L6-v2"):
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
    except Exception as exc:
        print(f"Sentence Transformer load failed: {type(exc).__name__}: {exc}")
        if _exception_mentions_tensorflow_keras(exc):
            print(TENSORFLOW_KERAS_CONFLICT_MESSAGE)
        else:
            print(SENTENCE_TRANSFORMERS_INSTALL_MESSAGE)
        raise RuntimeError(_format_sentence_transformer_error(exc)) from exc

    candidate_embeddings = model.encode(
        list(candidate_texts),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    job_embedding = model.encode([job_text], normalize_embeddings=True)
    similarities = np.dot(candidate_embeddings, job_embedding[0])
    return similarities, model


def similarity_to_score(similarities):
    values = np.asarray(similarities, dtype=float)
    return np.clip(values, 0, 1) * 100
