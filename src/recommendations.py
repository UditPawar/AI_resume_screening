import pickle
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def list_to_string(values) -> str:
    if isinstance(values, list):
        return ", ".join(values)
    return str(values)


def skill_gap_analysis(ranked_df: pd.DataFrame, top_n_candidates: int = 25) -> pd.DataFrame:
    gap_counter = Counter()
    for missing in ranked_df.head(top_n_candidates)["missing_skills"]:
        gap_counter.update(missing)
    return pd.DataFrame(gap_counter.most_common(), columns=["missing_skill", "count"])


def candidate_strengths(row, max_items: int = 5) -> list[str]:
    strengths = []
    matching_skills = row.get("matching_skills", [])
    if matching_skills:
        strengths.append(f"Matches key skills: {', '.join(matching_skills[:max_items])}.")
    if row.get("semantic_score", 0) >= 75:
        strengths.append("Resume language is semantically aligned with the target job.")
    if row.get("experience_relevance_score", 0) >= 90:
        strengths.append("Experience level meets or exceeds the role requirement.")
    if row.get("role_category_match_score", 0) >= 80:
        strengths.append("Existing role/category is aligned with the target role.")
    return strengths or ["Some baseline alignment exists, but evidence should be strengthened."]


def candidate_weaknesses(row, max_items: int = 5) -> list[str]:
    weaknesses = []
    missing_skills = row.get("missing_skills", [])
    if missing_skills:
        weaknesses.append(f"Missing or weak evidence for: {', '.join(missing_skills[:max_items])}.")
    if row.get("semantic_score", 0) < 55:
        weaknesses.append("Resume wording is not strongly aligned with the target job description.")
    if row.get("skill_match_percentage", 0) < 50:
        weaknesses.append("Skill overlap is below the preferred ATS threshold.")
    if row.get("experience_relevance_score", 0) < 70:
        weaknesses.append("Experience level may be below the role expectation.")
    return weaknesses or ["No major weaknesses detected from the available structured signals."]


def recruiter_recommendation(row) -> str:
    score = row.get("final_score", 0)
    if score >= 85:
        return "Shortlist for priority recruiter review and technical interview."
    if score >= 70:
        return "Shortlist if the hiring pipeline needs additional qualified candidates."
    if score >= 50:
        return "Keep as backup; request stronger evidence for missing role-critical skills."
    return "Do not shortlist for this role without significant resume or skill improvement."


def generate_resume_suggestions(missing_skills, score: float) -> str:
    suggestions = []
    if missing_skills:
        suggestions.append(f"Add project or work examples for these skills: {', '.join(missing_skills[:5])}.")
    if score < 70:
        suggestions.append("Quantify impact with metrics, tools used, project scope, and business outcomes.")
    if score < 85:
        suggestions.append("Rewrite the summary and project bullets to mirror the target job requirements naturally.")
    if not suggestions:
        suggestions.append("Resume is strongly aligned. Prepare concise interview stories with measurable impact.")
    return " ".join(suggestions)


def generate_interview_questions(skills, target_role: str, max_questions: int = 5) -> list[str]:
    selected_skills = skills[:max_questions] if skills else ["problem solving", "project experience"]
    questions = []
    for skill in selected_skills:
        questions.append(f"How have you applied {skill} in a real {target_role} project?")
        if len(questions) >= max_questions:
            break
    return questions


def train_role_predictor(
    df,
    text_column: str,
    label_column: str | None,
    random_state: int = 42,
    model_path: Path | None = None,
    verbose: bool = True,
):
    if not label_column or label_column not in df.columns:
        print("No role/category label column available for supervised role prediction.")
        return None, {}

    model_df = df[[text_column, label_column]].dropna().copy()
    model_df[text_column] = model_df[text_column].astype(str)
    model_df[label_column] = model_df[label_column].astype(str)
    model_df = model_df[model_df[label_column].str.len() > 0]

    if model_df[label_column].nunique() < 2 or len(model_df) < 20:
        print("Not enough labeled data for supervised role prediction.")
        return None, {}

    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced", C=2.0)),
        ]
    )

    label_counts = model_df[label_column].value_counts()
    can_stratify = label_counts.min() >= 2 and model_df[label_column].nunique() < len(model_df) * 0.5
    metrics = {"label_column": label_column, "num_rows": len(model_df), "num_labels": model_df[label_column].nunique()}

    if len(model_df) >= 50 and can_stratify:
        train_text, test_text, train_y, test_y = train_test_split(
            model_df[text_column],
            model_df[label_column],
            test_size=0.2,
            random_state=random_state,
            stratify=model_df[label_column],
        )
        pipeline.fit(train_text, train_y)
        predictions = pipeline.predict(test_text)
        metrics["accuracy"] = accuracy_score(test_y, predictions)
        metrics["classification_report"] = classification_report(test_y, predictions, zero_division=0)
        metrics["confusion_matrix"] = confusion_matrix(test_y, predictions, labels=sorted(model_df[label_column].unique()))
        metrics["labels"] = sorted(model_df[label_column].unique())
        if verbose:
            print(f"Role prediction accuracy: {metrics['accuracy']:.4f}")
            print(metrics["classification_report"])

    pipeline.fit(model_df[text_column], model_df[label_column])

    if model_path:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(model_path, "wb") as file:
            pickle.dump(pipeline, file)

    return pipeline, metrics


def add_candidate_recommendations(ranked_candidates: pd.DataFrame, selected_role: str) -> pd.DataFrame:
    enriched = ranked_candidates.copy()
    enriched["strengths"] = enriched.apply(candidate_strengths, axis=1)
    enriched["weaknesses"] = enriched.apply(candidate_weaknesses, axis=1)
    enriched["resume_improvement_suggestions"] = enriched.apply(
        lambda row: generate_resume_suggestions(row["missing_skills"], row["final_score"]),
        axis=1,
    )
    enriched["interview_questions"] = enriched["matching_skills"].apply(
        lambda skills: generate_interview_questions(skills, selected_role)
    )
    enriched["recruiter_recommendation"] = enriched.apply(recruiter_recommendation, axis=1)
    enriched["recruiter_decision_summary"] = enriched.apply(
        lambda row: (
            f"Rank {int(row['rank'])}: {row['recommendation']} for {selected_role} with final score "
            f"{row['final_score']:.2f}. Strengths: {list_to_string(row['strengths'])} "
            f"Weaknesses: {list_to_string(row['weaknesses'])} "
            f"Decision: {row['recruiter_recommendation']}"
        ),
        axis=1,
    )
    return enriched
