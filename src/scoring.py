import re

import numpy as np
import pandas as pd


DEFAULT_SCORE_WEIGHTS = {
    "semantic_score": 0.50,
    "skill_match_percentage": 0.30,
    "experience_relevance_score": 0.10,
    "role_category_match_score": 0.10,
}


def normalize_component(value, lower: float = 0.0, upper: float = 100.0) -> float:
    if pd.isna(value):
        return lower
    return float(np.clip(float(value), lower, upper))


def parse_experience_years(value) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    match = re.search(r"(\d+(?:\.\d+)?)", str(value))
    return float(match.group(1)) if match else np.nan


def infer_experience_years(row, experience_col: str | None, resume_text_col: str) -> float:
    if experience_col and experience_col in row.index:
        parsed = parse_experience_years(row[experience_col])
        if not np.isnan(parsed):
            return parsed
    parsed = parse_experience_years(row.get(resume_text_col, ""))
    return 0.0 if np.isnan(parsed) else parsed


def compute_skill_match(candidate_skills, required_skills):
    candidate_by_key = {str(skill).lower(): str(skill) for skill in candidate_skills}
    required_by_key = {str(skill).lower(): str(skill) for skill in required_skills}
    candidate_set = set(candidate_by_key)
    required_set = set(required_by_key)
    if not required_set:
        return 100.0, [], []
    matched = sorted(required_by_key[key] for key in required_set.intersection(candidate_set))
    missing = sorted(required_by_key[key] for key in required_set.difference(candidate_set))
    return len(matched) / len(required_set) * 100, matched, missing


def role_category_score(row, target_role, target_category, role_col: str | None, category_col: str | None):
    available = False
    scores = []

    if role_col and role_col in row.index:
        available = True
        candidate_role = str(row.get(role_col, "")).lower()
        target = str(target_role).lower()
        if candidate_role == target:
            scores.append(100)
        elif target in candidate_role or candidate_role in target:
            scores.append(75)
        else:
            scores.append(0)

    if category_col and category_col in row.index and pd.notna(target_category):
        available = True
        candidate_category = str(row.get(category_col, "")).lower()
        target_cat = str(target_category).lower()
        if candidate_category == target_cat:
            scores.append(90)
        elif target_cat in candidate_category or candidate_category in target_cat:
            scores.append(60)
        else:
            scores.append(0)

    return max(scores) if available and scores else 50


def recommendation_label(score):
    if score >= 85:
        return "Highly Recommended"
    if score >= 70:
        return "Recommended"
    if score >= 50:
        return "Moderate Match"
    return "Weak Match"


def apply_score_inflation_controls(row, raw_score: float) -> float:
    semantic = normalize_component(row.get("semantic_score", 0))
    skill_match = normalize_component(row.get("skill_match_percentage", 0))

    controlled = raw_score
    if skill_match < 20:
        controlled = min(controlled, 55)
    elif skill_match < 40:
        controlled = min(controlled, 68)
    elif skill_match < 60:
        controlled = min(controlled, 82)

    if semantic < 30:
        controlled = min(controlled, 60)
    elif semantic < 45:
        controlled = min(controlled, 75)

    return normalize_component(controlled)


def add_final_scores(
    resume_df: pd.DataFrame,
    selected_job,
    selected_role: str,
    required_skills: list[str],
    resume_text_col: str,
    experience_col: str | None,
    role_col: str | None,
    category_col: str | None,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    scored = resume_df.copy()
    weights = weights or DEFAULT_SCORE_WEIGHTS
    weight_total = sum(weights.values()) or 1.0
    weights = {key: value / weight_total for key, value in weights.items()}

    required_experience = float(selected_job.get("required_experience_years", 0) or 0)
    selected_job_category = selected_job.get("category", None)

    scored["experience_years_inferred"] = scored.apply(
        lambda row: infer_experience_years(row, experience_col, resume_text_col),
        axis=1,
    )

    skill_results = scored["extracted_skills"].apply(lambda skills: compute_skill_match(skills, required_skills))
    scored["skill_match_percentage"] = skill_results.apply(lambda value: value[0])
    scored["matching_skills"] = skill_results.apply(lambda value: value[1])
    scored["missing_skills"] = skill_results.apply(lambda value: value[2])

    if required_experience > 0:
        scored["experience_relevance_score"] = np.minimum(scored["experience_years_inferred"] / required_experience, 1.0) * 100
    else:
        scored["experience_relevance_score"] = 75

    scored["role_category_match_score"] = scored.apply(
        lambda row: role_category_score(row, selected_role, selected_job_category, role_col, category_col),
        axis=1,
    )

    for column in weights:
        if column in scored.columns:
            scored[column] = scored[column].apply(normalize_component)

    scored["raw_weighted_score"] = sum(scored[column] * weight for column, weight in weights.items() if column in scored.columns)
    scored["final_score"] = scored.apply(lambda row: apply_score_inflation_controls(row, row["raw_weighted_score"]), axis=1).round(2)
    scored["recommendation"] = scored["final_score"].apply(recommendation_label)
    return scored
