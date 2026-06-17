import json
import re
from pathlib import Path

import pandas as pd


def find_project_root(start: Path | None = None) -> Path:
    """Find the project root from either the repo root or the notebooks folder."""
    current = Path(start or Path.cwd()).resolve()
    candidates = [current, *current.parents]
    for candidate in candidates:
        if (candidate / "data" / "raw").exists() and (candidate / "src").exists():
            return candidate
    return current


def get_project_paths(project_root: Path | None = None) -> dict[str, Path]:
    root = find_project_root(project_root)
    return {
        "root": root,
        "raw_data": root / "data" / "raw",
        "processed_data": root / "data" / "processed",
        "outputs": root / "outputs",
        "reports": root / "outputs" / "reports",
        "charts": root / "outputs" / "charts",
        "models": root / "models",
        "config": root / "config" / "config.yaml",
    }


def load_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def normalize_column_name(column_name: str) -> str:
    column_name = str(column_name).strip().lower()
    column_name = re.sub(r"[^a-z0-9]+", "_", column_name)
    return column_name.strip("_")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    normalized.columns = [normalize_column_name(col) for col in normalized.columns]
    return normalized


def find_column(
    df: pd.DataFrame,
    candidates: list[str] | None = None,
    contains_any: list[str] | None = None,
    exclude_any: list[str] | None = None,
) -> str | None:
    candidates = [normalize_column_name(col) for col in (candidates or [])]
    contains_any = [term.lower() for term in (contains_any or [])]
    exclude_any = [term.lower() for term in (exclude_any or [])]
    columns = list(df.columns)

    for candidate in candidates:
        if candidate in columns:
            return candidate

    for column in columns:
        lowered = column.lower()
        if exclude_any and any(term in lowered for term in exclude_any):
            continue
        if contains_any and any(term in lowered for term in contains_any):
            return column

    return None


def detect_text_column(df: pd.DataFrame) -> str | None:
    direct = find_column(
        df,
        candidates=[
            "resume_text",
            "resume",
            "cv_text",
            "text",
            "content",
            "description",
            "resume_str",
            "raw_text",
        ],
        contains_any=["resume", "text", "description", "content"],
    )
    if direct:
        return direct

    object_columns = df.select_dtypes(include=["object"]).columns.tolist()
    if not object_columns:
        return None

    avg_lengths = {
        column: df[column].fillna("").astype(str).str.len().mean()
        for column in object_columns
    }
    return max(avg_lengths, key=avg_lengths.get)


def load_project_data(raw_data_dir: Path) -> dict:
    required_files = {
        "training": raw_data_dir / "training_data.csv",
        "job_roles": raw_data_dir / "job_roles.csv",
        "skills_list": raw_data_dir / "skills_list.csv",
        "skills_database": raw_data_dir / "skills_database.json",
        "test_resumes": raw_data_dir / "test_resumes.json",
    }
    for name, path in required_files.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing required {name} file: {path}")

    return {
        "training": normalize_columns(load_csv(required_files["training"])),
        "job_roles": normalize_columns(load_csv(required_files["job_roles"])),
        "skills_list": normalize_columns(load_csv(required_files["skills_list"])),
        "skills_database": load_json(required_files["skills_database"]),
        "test_resumes": load_json(required_files["test_resumes"]),
        "paths": required_files,
    }


def detect_resume_schema(training_df: pd.DataFrame, job_roles_df: pd.DataFrame) -> dict[str, str | None]:
    return {
        "resume_text_col": detect_text_column(training_df),
        "role_col": find_column(training_df, candidates=["job_role", "role", "job_title", "position", "target_role"], contains_any=["role", "job"]),
        "category_col": find_column(training_df, candidates=["category", "label", "class", "domain"], contains_any=["category", "label", "class"]),
        "candidate_id_col": find_column(training_df, candidates=["resume_id", "candidate_id", "id", "name"], contains_any=["id", "name"]),
        "skills_col": find_column(training_df, candidates=["skills", "skill"], contains_any=["skill"]),
        "experience_col": find_column(training_df, candidates=["experience_years", "years_experience", "experience"], contains_any=["experience"]),
        "education_col": find_column(training_df, candidates=["education", "degree"], contains_any=["education", "degree"]),
        "job_title_col": find_column(job_roles_df, candidates=["job_title", "job_role", "role", "title"], contains_any=["title", "role"]),
        "job_required_skills_col": find_column(job_roles_df, candidates=["required_skills", "skills"], contains_any=["skill"]),
        "job_required_exp_col": find_column(job_roles_df, candidates=["experience_years", "required_experience", "experience"], contains_any=["experience"]),
        "job_category_col": find_column(job_roles_df, candidates=["category", "domain"], contains_any=["category", "domain"]),
    }

