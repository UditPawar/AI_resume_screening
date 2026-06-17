import re
from dataclasses import dataclass

import pandas as pd
import spacy
from spacy.matcher import PhraseMatcher

from .data_loader import find_column


DEFAULT_SKILL_SYNONYMS = {
    "Amazon Web Services": ["AWS", "Amazon AWS"],
    "Google Cloud Platform": ["GCP", "Google Cloud"],
    "Microsoft Azure": ["Azure"],
    "JavaScript": ["JS", "ECMAScript"],
    "TypeScript": ["TS"],
    "Node.js": ["Node", "NodeJS", "Node JS"],
    "React": ["React.js", "ReactJS"],
    "Vue.js": ["Vue", "VueJS"],
    "HTML": ["HTML5"],
    "CSS": ["CSS3"],
    "Scikit-learn": ["sklearn", "scikit learn", "scikit-learn"],
    "NumPy": ["numpy", "np"],
    "Pandas": ["pandas", "pd"],
    "PostgreSQL": ["Postgres", "Postgre SQL"],
    "MongoDB": ["Mongo DB"],
    "REST API": ["REST", "RESTful API", "REST APIs"],
    "Machine Learning": ["ML", "machine-learning"],
    "Deep Learning": ["DL", "deep-learning"],
    "Natural Language Processing": ["NLP", "natural language processing"],
    "CI/CD": ["CI CD", "continuous integration", "continuous deployment"],
    "Power BI": ["PowerBI"],
    "Microsoft Excel": ["Excel", "MS Excel"],
}


@dataclass
class SkillMatcher:
    matcher: PhraseMatcher
    nlp: object
    variant_to_canonical: dict[str, str]


def split_skill_string(value) -> list[str]:
    if pd.isna(value):
        return []
    parts = re.split(r"[|,;/]", str(value))
    return [part.strip() for part in parts if part and part.strip()]


def flatten_skills_from_json(obj) -> list[str]:
    skills = []
    if isinstance(obj, dict):
        for value in obj.values():
            skills.extend(flatten_skills_from_json(value))
    elif isinstance(obj, list):
        for item in obj:
            skills.extend(flatten_skills_from_json(item))
    elif isinstance(obj, str):
        skills.append(obj.strip())
    return skills


def normalize_skill_text(skill: str) -> str:
    skill = str(skill).strip()
    skill = re.sub(r"\s+", " ", skill)
    skill = skill.replace("–", "-").replace("—", "-")
    return skill


def skill_key(skill: str) -> str:
    return re.sub(r"[^a-z0-9+#.]+", " ", normalize_skill_text(skill).lower()).strip()


def build_skill_vocabulary(
    skills_list_df: pd.DataFrame,
    skills_database,
    resume_df: pd.DataFrame | None = None,
    job_roles_df: pd.DataFrame | None = None,
    skills_col: str | None = None,
    job_required_skills_col: str | None = None,
) -> list[str]:
    skill_values = []

    skill_name_col = find_column(skills_list_df, candidates=["skill_name", "skill", "skills"], contains_any=["skill"])
    if skill_name_col:
        skill_values.extend(skills_list_df[skill_name_col].dropna().astype(str).tolist())

    skill_values.extend(flatten_skills_from_json(skills_database))

    if resume_df is not None and skills_col and skills_col in resume_df.columns:
        for value in resume_df[skills_col].dropna():
            skill_values.extend(split_skill_string(value))

    if job_roles_df is not None and job_required_skills_col and job_required_skills_col in job_roles_df.columns:
        for value in job_roles_df[job_required_skills_col].dropna():
            skill_values.extend(split_skill_string(value))

    canonical_by_key = {}
    for skill in skill_values:
        normalized = normalize_skill_text(skill)
        if len(normalized) >= 2:
            canonical_by_key.setdefault(skill_key(normalized), normalized)

    return sorted(canonical_by_key.values(), key=lambda value: (-len(value), value.lower()))


def build_skill_synonym_mapping(skill_vocabulary: list[str], extra_synonyms: dict[str, list[str]] | None = None) -> dict[str, str]:
    canonical_by_key = {skill_key(skill): normalize_skill_text(skill) for skill in skill_vocabulary}
    mapping = {}

    for skill in skill_vocabulary:
        canonical = canonical_by_key.get(skill_key(skill), normalize_skill_text(skill))
        mapping[skill_key(skill)] = canonical

    synonym_map = dict(DEFAULT_SKILL_SYNONYMS)
    if extra_synonyms:
        synonym_map.update(extra_synonyms)

    for canonical, variants in synonym_map.items():
        canonical = canonical_by_key.get(skill_key(canonical), normalize_skill_text(canonical))
        mapping[skill_key(canonical)] = canonical
        for variant in variants:
            mapping[skill_key(variant)] = canonical

    return mapping


def create_phrase_matcher(
    nlp,
    skill_vocabulary: list[str],
    extra_synonyms: dict[str, list[str]] | None = None,
    attr: str = "LOWER",
) -> SkillMatcher:
    if nlp is None:
        nlp = spacy.blank("en")

    variant_to_canonical = build_skill_synonym_mapping(skill_vocabulary, extra_synonyms=extra_synonyms)
    matcher = PhraseMatcher(nlp.vocab, attr=attr)

    for variant_key, canonical in variant_to_canonical.items():
        if not variant_key:
            continue
        pattern = nlp.make_doc(variant_key)
        matcher.add(canonical, [pattern])

    return SkillMatcher(matcher=matcher, nlp=nlp, variant_to_canonical=variant_to_canonical)


def compile_skill_patterns(skill_vocabulary: list[str], nlp=None, extra_synonyms: dict[str, list[str]] | None = None):
    return create_phrase_matcher(nlp or spacy.blank("en"), skill_vocabulary, extra_synonyms=extra_synonyms)


def extract_skills(text, skill_matcher: SkillMatcher) -> list[str]:
    if pd.isna(text) or not str(text).strip():
        return []

    doc = skill_matcher.nlp.make_doc(str(text))
    matches = skill_matcher.matcher(doc)
    canonical_skills = set()

    for match_id, start, end in matches:
        phrase = doc[start:end].text
        canonical = skill_matcher.variant_to_canonical.get(skill_key(phrase), skill_matcher.nlp.vocab.strings[match_id])
        canonical_skills.add(normalize_skill_text(canonical))

    return sorted(canonical_skills, key=lambda value: value.lower())
