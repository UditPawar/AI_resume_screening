import os
import pickle
import sys
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TORCH"] = "1"

import pandas as pd
import plotly.express as px
import streamlit as st
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import detect_resume_schema, get_project_paths, load_project_data
from src.matcher import (
    SENTENCE_TRANSFORMERS_INSTALL_MESSAGE,
    compute_sentence_transformer_similarity,
    compute_tfidf_similarity,
    is_sentence_transformers_available,
    similarity_to_score,
)
from src.preprocessing import clean_resume_dataframe, clean_resume_text, load_spacy_model, preprocess_texts_with_spacy
from src.recommendations import add_candidate_recommendations, list_to_string, skill_gap_analysis, train_role_predictor
from src.scoring import add_final_scores
from src.skill_extractor import build_skill_vocabulary, create_phrase_matcher, extract_skills
from src.visualization import top_extracted_skills_frame


st.set_page_config(page_title="AI Resume Screening", layout="wide")


DEFAULT_JOB_DESCRIPTIONS = {
    "Data Scientist": (
        "We are hiring a Data Scientist with strong Python, SQL, statistics, machine learning, "
        "data analysis, pandas, NumPy, scikit-learn, visualization, and business problem solving skills."
    ),
    "Machine Learning Engineer": (
        "Build production machine learning systems using Python, scikit-learn, PyTorch, Docker, APIs, "
        "cloud platforms, model evaluation, feature engineering, and MLOps practices."
    ),
    "NLP Engineer": (
        "Design NLP systems for text classification, semantic search, information extraction, spaCy pipelines, "
        "transformers, sentence embeddings, Python, model evaluation, and API deployment."
    ),
    "Data Analyst": (
        "Analyze business data using SQL, Excel, Python, pandas, statistics, dashboards, Tableau, Power BI, "
        "data cleaning, reporting, visualization, and stakeholder communication."
    ),
    "Python Developer": (
        "Develop backend applications using Python, APIs, SQL, Git, testing, object oriented programming, "
        "Django or Flask, debugging, software design, and deployment best practices."
    ),
}


def load_config(paths):
    with open(paths["config"], "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


@st.cache_resource(show_spinner="Loading spaCy model...")
def cached_spacy_model(model_name: str):
    return load_spacy_model(model_name)


@st.cache_data(show_spinner="Loading and preparing resume data...")
def cached_project_data(project_root: str):
    paths = get_project_paths(Path(project_root))
    data = load_project_data(paths["raw_data"])
    schema = detect_resume_schema(data["training"], data["job_roles"])
    return data, schema


@st.cache_data(show_spinner="Cleaning and preprocessing resumes...")
def cached_resume_frame(project_root: str, spacy_model_name: str):
    paths = get_project_paths(Path(project_root))
    data, schema = cached_project_data(project_root)
    nlp = cached_spacy_model(spacy_model_name)

    resume_text_col = schema["resume_text_col"]
    if resume_text_col is None:
        raise ValueError("Could not detect a resume text column in training_data.csv.")

    resume_df = clean_resume_dataframe(data["training"], resume_text_col=resume_text_col)
    resume_df["processed_text"] = preprocess_texts_with_spacy(resume_df["cleaned_text"].fillna("").tolist(), nlp)

    skill_vocabulary = build_skill_vocabulary(
        data["skills_list"],
        data["skills_database"],
        resume_df=resume_df,
        job_roles_df=data["job_roles"],
        skills_col=schema["skills_col"],
        job_required_skills_col=schema["job_required_skills_col"],
    )
    skill_matcher = create_phrase_matcher(nlp, skill_vocabulary)
    resume_df["extracted_skills"] = resume_df[resume_text_col].apply(lambda text: extract_skills(text, skill_matcher))
    resume_df["num_extracted_skills"] = resume_df["extracted_skills"].apply(len)

    return resume_df, data["job_roles"], schema, skill_vocabulary, paths


@st.cache_resource(show_spinner="Loading role prediction model...")
def cached_role_predictor(project_root: str, text_column: str, label_column: str | None, random_state: int):
    paths = get_project_paths(Path(project_root))
    model_path = paths["models"] / "role_prediction_model.pkl"
    if model_path.exists():
        with open(model_path, "rb") as file:
            return pickle.load(file), {"model_path": model_path, "loaded_from_disk": True}

    resume_df, _, _, _, _ = cached_resume_frame(project_root, load_config(paths)["nlp"]["spacy_model"])
    model, metrics = train_role_predictor(
        resume_df,
        text_column,
        label_column,
        random_state=random_state,
        model_path=model_path,
        verbose=False,
    )
    metrics["model_path"] = model_path
    metrics["loaded_from_disk"] = False
    return model, metrics


def build_score_weights(config):
    scoring = config.get("scoring", {})
    return {
        "semantic_score": scoring.get("semantic_similarity_weight", 0.50),
        "skill_match_percentage": scoring.get("skill_match_weight", 0.30),
        "experience_relevance_score": scoring.get("experience_relevance_weight", 0.10),
        "role_category_match_score": scoring.get("role_category_match_weight", 0.10),
    }


def process_job_description(job_title, job_category, required_experience, job_description, nlp, skill_matcher):
    cleaned_description = clean_resume_text(job_description)
    processed_description = preprocess_texts_with_spacy([cleaned_description], nlp)[0]
    required_skills = extract_skills(job_description, skill_matcher)
    return {
        "job_title": job_title,
        "category": job_category,
        "required_experience_years": required_experience,
        "job_description": job_description,
        "cleaned_description": cleaned_description,
        "processed_description": processed_description,
        "required_skills": required_skills,
    }


def rank_candidates(resume_df, selected_job, schema, score_weights, model_name):
    scored_df = resume_df.copy()
    candidate_texts = scored_df["processed_text"].fillna("").astype(str).tolist()
    job_text = selected_job["processed_description"]

    tfidf_similarity, _ = compute_tfidf_similarity(candidate_texts, job_text)
    scored_df["tfidf_similarity"] = tfidf_similarity
    scored_df["tfidf_score"] = similarity_to_score(scored_df["tfidf_similarity"])

    available, availability_error = is_sentence_transformers_available()
    if available:
        try:
            semantic_similarity, _ = compute_sentence_transformer_similarity(candidate_texts, job_text, model_name=model_name)
            semantic_method = f"Sentence Transformer: {model_name}"
        except Exception as exc:
            st.warning("Sentence Transformer failed during scoring. Emergency TF-IDF fallback is being used.")
            st.caption(f"{type(exc).__name__}: {exc}")
            semantic_similarity = tfidf_similarity
            semantic_method = "TF-IDF emergency fallback"
    else:
        st.warning("Sentence Transformers is unavailable. Emergency TF-IDF fallback is being used.")
        if availability_error is not None:
            st.caption(f"{type(availability_error).__name__}: {availability_error}")
        st.caption(SENTENCE_TRANSFORMERS_INSTALL_MESSAGE)
        semantic_similarity = tfidf_similarity
        semantic_method = "TF-IDF emergency fallback"

    scored_df["semantic_similarity"] = semantic_similarity
    scored_df["semantic_score"] = similarity_to_score(scored_df["semantic_similarity"])

    scored_df = add_final_scores(
        scored_df,
        selected_job=selected_job,
        selected_role=selected_job["job_title"],
        required_skills=selected_job["required_skills"],
        resume_text_col=schema["resume_text_col"],
        experience_col=schema["experience_col"],
        role_col=schema["role_col"],
        category_col=schema["category_col"],
        weights=score_weights,
    )

    ranked = scored_df.sort_values("final_score", ascending=False).reset_index(drop=True)
    ranked["rank"] = range(1, len(ranked) + 1)
    return ranked, semantic_method


def prepare_export_frame(df):
    export_df = df.copy()
    for column in export_df.columns:
        if export_df[column].apply(lambda value: isinstance(value, list)).any():
            export_df[column] = export_df[column].apply(list_to_string)
    return export_df


def render_candidate_detail(row):
    st.subheader(f"Candidate Rank {int(row['rank'])}")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Final ATS Score", f"{row['final_score']:.1f}")
    metric_cols[1].metric("Semantic Score", f"{row['semantic_score']:.1f}")
    metric_cols[2].metric("Skill Match", f"{row['skill_match_percentage']:.1f}")
    metric_cols[3].metric("Recommendation", row["recommendation"])

    detail_tabs = st.tabs(["Profile", "Strengths", "Weaknesses", "Interview", "Resume"])
    with detail_tabs[0]:
        st.write(f"**Predicted role:** {row.get('predicted_role', 'Unknown')}")
        st.write(f"**Recruiter recommendation:** {row.get('recruiter_recommendation', '')}")
        st.write(f"**Matching skills:** {list_to_string(row.get('matching_skills', [])) or 'None'}")
        st.write(f"**Missing skills:** {list_to_string(row.get('missing_skills', [])) or 'None'}")
    with detail_tabs[1]:
        for item in row.get("strengths", []):
            st.success(item)
    with detail_tabs[2]:
        for item in row.get("weaknesses", []):
            st.warning(item)
        st.info(row.get("resume_improvement_suggestions", ""))
    with detail_tabs[3]:
        for question in row.get("interview_questions", []):
            st.write(f"- {question}")
    with detail_tabs[4]:
        st.write(row.get("resume_preview", ""))


def main():
    paths = get_project_paths(PROJECT_ROOT)
    config = load_config(paths)
    spacy_model_name = config["nlp"]["spacy_model"]
    sentence_model_name = config["nlp"]["sentence_transformer_model"]
    random_state = config["project"]["random_state"]

    st.title("AI Resume Screening & Job Matching System")
    st.caption("Professional recruiter dashboard powered by spaCy, scikit-learn, PyTorch, and Sentence Transformers.")

    with st.sidebar:
        st.header("Screening Setup")
        selected_template = st.selectbox("Job template", list(DEFAULT_JOB_DESCRIPTIONS.keys()))
        job_title = st.text_input("Target role", value=selected_template)
        job_category = st.text_input("Role category", value="Technology")
        required_experience = st.number_input("Required experience years", min_value=0.0, max_value=30.0, value=3.0, step=0.5)
        top_n = st.slider("Candidates to display", min_value=5, max_value=100, value=20, step=5)
        run_screening = st.button("Run Screening", type="primary", use_container_width=True)

    data, schema = cached_project_data(str(PROJECT_ROOT))
    nlp = cached_spacy_model(spacy_model_name)
    resume_df, _, schema, skill_vocabulary, paths = cached_resume_frame(str(PROJECT_ROOT), spacy_model_name)
    skill_matcher = create_phrase_matcher(nlp, skill_vocabulary)

    st.info(f"Loaded {len(resume_df):,} resumes from `{paths['raw_data']}`.")

    job_description = st.text_area(
        "Job description",
        value=DEFAULT_JOB_DESCRIPTIONS[selected_template],
        height=180,
        help="Paste a real job description here. The app extracts required skills and ranks candidates against it.",
    )

    selected_job = process_job_description(job_title, job_category, required_experience, job_description, nlp, skill_matcher)

    skill_chip_text = ", ".join(selected_job["required_skills"]) if selected_job["required_skills"] else "No required skills detected"
    st.write(f"**Detected required skills:** {skill_chip_text}")

    if not run_screening:
        st.stop()

    with st.spinner("Ranking candidates with the same backend logic as the notebook..."):
        ranked_candidates, semantic_method = rank_candidates(
            resume_df,
            selected_job,
            schema,
            build_score_weights(config),
            sentence_model_name,
        )

        role_predictor, role_metrics = cached_role_predictor(
            str(PROJECT_ROOT),
            "processed_text",
            schema["role_col"] or schema["category_col"],
            random_state,
        )
        if role_predictor is not None:
            ranked_candidates["predicted_role"] = role_predictor.predict(ranked_candidates["processed_text"].fillna(""))
        else:
            ranked_candidates["predicted_role"] = "Unknown"

        ranked_candidates = add_candidate_recommendations(ranked_candidates, selected_job["job_title"])
        ranked_candidates["matching_skills_text"] = ranked_candidates["matching_skills"].apply(list_to_string)
        ranked_candidates["missing_skills_text"] = ranked_candidates["missing_skills"].apply(list_to_string)
        ranked_candidates["strengths_text"] = ranked_candidates["strengths"].apply(list_to_string)
        ranked_candidates["weaknesses_text"] = ranked_candidates["weaknesses"].apply(list_to_string)
        ranked_candidates["interview_questions_text"] = ranked_candidates["interview_questions"].apply(list_to_string)
        ranked_candidates["resume_preview"] = ranked_candidates[schema["resume_text_col"]].astype(str).str.slice(0, 450)
        gap_df = skill_gap_analysis(ranked_candidates, top_n_candidates=25)

    st.success(f"Screening complete. Similarity method: {semantic_method}")

    top_candidates = ranked_candidates.head(top_n).copy()
    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Candidates Scored", f"{len(ranked_candidates):,}")
    kpi_cols[1].metric("Top ATS Score", f"{top_candidates['final_score'].max():.1f}")
    kpi_cols[2].metric("Avg Skill Match", f"{top_candidates['skill_match_percentage'].mean():.1f}")
    kpi_cols[3].metric("Detected Job Skills", len(selected_job["required_skills"]))

    table_columns = [
        "rank",
        schema["candidate_id_col"],
        schema["role_col"],
        "predicted_role",
        "semantic_score",
        "skill_match_percentage",
        "final_score",
        "recommendation",
        "missing_skills_text",
    ]
    table_columns = [column for column in table_columns if column and column in top_candidates.columns]
    st.subheader("Candidate Ranking")
    st.dataframe(top_candidates[table_columns], use_container_width=True, hide_index=True)

    chart_tab, detail_tab, export_tab = st.tabs(["Charts", "Candidate Detail", "Export"])
    with chart_tab:
        chart_cols = st.columns(2)
        with chart_cols[0]:
            fig = px.bar(
                top_candidates,
                x="rank",
                y="final_score",
                color="recommendation",
                title="Top Candidate ATS Scores",
                hover_data=["semantic_score", "skill_match_percentage", "predicted_role"],
            )
            st.plotly_chart(fig, use_container_width=True)
        with chart_cols[1]:
            fig = px.histogram(ranked_candidates, x="final_score", color="recommendation", nbins=30, title="ATS Score Distribution")
            st.plotly_chart(fig, use_container_width=True)

        chart_cols = st.columns(2)
        with chart_cols[0]:
            top_skills_df = top_extracted_skills_frame(resume_df, top_n=20)
            fig = px.bar(top_skills_df, x="count", y="skill", orientation="h", title="Top Extracted Resume Skills")
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)
        with chart_cols[1]:
            if not gap_df.empty:
                fig = px.bar(gap_df.head(15), x="count", y="missing_skill", orientation="h", title="Most Common Missing Skills")
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig, use_container_width=True)

        if role_metrics.get("accuracy") is not None:
            st.caption(f"Saved role model accuracy: {role_metrics['accuracy']:.4f}")
        st.caption(f"Role model source: {role_metrics.get('model_path', paths['models'] / 'role_prediction_model.pkl')}")

    with detail_tab:
        candidate_options = {
            (
                f"Rank {int(row['rank'])} | Score {row['final_score']:.1f} | "
                f"{row.get(schema['candidate_id_col'], 'Candidate') if schema['candidate_id_col'] else 'Candidate'}"
            ): idx
            for idx, row in top_candidates.iterrows()
        }
        selected_label = st.selectbox("Select candidate", list(candidate_options.keys()))
        render_candidate_detail(top_candidates.loc[candidate_options[selected_label]])

    with export_tab:
        export_columns = [
            "rank",
            schema["candidate_id_col"],
            schema["role_col"],
            schema["category_col"],
            "predicted_role",
            "semantic_score",
            "skill_match_percentage",
            "experience_relevance_score",
            "role_category_match_score",
            "final_score",
            "recommendation",
            "matching_skills_text",
            "missing_skills_text",
            "strengths_text",
            "weaknesses_text",
            "recruiter_recommendation",
            "resume_improvement_suggestions",
            "interview_questions_text",
        ]
        export_columns = [column for column in export_columns if column and column in ranked_candidates.columns]
        export_df = prepare_export_frame(ranked_candidates[export_columns])
        csv_data = export_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download ranked candidates CSV",
            data=csv_data,
            file_name="ranked_candidates_streamlit.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.dataframe(export_df.head(50), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
