from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns


def _ensure_parent(save_path: Path | None):
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)


def save_plotly(fig, save_path: Path | None):
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(save_path)


def plot_role_distribution(resume_df: pd.DataFrame, role_col: str | None, category_col: str | None, save_path: Path | None = None):
    selected_col = role_col if role_col and role_col in resume_df.columns else category_col
    if not selected_col or selected_col not in resume_df.columns:
        return None

    plt.figure(figsize=(12, 6))
    counts = resume_df[selected_col].value_counts().head(15)
    sns.barplot(x=counts.values, y=counts.index, palette="viridis")
    plt.title(f"Top {selected_col.replace('_', ' ').title()} Distribution")
    plt.xlabel("Resume Count")
    plt.ylabel(selected_col.replace("_", " ").title())
    plt.tight_layout()
    _ensure_parent(save_path)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=160)
    plt.show()
    return counts


def top_extracted_skills_frame(resume_df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    skill_counter = Counter()
    for skills in resume_df["extracted_skills"]:
        skill_counter.update(skills)
    return pd.DataFrame(skill_counter.most_common(top_n), columns=["skill", "count"])


def plot_top_extracted_skills(resume_df: pd.DataFrame, top_n: int = 20, save_path: Path | None = None):
    top_skills_df = top_extracted_skills_frame(resume_df, top_n=top_n)
    fig = px.bar(top_skills_df, x="count", y="skill", orientation="h", title="Top Extracted Skills", text="count")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, xaxis_title="Frequency", yaxis_title="Skill")
    save_plotly(fig, save_path)
    fig.show()
    return fig


def plot_score_distribution(ranked_candidates: pd.DataFrame, selected_role: str, save_path: Path | None = None):
    fig = px.histogram(
        ranked_candidates,
        x="final_score",
        color="recommendation",
        nbins=30,
        title=f"Candidate Score Distribution For {selected_role}",
    )
    fig.update_layout(xaxis_title="Final Score", yaxis_title="Candidate Count")
    save_plotly(fig, save_path)
    fig.show()
    return fig


def plot_top_candidates(ranked_candidates: pd.DataFrame, candidate_id_col: str | None = None, top_n: int = 10, save_path: Path | None = None):
    chart_df = ranked_candidates.head(top_n).copy()
    label_col = candidate_id_col if candidate_id_col and candidate_id_col in chart_df.columns else "rank"
    chart_df["candidate_label"] = chart_df[label_col].astype(str)
    fig = px.bar(
        chart_df,
        x="candidate_label",
        y="final_score",
        color="recommendation",
        title=f"Top {top_n} Candidates By Final Score",
        text="final_score",
        hover_data=["semantic_score", "skill_match_percentage", "experience_relevance_score"],
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    fig.update_layout(xaxis_title="Candidate", yaxis_title="Final Score")
    save_plotly(fig, save_path)
    fig.show()
    return fig


def plot_missing_skills(gap_df: pd.DataFrame, top_n: int = 15, save_path: Path | None = None):
    if gap_df.empty:
        return None
    fig = px.bar(gap_df.head(top_n), x="count", y="missing_skill", orientation="h", title="Most Common Missing Skills", text="count")
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, xaxis_title="Missing Count", yaxis_title="Skill")
    save_plotly(fig, save_path)
    fig.show()
    return fig


def plot_confusion_matrix(confusion_matrix_values, labels, save_path: Path | None = None, max_labels: int = 30):
    if confusion_matrix_values is None or labels is None:
        return None

    matrix = confusion_matrix_values
    display_labels = labels
    if len(labels) > max_labels:
        matrix = confusion_matrix_values[:max_labels, :max_labels]
        display_labels = labels[:max_labels]

    plt.figure(figsize=(14, 10))
    sns.heatmap(matrix, cmap="Blues", xticklabels=display_labels, yticklabels=display_labels, cbar=True)
    plt.title("Role Prediction Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    _ensure_parent(save_path)
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=160)
    plt.show()
    return matrix
