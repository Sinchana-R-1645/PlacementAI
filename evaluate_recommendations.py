import pandas as pd
import re
from pathlib import Path

# File paths
ROLES_PATH = Path("data/job_roles.csv")
EVAL_PATH = Path("data/recommendation_eval.csv")
REPORT_PATH = Path("reports/recommendation_evaluation.csv")


def normalize_skills(skills_text):
    """Convert comma-separated skills into a normalized set."""
    if pd.isna(skills_text):
        return set()

    return {
        skill.strip().casefold()
        for skill in re.split(r"[,;\n]", str(skills_text))
        if skill.strip()
    }


def rank_job_roles(student_skills, roles_df):
    """Rank roles using skill overlap, matching the app's approach."""
    student_skill_set = normalize_skills(student_skills)

    ranked_roles = []
    seen_skill_sets = set()

    for _, row in roles_df.iterrows():
        title = str(row.get("Job Title", "")).strip()

        if not title:
            continue

        required_skills = normalize_skills(row.get("Skills", ""))

        # Skip roles without usable skill information.
        if not required_skills:
            continue

        # Avoid displaying multiple roles with identical skill sets.
        skill_set_key = frozenset(required_skills)

        if skill_set_key in seen_skill_sets:
            continue

        seen_skill_sets.add(skill_set_key)

        matched_skills = student_skill_set & required_skills
        missing_skills = required_skills - student_skill_set

        percentage = (
            len(matched_skills) / len(required_skills) * 100
        )

        ranked_roles.append({
            "title": title,
            "percentage": percentage,
            "matched_count": len(matched_skills),
            "matched_skills": ", ".join(sorted(matched_skills)),
            "required_skill_count": len(required_skills),
        })

    # Match the app's ranking and tie-breaking order.
    ranked_roles.sort(
        key=lambda role: (
            role["percentage"],
            role["matched_count"],
            role["title"].casefold(),
        ),
        reverse=True,
    )

    return ranked_roles


def main():
    roles_df = pd.read_csv(ROLES_PATH).fillna("")
    eval_df = pd.read_csv(EVAL_PATH).fillna("")

    available_titles = {
        str(title).strip().casefold()
        for title in roles_df["Job Title"]
    }

    results = []

    for _, profile in eval_df.iterrows():
        profile_id = str(profile["profile_id"])
        student_skills = profile["student_skills"]

        relevant_titles = {
            title.strip().casefold()
            for title in str(profile["relevant_job_titles"]).split(";")
            if title.strip()
        }

        # Stop if a relevance label is not in the dataset.
        invalid_titles = relevant_titles - available_titles

        if invalid_titles:
            raise ValueError(
                f"{profile_id} has unknown job titles: "
                f"{sorted(invalid_titles)}"
            )

        ranked = rank_job_roles(student_skills, roles_df)

        for k in (3, 5):
            top_k = ranked[:k]
            recommended_titles = {
                role["title"].casefold()
                for role in top_k
            }

            relevant_found = len(
                recommended_titles & relevant_titles
            )

            precision = relevant_found / k

            results.append({
                "profile_id": profile_id,
                "k": k,
                "recommendations_returned": len(top_k),
                "relevant_found": relevant_found,
                "precision_at_k": round(precision, 4),
                "recommended_titles": " | ".join(
                    role["title"] for role in top_k
                ),
                "relevant_titles": " | ".join(
                    sorted(relevant_titles)
                ),
            })

    report = pd.DataFrame(results)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(REPORT_PATH, index=False)

    print("\nJOB ROLE RECOMMENDATION EVALUATION")
    print("=" * 45)

    for k in (3, 5):
        subset = report[report["k"] == k]
        mean_precision = subset["precision_at_k"].mean()

        print(
            f"Mean Precision@{k}: "
            f"{mean_precision:.4f} ({mean_precision * 100:.2f}%)"
        )

    print("\nIndividual profile results:")
    print(
        report[
            ["profile_id", "k", "relevant_found", "precision_at_k"]
        ].to_string(index=False)
    )

    print(f"\nDetailed report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()