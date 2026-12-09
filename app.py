from pathlib import Path
import json
from datetime import datetime, timezone

import joblib
import pandas as pd
import re
import requests
import streamlit as st
from jooble_api import search_jooble
from auth import get_supabase_client, show_auth_page


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PlacementAI | Student Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent

# Keep Random Forest as the default model.
MODEL_PATH = BASE_DIR / "models" / "placement_model.pkl"

# Temporary local testing: set to True to test Logistic Regression.
TEST_LOGISTIC_MODEL = True

if TEST_LOGISTIC_MODEL:
    MODEL_PATH = BASE_DIR / "models" / "placement_model_logistic.pkl"

PLACEMENT_DATA_PATH = BASE_DIR / "data" / "placement_dataset.csv"
JOB_DATA_PATH = BASE_DIR / "data" / "job_roles.csv"


# ============================================================
# MODERN DASHBOARD STYLING
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #0b1020;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 16, 32, 0.95);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111a32 0%, #101426 100%);
        border-right: 1px solid #273452;
    }

    [data-testid="stSidebar"] * {
        color: #edf2ff;
    }

    .hero {
        background: linear-gradient(120deg, #18284d, #25245a 60%, #173e55);
        padding: 34px;
        border: 1px solid #394875;
        border-radius: 22px;
        margin-bottom: 24px;
    }

    .hero h1 {
        color: #ffffff;
        font-size: 36px;
        font-weight: 800;
        margin: 0 0 10px 0;
    }

    .hero p {
        color: #d0dcff;
        font-size: 15px;
        margin: 0;
        line-height: 1.8;
    }

    .eyebrow {
        color: #9cc8ff;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 12px;
    }

    .section-heading {
        font-size: 23px;
        font-weight: 750;
        color: #f3f6ff;
        margin: 24px 0 14px 0;
    }

    .metric-card {
        background: linear-gradient(145deg, #17223c, #151b30);
        border: 1px solid #2c3b5b;
        border-radius: 16px;
        padding: 20px;
        min-height: 120px;
        margin-bottom: 12px;
    }

    .metric-label {
        color: #a9b8d7;
        font-size: 13px;
        margin-bottom: 12px;
    }

    .metric-value {
        color: #ffffff;
        font-size: 27px;
        font-weight: 800;
    }

    .feature-card {
        background: linear-gradient(145deg, #17223c, #12182a);
        border: 1px solid #2b3b5d;
        border-radius: 17px;
        padding: 21px;
        min-height: 170px;
        margin-bottom: 10px;
    }

    .feature-icon {
        font-size: 28px;
        margin-bottom: 12px;
    }

    .feature-title {
        color: #f2f5ff;
        font-weight: 750;
        font-size: 17px;
        margin-bottom: 8px;
    }

    .feature-description {
        color: #aebcda;
        font-size: 13px;
        line-height: 1.7;
    }

    .info-banner {
        background: #172743;
        border: 1px solid #344b73;
        border-radius: 12px;
        padding: 15px;
        color: #dce8ff;
        margin: 12px 0;
    }

    div.stButton > button {
        border-radius: 10px;
        min-height: 42px;
        font-weight: 650;
        border: 1px solid #526ca4;
        transition: 0.2s ease;
    }

    div.stButton > button:hover {
        border-color: #8fb6ff;
        color: #ffffff;
    }

    div[data-testid="stForm"] {
        background: #121a2d;
        border: 1px solid #293956;
        border-radius: 15px;
        padding: 20px;
    }

    h1, h2, h3 {
        color: #f4f6ff;
    }

    p, label {
        color: #d5def1;
    }

    [data-testid="stMetric"] {
        background: #151e33;
        border: 1px solid #293956;
        padding: 16px;
        border-radius: 13px;
    }

    .footer {
        color: #8191b1;
        font-size: 12px;
        text-align: center;
        padding: 25px 0 10px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# AUTHENTICATION
# ============================================================

if "student_id" not in st.session_state:
    show_auth_page()
    st.stop()

try:
    supabase = get_supabase_client()

    access_token = st.session_state.get("access_token")
    refresh_token = st.session_state.get("refresh_token")

    if not access_token or not refresh_token:
        raise RuntimeError("Your login session is missing.")

    supabase.auth.set_session(access_token, refresh_token)

except Exception:
    for key in (
        "student_id",
        "student_email",
        "access_token",
        "refresh_token",
    ):
        st.session_state.pop(key, None)

    st.warning("Your session has expired. Please log in again.")
    show_auth_page()
    st.stop()

student_id = str(st.session_state["student_id"])
student_email = st.session_state.get("student_email", "")


# ============================================================
# LOAD MODEL AND DATASETS
# ============================================================

@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)

    if isinstance(bundle, dict) and "model" in bundle:
        return bundle["model"]

    return bundle


@st.cache_data
def load_datasets():
    placement_df = pd.read_csv(PLACEMENT_DATA_PATH)
    jobs_df = pd.read_csv(JOB_DATA_PATH)
    return placement_df, jobs_df


try:
    model = load_model()
    placement_df, jobs_df = load_datasets()

except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")
    st.info(
        "Check models/placement_model.pkl and the CSV files "
        "inside the data folder."
    )
    st.stop()

except Exception as error:
    st.error(f"Could not load the model or datasets: {error}")
    st.stop()


jobs_df.columns = jobs_df.columns.astype(str).str.strip()

required_job_columns = [
    "Job Title",
    "Job Description",
    "Skills",
    "Certifications",
]

missing_columns = [
    column
    for column in required_job_columns
    if column not in jobs_df.columns
]

if missing_columns:
    st.error(f"Missing columns in job_roles.csv: {missing_columns}")
    st.stop()

for column in required_job_columns:
    jobs_df[column] = jobs_df[column].fillna("")

jobs_df["Job Title"] = jobs_df["Job Title"].astype(str)

job_titles = sorted(
    title
    for title in jobs_df["Job Title"].unique().tolist()
    if title.strip()
)


def get_grouped_feature_importance(model, input_columns):
    """
    Group Random Forest feature importances or Logistic Regression
    coefficient magnitudes by their original input features.
    """
    try:
        if not hasattr(model, "named_steps"):
            return None

        preprocessor = model.named_steps.get("preprocessor")
        classifier = model.named_steps.get("classifier")

        if preprocessor is None or classifier is None:
            return None

        transformed_names = preprocessor.get_feature_names_out()

        # Random Forest: use built-in feature importances.
        if hasattr(classifier, "feature_importances_"):
            values = classifier.feature_importances_
            explanation_type = "importance"

        # Logistic Regression: use absolute coefficient magnitudes.
        elif hasattr(classifier, "coef_"):
            values = abs(classifier.coef_).mean(axis=0)
            explanation_type = "coefficient"

        else:
            return None

        if len(transformed_names) != len(values):
            return None

        grouped = {column: 0.0 for column in input_columns}

        for transformed_name, value in zip(transformed_names, values):
            clean_name = transformed_name.split("__", 1)[-1]

            matches = [
                column
                for column in input_columns
                if clean_name == column
                or clean_name.startswith(f"{column}_")
            ]

            if matches:
                original_column = max(matches, key=len)
                grouped[original_column] += float(value)

        result = pd.DataFrame(
            [
                {"Feature": feature, "Importance": importance}
                for feature, importance in grouped.items()
            ]
        )

        total = result["Importance"].sum()

        if total > 0:
            result["Importance"] = result["Importance"] / total

        result = result.sort_values(
            "Importance", ascending=False
        ).reset_index(drop=True)

        result.attrs["explanation_type"] = explanation_type

        return result

    except (AttributeError, KeyError, TypeError, ValueError):
        return None


# ============================================================
# CLOUD STORAGE HELPERS
# ============================================================

def cloud_select(table_name):
    """Return rows belonging to the currently authenticated student."""
    return (
        supabase.table(table_name)
        .select("*")
        .eq("user_id", student_id)
        .execute()
    )


def cloud_save(table_name, record):
    """Save a record associated with the authenticated student."""
    payload = {
        **record,
        "user_id": student_id,
    }

    return supabase.table(table_name).insert(payload).execute()


def get_student_profile():
    response = (
        supabase.table("placementai_student_profiles")
        .select("*")
        .eq("user_id", student_id)
        .limit(1)
        .execute()
    )

    if response.data:
        return response.data[0]

    return {}




def save_student_profile(
    full_name,
    course,
    graduation_year,
    skills,
    experience_level="Fresher",
    work_experience_years=0,
    internship_experience_months=0,
    project_experience="",
):
    # IMPORTANT:
    # Reuse the globally authenticated Supabase client.
    # Do not create a new client inside this function.

    payload = {
        "user_id": student_id,
        "full_name": full_name.strip(),
        "course": course.strip(),
        "graduation_year": int(graduation_year),
        "skills": skills.strip(),
        "experience_level": experience_level,
        "work_experience_years": float(work_experience_years),
        "internship_experience_months": int(
            internship_experience_months
        ),
        "project_experience": project_experience.strip(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    # Check whether this student's profile already exists.
    existing_profile = (
        supabase.table("placementai_student_profiles")
        .select("user_id")
        .eq("user_id", student_id)
        .limit(1)
        .execute()
    )

    if existing_profile.data:
        # Update the existing profile.
        response = (
            supabase.table("placementai_student_profiles")
            .update(payload)
            .eq("user_id", student_id)
            .execute()
        )
    else:
        # Insert a new profile.
        response = (
            supabase.table("placementai_student_profiles")
            .insert(payload)
            .execute()
        )

    return response


def save_history(action, result, details):
    """Persist prediction or analysis history in Supabase."""
    return cloud_save(
        "placementai_prediction_history",
        {
            "action": action,
            "prediction": str(result),
            "confidence": None,
            "input_data": details,
        },
    )


def normalize_skills(skills_text):
    """Convert comma-separated skills into normalized skill names."""
    return {
        skill.strip().casefold()
        for skill in str(skills_text).split(",")
        if skill.strip()
    }


def render_saved_details(details):
    """Display saved analysis details in a readable format."""
    if isinstance(details, str):
        try:
            details = json.loads(details)
        except (json.JSONDecodeError, TypeError):
            st.write(details)
            return

    if not isinstance(details, dict):
        st.write(details)
        return

    for key, value in details.items():
        label = key.replace("_", " ").title()

        if isinstance(value, (list, dict)):
            st.write(f"**{label}:**")
            st.json(value)
        else:
            st.write(f"**{label}:** {value}")



# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

workspace_pages = [
    "🏠 Dashboard",
    "👤 Student Profile",
    "📊 Placement Prediction",
    "💼 Job Role Recommendations",
    "🧩 Skill Gap Analysis",
    "🌐 Live Job Vacancies",
    "☁️ Cloud Storage",
]

# Handle navigation requests from dashboard cards BEFORE
# creating the sidebar radio widget.
if "navigation_target" in st.session_state:
    requested_page = st.session_state.pop("navigation_target")

    if requested_page in workspace_pages:
        st.session_state["workspace_navigation"] = requested_page

# Set the default page.
if "workspace_navigation" not in st.session_state:
    st.session_state["workspace_navigation"] = "🏠 Dashboard"

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 22px 0 18px 0;">
            <div style="font-size: 34px;">🎓</div>
            <h1 style="font-size: 30px; margin-bottom: 4px;">
                PlacementAI
            </h1>
            <div style="color: #8fb6ff; font-size: 13px;">
                YOUR CAREER COMPANION
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### WORKSPACE")

    page = st.radio(
        "Navigate",
        workspace_pages,
        key="workspace_navigation",
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("### SIGNED-IN STUDENT")
    st.write(student_email or "Student")

    if st.button(
        "🚪 Log Out",
        key="sidebar_logout",
        use_container_width=True,
    ):
        try:
            supabase.auth.sign_out()
        except Exception:
            pass

        for key in (
            "student_id",
            "student_email",
            "access_token",
            "refresh_token",
            "navigation_target",
            "workspace_navigation",
        ):
            st.session_state.pop(key, None)

        st.rerun()


# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">YOUR CAREER COMPANION</div>
            <h1>Welcome to PlacementAI 🎓</h1>
            <p>
                Predict placement readiness, explore career paths,
                identify skill gaps, and follow a personalized learning plan.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Six workspace feature cards.
    # Career Overview has been removed.
    dashboard_cards = [
        (
            "👤",
            "Student Profile",
            "Manage your academic details, skills, and experience.",
            "👤 Student Profile",
        ),
        (
            "📊",
            "Placement Prediction",
            "Estimate placement readiness from your profile.",
            "📊 Placement Prediction",
        ),
        (
            "💼",
            "Job Role Recommendations",
            "Explore suitable job roles, required skills, and certifications.",
            "💼 Job Role Recommendations",
        ),
        (
            "🧩",
            "Skill Gap Analysis",
            "Identify missing skills and follow your learning roadmap.",
            "🧩 Skill Gap Analysis",
        ),
        (
            "🌐",
            "Live Job Vacancies",
            "Explore job listings and compare them with your skills.",
            "🌐 Live Job Vacancies",
        ),
        (
            "☁️",
            "Cloud Storage",
            "Access your saved student information and history.",
            "☁️ Cloud Storage",
        ),
    ]

    # Display three cards per row.
    for start in range(0, len(dashboard_cards), 3):

        card_columns = st.columns(3)

        for column, card in zip(
            card_columns,
            dashboard_cards[start:start + 3],
        ):

            icon, title, description, target_page = card

            with column:

                st.markdown(
                    f"""
                    <div class="feature-card">
                        <div class="feature-icon">{icon}</div>
                        <div class="feature-title">{title}</div>
                        <div class="feature-description">
                            {description}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if st.button(
                    f"Open {title}",
                    key=f"dashboard_open_{target_page}",
                    use_container_width=True,
                ):
                    st.session_state["navigation_target"] = target_page
                    st.rerun()

    # --------------------------------------------------------
    # STUDENT PROFILE OVERVIEW
    # --------------------------------------------------------

    try:
        profile = get_student_profile()

        st.markdown("### Your profile")

        if profile:

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Course",
                profile.get("course") or "Not specified",
            )

            col2.metric(
                "Graduation year",
                profile.get("graduation_year") or "Not specified",
            )

            col3.metric(
                "Skills listed",
                len(
                    normalize_skills(
                        profile.get("skills", "")
                    )
                ),
            )

        else:
            st.info(
                "Complete your Student Profile to personalize your experience."
            )

    except Exception as error:
        st.warning("Could not load your profile.")
        st.caption(str(error))




# ============================================================
# STUDENT PROFILE
# ============================================================


elif page == "👤 Student Profile":

    st.header("👤 Student Profile")

    st.write(
        "Maintain your academic details, skills, work experience, "
        "internships, and projects to personalize job recommendations."
    )

    try:
        profile = get_student_profile() or {}
    except Exception as error:
        profile = {}
        st.error("Could not load your student profile.")
        st.caption(str(error))

    experience_levels = [
        "Fresher",
        "Internship",
        "Entry-level",
        "Experienced",
    ]

    saved_level = profile.get("experience_level", "Fresher")
    if saved_level not in experience_levels:
        saved_level = "Fresher"

    with st.form("student_profile_form"):

        st.subheader("Academic Information")

        full_name = st.text_input(
            "Full name",
            value=profile.get("full_name", "") or "",
        )

        course = st.text_input(
            "Course / Degree",
            value=profile.get("course", "") or "",
        )

        graduation_year = st.number_input(
            "Graduation year",
            min_value=2020,
            max_value=2040,
            value=int(profile.get("graduation_year") or 2027),
            step=1,
        )

        skills = st.text_area(
            "Current skills (comma-separated)",
            value=profile.get("skills", "") or "",
            placeholder="Python, SQL, Data Structures, Cloud Computing",
        )

        st.divider()
        st.subheader("Work Experience")

        experience_level = st.selectbox(
            "Experience level",
            experience_levels,
            index=experience_levels.index(saved_level),
        )

        work_experience_years = st.number_input(
            "Full-time work experience (years)",
            min_value=0.0,
            max_value=50.0,
            value=float(profile.get("work_experience_years") or 0),
            step=0.5,
            help="Enter 0 if you have no full-time work experience.",
        )

        internship_experience_months = st.number_input(
            "Internship experience (total months)",
            min_value=0,
            max_value=120,
            value=int(
                profile.get("internship_experience_months") or 0
            ),
            step=1,
        )

        project_experience = st.text_area(
            "Project experience",
            value=profile.get("project_experience", "") or "",
            placeholder=(
                "Example: Built a cloud-based student placement "
                "prediction system using Python, Streamlit, "
                "Scikit-learn, and Supabase."
            ),
            help=(
                "Describe your projects, technologies used, and "
                "your contribution."
            ),
        )

        submitted = st.form_submit_button(
            "💾 Save Student Profile",
            use_container_width=True,
        )

    if submitted:

        if not full_name.strip() or not course.strip():
            st.error("Please enter your full name and course.")

        else:
            try:
                save_student_profile(
                    full_name=full_name,
                    course=course,
                    graduation_year=graduation_year,
                    skills=skills,
                    experience_level=experience_level,
                    work_experience_years=work_experience_years,
                    internship_experience_months=(
                        internship_experience_months
                    ),
                    project_experience=project_experience,
                )

                st.success("Student profile saved successfully!")
                st.rerun()

            except Exception as error:
                st.error("Could not save your student profile.")
                st.caption(str(error))



# ============================================================
# PLACEMENT PREDICTION
# ============================================================

elif page == "📊 Placement Prediction":

    st.header("📊 Placement Prediction")

    st.write(
        "Enter your academic and placement-preparation details "
        "to estimate your placement readiness."
    )

    feature_columns = list(placement_df.columns)

    target_candidates = [
        column
        for column in feature_columns
        if column.casefold() in {
            "placement",
            "placed",
            "placement_status",
            "status",
            "target",
        }
    ]

    target_column = target_candidates[-1] if target_candidates else None

    if target_column:
        feature_columns = [
            column
            for column in feature_columns
            if column != target_column
        ]

    profile = {}
    try:
        profile = get_student_profile()
    except Exception:
        pass

    # --------------------------------------------------------
    # INPUT FORM
    # --------------------------------------------------------

    with st.form("placement_prediction_form"):

        input_data = {}

        columns = st.columns(2)

        for index, column in enumerate(feature_columns):

            series = placement_df[column]

            with columns[index % 2]:

                if pd.api.types.is_numeric_dtype(series):

                    median_value = pd.to_numeric(
                        series,
                        errors="coerce",
                    ).median()

                    if pd.isna(median_value):
                        median_value = 0.0

                    # Keep CGPA's existing decimal increment
                    if "cgpa" in column.casefold():

                        input_data[column] = st.number_input(
                            column.replace("_", " ").title(),
                            value=float(median_value),
                        )

                    # Other numeric fields increase by 1
                    else:

                        input_data[column] = st.number_input(
                            column.replace("_", " ").title(),
                            value=float(median_value),
                            step=1.0,
                            format="%.0f",
                        )

                else:

                    choices = [
                        str(value)
                        for value in series.dropna().unique().tolist()
                    ]

                    if not choices:
                        choices = ["Unknown"]

                    input_data[column] = st.selectbox(
                        column.replace("_", " ").title(),
                        choices,
                    )

        predict_clicked = st.form_submit_button(
            "🔮 Predict Placement Readiness",
            use_container_width=True,
        )

    # --------------------------------------------------------
    # GENERATE PREDICTION
    # --------------------------------------------------------

    if predict_clicked:

        try:

            prediction_frame = pd.DataFrame(
                [input_data],
                columns=feature_columns,
            )

            prediction = model.predict(prediction_frame)[0]

            confidence = None

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    prediction_frame
                )[0]

                confidence = round(
                    float(max(probabilities)) * 100,
                    2,
                )

            # Store the latest prediction in session state.
            # This keeps it available when Streamlit reruns.
            st.session_state["latest_placement_prediction"] = {
                "prediction": str(prediction),
                "confidence": confidence,
                "input_data": input_data.copy(),
            }

            # Reset save status for the new prediction
            st.session_state["placement_prediction_saved"] = False

        except Exception as error:

            st.error("Could not generate a placement prediction.")
            st.caption(str(error))

            st.session_state.pop(
                "latest_placement_prediction",
                None,
            )

            st.session_state.pop(
                "placement_prediction_saved",
                None,
            )

    # --------------------------------------------------------
    # DISPLAY RESULT AND SAVE BUTTON
    # Keep this section OUTSIDE if predict_clicked
    # --------------------------------------------------------

    latest = st.session_state.get(
        "latest_placement_prediction"
    )

    if latest:

        st.markdown("### Prediction Result")

        st.success(
            f"Predicted result: **{latest['prediction']}**"
        )

        if latest["confidence"] is not None:

            st.metric(
                "Model confidence",
                f"{latest['confidence']:.1f}%",
            )

        # Save only when the user clicks the button
        if st.session_state.get("placement_prediction_saved", False):

            st.success("Prediction saved to your cloud history.")

        else:

            if st.button(
                "☁️ Save Prediction to Cloud",
                key="save_placement_prediction",
                use_container_width=True,
            ):

                try:

                    save_history(
                        "placement_prediction",
                        latest["prediction"],
                        {
                            "input_data": latest["input_data"],
                            "confidence": latest["confidence"],
                        },
                    )

                    st.session_state["placement_prediction_saved"] = True

                    st.success(
                        "Prediction saved to your cloud history!"
                    )

                except Exception as error:

                    st.error(
                        "Prediction was made, but could not be saved to cloud."
                    )

                    st.caption(str(error))


    
    # ============================================================
    # PREDICTION EXPLAINABILITY
    # ============================================================

    st.markdown("---")
    st.subheader("🔍 Understanding Placement Predictions")

    st.write(
        "Explore which academic and preparation-related factors "
        "the trained model relies on when making predictions."
    )

    # Calculate feature importance or coefficient magnitudes
    importance_df = get_grouped_feature_importance(
        model, feature_columns
    )

    if importance_df is not None and not importance_df.empty:

        explanation_type = importance_df.attrs.get(
            "explanation_type", "importance"
        )

        importance_df["Importance (%)"] = (
            importance_df["Importance"] * 100
        )

        if explanation_type == "coefficient":
            st.markdown("#### Overall Feature Influence")
            st.caption(
                "This graph shows relative Logistic Regression "
                "coefficient magnitudes grouped by input feature. "
                "It does not show whether a feature increases or "
                "decreases the placement prediction."
            )
        else:
            st.markdown("#### Overall Feature Importance")
            st.caption(
                "Higher values indicate greater relative importance "
                "in the Random Forest model. This does not mean a "
                "feature causes placement or guarantees an outcome."
            )

        chart_df = importance_df.set_index("Feature")[
            "Importance (%)"
        ]

        st.bar_chart(chart_df.head(10))

        st.markdown("#### Top Factors Used by the Model")

        for _, row in importance_df.head(5).iterrows():
            label = (
                "relative coefficient magnitude"
                if explanation_type == "coefficient"
                else "importance"
            )

            st.write(
                f"- **{row['Feature'].replace('_', ' ').title()}**: "
                f"{row['Importance (%)']:.2f}% {label}"
            )

    else:
        st.info(
            "Feature explanation is unavailable for the loaded model. "
            "The prediction feature will continue to work normally."
        )

    # ============================================================
    # EXPLANATION OF THE LATEST PREDICTION
    # ============================================================

    latest_explanation = st.session_state.get(
        "latest_placement_prediction"
    )

    if latest_explanation:
        st.markdown("#### Explanation of Your Latest Prediction")

        st.write(
            f"The model predicted "
            f"**{latest_explanation['prediction']}** "
            "using the details entered in the prediction form."
        )

        if latest_explanation.get("confidence") is not None:
            st.write(
                f"Model confidence score: "
                f"**{latest_explanation['confidence']:.2f}%**"
            )

        with st.expander("View the details used for this prediction"):
            details_df = pd.DataFrame(
                list(latest_explanation["input_data"].items()),
                columns=["Input Feature", "Entered Value"],
            )

            st.dataframe(
                details_df,
                use_container_width=True
            )

        st.caption(
            "The feature chart describes overall model behaviour; "
            "it does not calculate each feature's individual "
            "contribution to this prediction. The confidence score "
            "is not a guarantee of actual placement."
        )




# ============================================================
# JOB ROLE RECOMMENDATIONS
# ============================================================

elif page == "💼 Job Role Recommendations":

    st.header("💼 Job Role Recommendations")

    st.write(
        "Explore job roles, their descriptions, required skills, "
        "and suggested certifications."
    )

    import re

    # --------------------------------------------------------
    # SKILL NORMALIZATION
    # --------------------------------------------------------
    SKILL_ALIASES = {
        "python": [
            "python3",
            "python programming",
            "python developer",
            "python development",
        ],
        "cloud computing": [
            "cloud",
            "cloud technology",
            "cloud technologies",
            "cloud services",
            "cloud platform",
            "cloud platforms",
            "aws",
            "amazon web services",
            "azure",
            "microsoft azure",
            "gcp",
            "google cloud",
        ],
        "data analytics": [
            "data analysis",
            "data analyst",
            "analytics",
            "data visualization",
            "business analytics",
            "business intelligence",
        ],
        "data structures": [
            "data structure",
            "data structures and algorithms",
            "data structure and algorithms",
            "dsa",
            "algorithms",
        ],
        "java": [
            "java programming",
            "core java",
            "java development",
        ],
        "sql": [
            "structured query language",
            "mysql",
            "postgresql",
            "postgres",
            "sql server",
        ],
        "dbms": [
            "database management system",
            "database management systems",
            "database management",
            "relational database",
            "relational databases",
        ],
        "c programming": [
            "c language",
            "programming in c",
            "c programming language",
        ],
        "c++": [
            "cpp",
            "cplusplus",
            "c plus plus",
        ],
        "javascript": [
            "java script",
            "js",
        ],
        "react": [
            "reactjs",
            "react.js",
        ],
        "node.js": [
            "nodejs",
            "node js",
        ],
        "machine learning": [
            "ml",
            "machine-learning",
        ],
        "artificial intelligence": [
            "ai",
        ],
        "scikit-learn": [
            "scikit learn",
            "sklearn",
        ],
    }

    # Build alias-to-canonical-skill lookup.
    skill_alias_lookup = {}

    for canonical, aliases in SKILL_ALIASES.items():
        skill_alias_lookup[canonical] = canonical

        for alias in aliases:
            skill_alias_lookup[alias] = canonical

    def normalize_recommendation_skill(skill):
        """Normalize common alternative names for a skill."""

        skill = str(skill or "").strip().casefold()
        skill = re.sub(r"\s+", " ", skill)

        return skill_alias_lookup.get(skill, skill)

    # --------------------------------------------------------
    # AUTOMATIC JOB ROLE RANKING
    # --------------------------------------------------------
    try:
        student_profile = get_student_profile() or {}
    except Exception:
        student_profile = {}

    if not isinstance(student_profile, dict):
        student_profile = {}

    saved_skills_value = (
        student_profile.get("skills")
        or student_profile.get("technical_skills")
        or student_profile.get("student_skills")
        or ""
    )

    if isinstance(saved_skills_value, (list, tuple, set)):
        student_skills = [
            str(skill).strip()
            for skill in saved_skills_value
            if str(skill).strip()
        ]
    else:
        student_skills = [
            skill.strip()
            for skill in re.split(
                r"[,;\n]",
                str(saved_skills_value),
            )
            if skill.strip()
        ]

    if student_skills:

        student_skill_set = {
            normalize_recommendation_skill(skill)
            for skill in student_skills
            if normalize_recommendation_skill(skill)
        }

        ranked_roles = []

        for _, role in jobs_df.iterrows():

            title = str(role.get("Job Title", "")).strip()

            if not title or title.casefold() == "nan":
                continue

            raw_skills = role.get("Skills", "")

            if pd.isna(raw_skills):
                required = []
            else:
                required = [
                    skill.strip()
                    for skill in re.split(
                        r"[,;\n]",
                        str(raw_skills),
                    )
                    if skill.strip()
                ]

            if not required:
                continue

            # Normalize required skills.
            normalized_required = {
                normalize_recommendation_skill(skill)
                for skill in required
                if normalize_recommendation_skill(skill)
            }

            if not normalized_required:
                continue

            # Find matched and missing skills.
            matched_normalized = (
                normalized_required & student_skill_set
            )

            matched_skills = [
                skill
                for skill in required
                if normalize_recommendation_skill(skill)
                in student_skill_set
            ]

            missing_skills = [
                skill
                for skill in required
                if normalize_recommendation_skill(skill)
                not in student_skill_set
            ]

            match_percentage = (
                100 * len(matched_normalized)
                / len(normalized_required)
            )

            ranked_roles.append({
                "title": title,
                "matched": list(dict.fromkeys(matched_skills)),
                "missing": list(dict.fromkeys(missing_skills)),
                "percentage": match_percentage,
                "matched_count": len(matched_normalized),
                "skill_set": normalized_required,
            })

        # ----------------------------------------------------
        # RANK ROLES
        # ----------------------------------------------------
        ranked_roles.sort(
            key=lambda role: (
                role["percentage"],
                role["matched_count"],
                role["title"].casefold(),
            ),
            reverse=True,
        )

        # ----------------------------------------------------
        # REMOVE DUPLICATE / NEAR-DUPLICATE SKILL SETS
        # ----------------------------------------------------
        filtered_roles = []
        similarity_threshold = 0.80

        for role in ranked_roles:

            current_skills = role["skill_set"]
            is_similar = False

            for selected_role in filtered_roles:

                selected_skills = selected_role["skill_set"]
                union_skills = current_skills | selected_skills

                if not union_skills:
                    continue

                similarity = (
                    len(current_skills & selected_skills)
                    / len(union_skills)
                )

                if similarity >= similarity_threshold:
                    is_similar = True
                    break

            if not is_similar:
                filtered_roles.append(role)

        ranked_roles = filtered_roles

        # ----------------------------------------------------
        # DISPLAY TOP FIVE RECOMMENDATIONS
        # ----------------------------------------------------
        st.markdown("### Recommended roles for your skills")

        st.caption(
            "Recommendations are ranked by overlap with the skills "
            "listed in your Student Profile. Similar roles may be "
            "filtered to reduce duplication. A high match is not a "
            "guarantee of job eligibility or placement."
        )

        if ranked_roles:

            for index, role in enumerate(
                ranked_roles[:5],
                start=1,
            ):

                st.markdown(
                    f"**{index}. {role['title']}**"
                )

                st.progress(
                    min(
                        100,
                        max(0, int(round(role["percentage"]))),
                    )
                )

                st.write(
                    f"Skill overlap: {role['percentage']:.1f}%"
                )

                st.write(
                    "Matching skills: "
                    + (
                        ", ".join(role["matched"])
                        if role["matched"]
                        else "None"
                    )
                )

                st.write(
                    "Skills to learn: "
                    + (
                        ", ".join(role["missing"][:5])
                        if role["missing"]
                        else "None listed"
                    )
                )

                st.divider()

        else:
            st.info(
                "No job roles with listed skills could be ranked."
            )

    else:
        st.info(
            "Add your skills in Student Profile to receive "
            "personalized job role recommendations."
        )

    # --------------------------------------------------------
    # MANUAL ROLE SELECTION
    # --------------------------------------------------------
    if not job_titles:

        st.warning(
            "No job roles are available in job_roles.csv."
        )

    else:

        selected_job = st.selectbox(
            "Choose a job role",
            job_titles,
            key="recommendation_job",
        )

        selected_rows = jobs_df[
            jobs_df["Job Title"].astype(str) == selected_job
        ]

        if selected_rows.empty:

            st.warning(
                "The selected job role could not be found."
            )

        else:

            job = selected_rows.iloc[0]

            st.markdown(f"### {selected_job}")

            # Safely handle missing descriptions.
            description_value = job.get(
                "Job Description",
                "",
            )

            description = (
                ""
                if pd.isna(description_value)
                else str(description_value).strip()
            )

            st.write(
                description
                if description
                else "No description is available."
            )

            # Safely handle missing skills.
            skills_value = job.get("Skills", "")

            required_skills = (
                []
                if pd.isna(skills_value)
                else [
                    item.strip()
                    for item in re.split(
                        r"[,;\n]",
                        str(skills_value),
                    )
                    if item.strip()
                ]
            )

            # Safely handle missing certifications.
            certifications_value = job.get(
                "Certifications",
                "",
            )

            certifications = (
                []
                if pd.isna(certifications_value)
                else [
                    item.strip()
                    for item in re.split(
                        r"[,;\n]",
                        str(certifications_value),
                    )
                    if item.strip()
                ]
            )

            left, right = st.columns(2)

            with left:

                st.markdown("#### Required skills")

                if required_skills:
                    for skill in required_skills:
                        st.write(f"• {skill}")
                else:
                    st.info(
                        "No skills listed for this role."
                    )

            with right:

                st.markdown("#### Suggested certifications")

                if certifications:
                    for certification in certifications:
                        st.write(f"• {certification}")
                else:
                    st.info(
                        "No certifications listed."
                    )

            # ------------------------------------------------
            # SAVE JOB ROLE TO CLOUD HISTORY
            # ------------------------------------------------
            if st.button(
                "☁️ Save Job Role to Cloud History",
                key="save_job_role",
                use_container_width=True,
            ):

                try:
                    save_history(
                        "job_recommendation",
                        selected_job,
                        {
                            "job_title": selected_job,
                            "skills": required_skills,
                            "certifications": certifications,
                        },
                    )

                    st.success(
                        "Job recommendation saved."
                    )

                except Exception as error:

                    st.error(
                        "Could not save this recommendation."
                    )

                    st.caption(str(error))



# SKILL GAP ANALYSIS + GUIDED LEARNING ROADMAP
# ============================================================

elif page == "🧩 Skill Gap Analysis":

    st.header("🧩 Skill Gap Analysis & Guided Learning Roadmap")
    st.write(
        "Compare your skills with a target job role, learn missing skills "
        "through daily tasks, practise, build projects, and take a quiz."
    )

    ROADMAP_TABLE = "placementai_skill_roadmaps"

    SKILL_PLANS = {
        "python": {
            "url": "https://docs.python.org/3/tutorial/",
            "hours": 8,
            "lessons": [
                ("Day 1: Python basics", "Learn variables, data types, print(), and input().", "Write a program that asks for your name and displays a greeting.", 60),
                ("Day 2: Conditions and loops", "Practise if/else, for loops, while loops, and range().", "Print a multiplication table and classify numbers.", 60),
                ("Day 3: Lists and dictionaries", "Learn lists, tuples, sets, dictionaries, and iteration.", "Store five marks and calculate their average.", 60),
                ("Day 4: Functions", "Learn parameters, return values, and reusable functions.", "Write functions to calculate average marks and grades.", 60),
                ("Day 5: Files and errors", "Read files and handle exceptions using try/except.", "Read marks from a file and handle invalid input.", 60),
                ("Day 6: Practice", "Solve beginner programming problems.", "Solve five problems using loops, collections, and functions.", 90),
                ("Day 7: Mini-project", "Combine the concepts learned throughout the week.", "Build a Student Marks Analyser that calculates grades and identifies the topper.", 90),
            ],
            "quiz": [
                ("Which data structure stores ordered, changeable items?", ["List", "Tuple", "Set", "Integer"], 0),
                ("What does return do in a function?", ["Repeats a loop", "Returns a result to the caller", "Imports a module", "Creates a variable"], 1),
                ("Which statement handles exceptions?", ["if", "for", "try/except", "print"], 2),
            ],
            "project": [
                "Ask the user for student names and marks.",
                "Validate marks and store student records.",
                "Write functions to calculate averages and grades.",
                "Display the class average and highest-scoring student.",
                "Test invalid inputs and optionally export results to CSV.",
            ],
        },
        "sql": {
            "url": "https://sqlbolt.com/",
            "hours": 6,
            "lessons": [
                ("Day 1: SELECT and FROM", "Understand tables, rows, columns, SELECT, and FROM.", "Select specific columns from a sample student table.", 45),
                ("Day 2: Filtering", "Practise WHERE, AND, OR, LIKE, IN, and ORDER BY.", "Find students above a selected mark and sort the results.", 60),
                ("Day 3: Aggregates", "Learn COUNT, SUM, AVG, MIN, MAX, and GROUP BY.", "Calculate average marks by department.", 60),
                ("Day 4: JOIN operations", "Understand primary keys, foreign keys, and INNER/LEFT JOIN.", "Join students with their department information.", 60),
                ("Day 5: Data changes", "Practise INSERT, UPDATE, DELETE, and CREATE TABLE.", "Create a courses table and insert sample records.", 60),
                ("Day 6: Practice", "Combine filters, aggregates, and joins.", "Write five queries for a student placement report.", 60),
                ("Day 7: Mini-project", "Create a small SQL reporting project.", "Produce a placement report showing student names, scores, and department averages.", 75),
            ],
            "quiz": [
                ("Which clause filters individual rows?", ["WHERE", "ORDER BY", "SELECT", "LIMIT"], 0),
                ("Which function counts rows?", ["TOTAL()", "COUNT()", "NUMBER()", "ROWS()"], 1),
                ("Which JOIN preserves every row from the left table?", ["CROSS JOIN", "INNER JOIN", "LEFT JOIN", "SELF JOIN"], 2),
            ],
            "project": [
                "Create Students, Departments, and Scores tables.",
                "Insert at least five sample students.",
                "Write queries to filter students by score.",
                "Calculate average scores by department.",
                "Document each query and test the results.",
            ],
        },
        "html": {
            "url": "https://developer.mozilla.org/en-US/docs/Learn_web_development/Core/Structuring_content",
            "hours": 4,
            "lessons": [
                ("Day 1: HTML structure", "Learn doctype, html, head, title, and body.", "Create a valid webpage with a heading and paragraph.", 30),
                ("Day 2: Text and links", "Practise headings, lists, links, and emphasis.", "Create an About Me webpage.", 35),
                ("Day 3: Images and semantic HTML", "Learn image alt text, header, main, section, and footer.", "Organize your webpage into semantic sections.", 35),
                ("Day 4: Forms and tables", "Learn labels, inputs, buttons, rows, and table headers.", "Build a contact form and education table.", 40),
                ("Day 5: Mini-project", "Combine the HTML concepts you learned.", "Build a portfolio page with About, Skills, Projects, and Contact sections.", 60),
            ],
            "quiz": [
                ("What is the purpose of image alt text?", ["Set width", "Describe the image accessibly", "Change format", "Set page title"], 1),
                ("Which element contains the main page content?", ["main", "meta", "head", "title"], 0),
                ("How is a label associated with an input?", ["Matching for and id", "Matching page titles", "Using image alt", "Using a table caption"], 0),
            ],
            "project": [
                "Create an index.html file.",
                "Add About, Skills, Projects, and Contact sections.",
                "Add links to your projects.",
                "Use meaningful image alt text if images are included.",
                "Open the page in a browser and fix any layout or markup issues.",
            ],
        },
        "css": {
            "url": "https://developer.mozilla.org/en-US/docs/Learn_web_development/Core/Styling_basics",
            "hours": 5,
            "lessons": [
                ("Day 1: CSS basics", "Learn selectors, properties, values, and stylesheets.", "Change the colors and fonts of a webpage.", 45),
                ("Day 2: Box model", "Practise margin, padding, border, and width.", "Create three cards with consistent spacing.", 45),
                ("Day 3: Flexbox", "Learn display:flex, alignment, and gaps.", "Create a responsive navigation bar.", 45),
                ("Day 4: Responsive design", "Use media queries and flexible widths.", "Make a page work on mobile and desktop.", 60),
                ("Day 5: Mini-project", "Combine CSS layout and responsive design.", "Style your portfolio with cards, navigation, and a mobile layout.", 75),
            ],
            "quiz": [
                ("Which property changes text color?", ["font-size", "color", "padding", "display"], 1),
                ("Which CSS layout is useful for one-dimensional alignment?", ["Flexbox", "SQL", "HTML", "JSON"], 0),
                ("What does padding control?", ["Space inside an element's border", "Text content", "Database rows", "Page title"], 0),
            ],
            "project": [
                "Create a separate styles.css file.",
                "Style headings, text, buttons, and links.",
                "Use Flexbox to arrange project cards.",
                "Add a media query for small screens.",
                "Test the page at desktop and mobile widths.",
            ],
        },
        "javascript": {
            "url": "https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide",
            "hours": 8,
            "lessons": [
                ("Day 1: Variables and values", "Learn let, const, strings, numbers, and booleans.", "Create a calculator for two numbers.", 60),
                ("Day 2: Conditions and loops", "Practise if/else, for, and while.", "Print numbers and classify even and odd values.", 60),
                ("Day 3: Arrays and objects", "Store and access data in arrays and objects.", "Represent a student using a JavaScript object.", 60),
                ("Day 4: Functions", "Write reusable functions and arrow functions.", "Create functions for addition, subtraction, and multiplication.", 60),
                ("Day 5: DOM basics", "Select HTML elements and update their content.", "Make a button change a heading when clicked.", 60),
                ("Day 6: Practice", "Solve small coding exercises.", "Complete five array, string, and function exercises.", 60),
                ("Day 7: Mini-project", "Combine JavaScript with HTML and CSS.", "Build an interactive to-do list.", 90),
            ],
            "quiz": [
                ("Which keyword declares a block-scoped variable that can be reassigned?", ["let", "const", "class", "import"], 0),
                ("Which method selects an element using a CSS selector?", ["document.querySelector()", "console.log()", "JSON.parse()", "Math.round()"], 0),
                ("Which array method creates a new array by transforming items?", ["map()", "push()", "pop()", "shift()"], 0),
            ],
            "project": [
                "Create an HTML page with a text input and Add button.",
                "Use JavaScript to read the input value.",
                "Add new tasks to a list.",
                "Allow users to mark tasks complete or remove them.",
                "Test empty inputs and multiple tasks.",
            ],
        },
        "machine learning": {
            "url": "https://scikit-learn.org/stable/tutorial/index.html",
            "hours": 10,
            "lessons": [
                ("Day 1: ML concepts", "Learn features, labels, training data, and testing data.", "Identify features and labels in a sample dataset.", 60),
                ("Day 2: Data preparation", "Explore missing values, duplicates, and categorical data.", "Clean a small CSV dataset using pandas.", 75),
                ("Day 3: Train/test split", "Learn why data is separated for training and evaluation.", "Split a dataset into training and test sets.", 60),
                ("Day 4: Classification", "Train a simple classification model.", "Train a decision tree classifier.", 75),
                ("Day 5: Evaluation", "Learn accuracy, precision, recall, and confusion matrices.", "Evaluate a model and explain its errors.", 75),
                ("Day 6: Practice", "Compare models and avoid data leakage.", "Compare two classifiers using the same test set.", 90),
                ("Day 7: Mini-project", "Build an end-to-end ML workflow.", "Train and evaluate a model on a public dataset and document its limitations.", 120),
            ],
            "quiz": [
                ("Why keep a test dataset?", ["To evaluate generalization on unseen data", "To increase column names", "To remove all labels", "To replace training"], 0),
                ("Which metric is the fraction of predictions that are correct?", ["Accuracy", "Recall", "Support", "Feature count"], 0),
                ("What is data leakage?", ["Using information unavailable at prediction time", "Removing duplicates", "Saving a CSV", "Plotting a chart"], 0),
            ],
            "project": [
                "Choose a public, labelled dataset.",
                "Inspect missing values and clean the data.",
                "Split the data into training and test sets.",
                "Train a baseline classifier.",
                "Report metrics and describe possible limitations.",
            ],
        },
    }

    def make_generic_plan(skill):
        return {
            "url": "https://infyspringboard.onwingspan.com/",
            "hours": 5,
            "lessons": [
                ("Day 1: Understand the fundamentals", f"Find an introductory lesson covering the core concepts of {skill}.", f"Write down five important concepts related to {skill}.", 45),
                ("Day 2: Learn the basic tools", f"Identify the common tools and workflow used for {skill}.", f"Complete one beginner exercise involving {skill}.", 45),
                ("Day 3: Guided practice", f"Follow a beginner tutorial for {skill}.", f"Repeat the tutorial without copying every step.", 60),
                ("Day 4: Independent practice", f"Apply {skill} to a small realistic problem.", f"Solve two exercises and note any mistakes.", 60),
                ("Day 5: Mini-project", f"Build a small project demonstrating {skill}.", f"Document your work and explain what you learned.", 90),
            ],
            "quiz": [
                (f"What is a good first step when learning {skill}?", ["Understand the fundamentals", "Skip all practice", "Avoid examples", "Memorize without understanding"], 0),
                ("Why should you practise independently?", ["To check whether you can apply concepts", "To avoid learning", "To remove feedback", "To skip fundamentals"], 0),
                ("What should a project demonstrate?", ["Practical application of the skill", "Only a title", "No working output", "Copied text alone"], 0),
            ],
            "project": [
                f"Define a small problem that can be solved using {skill}.",
                "Write down the requirements and expected result.",
                "Complete a beginner tutorial related to the problem.",
                "Build your own solution and test it.",
                "Document the result and what you would improve.",
            ],
        }

    def get_plan(skill):
        return SKILL_PLANS.get(skill.casefold(), make_generic_plan(skill))

    def load_skill_roadmap(job_title):
        result = (
            supabase.table(ROADMAP_TABLE)
            .select("*")
            .eq("user_id", student_id)
            .eq("job_title", job_title)
            .execute()
        )
        return result.data or []

    def save_skill_roadmap_item(job_title, item):
        payload = {
            "user_id": student_id,
            "job_title": job_title,
            "skill": item["skill"],
            "priority": item.get("priority", "Medium"),
            "learning_stage": item.get("learning_stage", "Beginner"),
            "estimated_hours": int(item.get("estimated_hours", 5)),
            "status": item.get("status", "Not Started"),
            "resource_url": item.get("resource_url", ""),
            "project_idea": item.get("project_idea", ""),
            "lessons": item.get("lessons", []),
            "quiz": item.get("quiz", []),
            "project_steps": item.get("project_steps", []),
            "completed_lessons": item.get("completed_lessons", []),
            "quiz_score": item.get("quiz_score"),
            "quiz_passed": item.get("quiz_passed", False),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        return (
            supabase.table(ROADMAP_TABLE)
            .upsert(
                payload,
                on_conflict="user_id,job_title,skill",
            )
            .execute()
        )

    def delete_skill_roadmap(job_title):
        return (
            supabase.table(ROADMAP_TABLE)
            .delete()
            .eq("user_id", student_id)
            .eq("job_title", job_title)
            .execute()
        )

    if not job_titles:
        st.warning("No job roles were found in data/job_roles.csv.")

    else:
        selected_job = st.selectbox(
            "Choose your target job role",
            job_titles,
            key="skill_gap_job",
        )

        job_rows = jobs_df[jobs_df["Job Title"] == selected_job]

        if job_rows.empty:
            st.error("The selected job role could not be found.")
        else:
            job = job_rows.iloc[0]

            required_skills = [
                skill.strip()
                for skill in str(job["Skills"]).split(",")
                if skill.strip()
            ]

            try:
                profile = get_student_profile()
                default_skills = profile.get("skills", "")
            except Exception:
                default_skills = ""

            current_skills = st.text_area(
                "Enter your current skills, separated by commas",
                value=default_skills,
                placeholder="Python, SQL, HTML, Communication",
                key="skill_gap_current_skills",
            )

            if st.button(
                "🔍 Analyze My Skill Gap",
                type="primary",
                use_container_width=True,
            ):
                student_skills = normalize_skills(current_skills)

                matched = [
                    skill for skill in required_skills
                    if skill.casefold() in student_skills
                ]

                missing = [
                    skill for skill in required_skills
                    if skill.casefold() not in student_skills
                ]

                percentage = (
                    len(matched) / len(required_skills) * 100
                    if required_skills else 0
                )

                st.session_state["last_gap_analysis"] = {
                    "job_title": selected_job,
                    "current_skills": current_skills,
                    "required_skills": required_skills,
                    "matched": matched,
                    "missing": missing,
                    "percentage": percentage,
                }

            analysis = st.session_state.get("last_gap_analysis")

            if analysis and analysis.get("job_title") == selected_job:
                matched = analysis["matched"]
                missing = analysis["missing"]
                percentage = analysis["percentage"]

                st.subheader("Your Skill Gap Results")
                c1, c2, c3 = st.columns(3)
                c1.metric("Required skills", len(required_skills))
                c2.metric("Skills matched", len(matched))
                c3.metric("Skills to learn", len(missing))

                st.progress(int(percentage))
                st.write(f"**Skill match: {percentage:.1f}%**")

                left, right = st.columns(2)

                with left:
                    st.markdown("#### ✅ Skills you have")
                    if matched:
                        for skill in matched:
                            st.write(f"• {skill}")
                    else:
                        st.info("No exact matches found yet.")

                with right:
                    st.markdown("#### 📚 Skills to learn")
                    if missing:
                        for skill in missing:
                            st.write(f"• {skill}")
                    else:
                        st.success("You have listed all required skills.")

                if st.button(
                    "☁️ Save Skill Gap Analysis",
                    key="save_gap_analysis",
                ):
                    try:
                        save_history(
                            "skill_gap_analysis",
                            f"{percentage:.1f}% match for {selected_job}",
                            {
                                "job_title": selected_job,
                                "current_skills": current_skills,
                                "matched_skills": matched,
                                "missing_skills": missing,
                                "match_percentage": round(percentage, 1),
                            },
                        )
                        st.success("Skill-gap analysis saved.")
                    except Exception as error:
                        st.error("Could not save the analysis.")
                        st.caption(str(error))

                st.divider()
                st.subheader("🗺️ Your Guided Learning Roadmap")

                if missing:
                    st.write(
                        "Generate a guided plan for each missing skill. "
                        "Each plan includes daily topics, exercises, a project, and a quiz."
                    )

                    if st.button(
                        "✨ Generate / Update My Roadmap",
                        type="primary",
                        use_container_width=True,
                    ):
                        try:
                            old_items = load_skill_roadmap(selected_job)
                            old_by_skill = {
                                item["skill"].casefold(): item
                                for item in old_items
                            }

                            for index, skill in enumerate(missing):
                                plan = get_plan(skill)
                                old = old_by_skill.get(skill.casefold(), {})

                                
                                # Assign priority based on the selected role
                                # and the importance of each missing skill.
                                skill_lower = skill.strip().casefold()

                                high_priority_skills = {
                                    "python",
                                    "sql",
                                    "statistics",
                                    "machine learning",
                                    "data science",
                                    "data wrangling",
                                    "data structures",
                                    "system design",
                                    "ai architecture",
                                    "deep learning",
                                }

                                priority = (
                                    "High"
                                    if skill_lower in high_priority_skills
                                    else "Medium"
                                )

                                learning_stage = (
                                    "Beginner"
                                    if priority == "High"
                                    else "Intermediate"
                                )


                                # Assign priority based on the selected role
                                # and the importance of each missing skill.
                                skill_lower = skill.strip().casefold()

                                high_priority_skills = {
                                    "python",
                                    "sql",
                                    "statistics",
                                    "machine learning",
                                    "data science",
                                    "data wrangling",
                                    "data structures",
                                    "system design",
                                    "ai architecture",
                                    "deep learning",
                                }

                                priority = (
                                    "High"
                                    if skill_lower in high_priority_skills
                                    else "Medium"
                                )

                                learning_stage = (
                                    "Beginner"
                                    if priority == "High"
                                    else "Intermediate"
                                )

                                item = {
                                    "skill": skill,
                                    "priority": priority,
                                    "learning_stage": learning_stage,
                                    "estimated_hours": plan["hours"],
                                    "status": old.get("status", "Not Started"),
                                    "resource_url": plan["url"],
                                    "project_idea": (
                                        plan["project"][-1]
                                        if plan.get("project")
                                        else f"Build a small project using {skill}."
                                    ),
                                    "lessons": plan["lessons"],
                                    "quiz": plan["quiz"],
                                    "project_steps": plan["project"],
                                    "completed_lessons": old.get(
                                        "completed_lessons", []
                                    ),
                                    "quiz_score": old.get("quiz_score"),
                                    "quiz_passed": old.get("quiz_passed", False),
                                }

                                save_skill_roadmap_item(selected_job, item)

                            st.success("Your guided roadmap has been saved.")
                            st.rerun()

                        except Exception as error:
                            st.error(
                                "Could not generate the roadmap. Check the "
                                "Supabase table schema and permissions."
                            )
                            st.caption(str(error))

                try:
                    roadmap_items = load_skill_roadmap(selected_job)

                    if not roadmap_items:
                        st.info(
                            "Click Generate / Update My Roadmap to create "
                            "your daily learning plans."
                        )
                    else:
                        total = len(roadmap_items)
                        completed = sum(
                            item.get("status") == "Completed"
                            for item in roadmap_items
                        )
                        total_hours = sum(
                            int(item.get("estimated_hours") or 0)
                            for item in roadmap_items
                        )

                        m1, m2, m3 = st.columns(3)
                        m1.metric("Roadmap skills", total)
                        m2.metric("Completed skills", f"{completed}/{total}")
                        m3.metric("Study hours", total_hours)

                        completion = completed / total * 100 if total else 0
                        st.progress(int(completion))
                        st.write(f"**Roadmap completion: {completion:.1f}%**")

                        for item_index, item in enumerate(roadmap_items):
                            skill = item.get("skill", "Skill")
                            plan = get_plan(skill)

                            with st.expander(
                                f"📘 {skill} — {item.get('priority', 'Medium')} priority",
                                expanded=False,
                            ):
                                st.write(
                                    f"**Estimated time:** "
                                    f"{item.get('estimated_hours', plan['hours'])} hours"
                                )
                                st.write(
                                    f"**Learning stage:** "
                                    f"{item.get('learning_stage', 'Beginner')}"
                                )

                                resource_url = "https://infyspringboard.onwingspan.com/"
                                st.link_button(
                                    "Open Infosys Springboard",
                                     resource_url,
                                )

                                st.markdown("### Daily learning schedule")

                                lessons = item.get("lessons") or plan["lessons"]
                                if isinstance(lessons, str):
                                    try:
                                        lessons = json.loads(lessons)
                                    except json.JSONDecodeError:
                                        lessons = plan["lessons"]

                                completed_lessons = item.get("completed_lessons") or []
                                if isinstance(completed_lessons, str):
                                    try:
                                        completed_lessons = json.loads(completed_lessons)
                                    except json.JSONDecodeError:
                                        completed_lessons = []

                                updated_completed = []

                                for lesson_index, lesson in enumerate(lessons):
                                    title, topic, exercise, minutes = lesson

                                    is_done = st.checkbox(
                                        f"{title} ({minutes} minutes)",
                                        value=lesson_index in completed_lessons,
                                        key=f"lesson_{selected_job}_{item_index}_{lesson_index}",
                                    )

                                    st.write(f"**Study:** {topic}")
                                    st.write(f"**Practice:** {exercise}")

                                    if is_done:
                                        updated_completed.append(lesson_index)

                                st.markdown("### Mini-project instructions")
                                project_steps = item.get("project_steps") or plan["project"]

                                if isinstance(project_steps, str):
                                    try:
                                        project_steps = json.loads(project_steps)
                                    except json.JSONDecodeError:
                                        project_steps = plan["project"]

                                for step_index, step in enumerate(project_steps, 1):
                                    st.write(f"{step_index}. {step}")


                                st.markdown("### Save lesson progress")

                                status_options = [
                                    "Not Started",
                                    "In Progress",
                                    "Completed",
                                ]

                                current_status = item.get("status", "Not Started")
                                status = st.selectbox(
                                    "Overall skill status",
                                    status_options,
                                    index=(
                                        status_options.index(current_status)
                                        if current_status in status_options else 0
                                    ),
                                    key=f"status_{selected_job}_{item_index}",
                                )

                                if st.button(
                                    "💾 Save lesson checkboxes and status",
                                    key=f"save_lessons_{selected_job}_{item_index}",
                                    use_container_width=True,
                                ):
                                    try:
                                        updated = {
                                            **item,
                                            "completed_lessons": updated_completed,
                                            "status": status,
                                        }
                                        save_skill_roadmap_item(selected_job, updated)
                                        st.success("Your progress has been saved.")
                                        st.rerun()
                                    except Exception as error:
                                        st.error("Could not save your progress.")
                                        st.caption(str(error))

                        if st.button(
                            "🗑️ Reset roadmap for this job role",
                            key="reset_skill_roadmap",
                        ):
                            try:
                                delete_skill_roadmap(selected_job)
                                st.success("Roadmap reset.")
                                st.rerun()
                            except Exception as error:
                                st.error("Could not reset the roadmap.")
                                st.caption(str(error))

                except Exception as error:
                    st.error(
                        "Could not load the roadmap from Supabase. "
                        "Check the table columns, permissions, and RLS policies."
                    )
                    st.caption(str(error))

# ============================================================
# LIVE JOB VACANCIES
# Adzuna + Jooble
# ============================================================

elif page == "🌐 Live Job Vacancies":

    import re
    import requests
    import streamlit as st

    from datetime import datetime, timezone, timedelta
    from urllib.parse import urlparse
    from jooble_api import search_jooble

    st.header("🌐 Live Job Vacancies")
    st.write(
        "Search job listings from Adzuna and Jooble, compare them with "
        "your saved skills, and review experience requirements."
    )
    st.caption(
        "Skill matching and experience classifications are estimates. "
        "Always verify the requirements on the original vacancy page."
    )

    # ------------------------------------------------------------
    # 1. GENERAL HELPERS
    # ------------------------------------------------------------

    def clean_text(value):
        """Convert text or nested API fields into readable text."""

        if value is None:
            return ""

        if isinstance(value, dict):
            for key in (
                "display_name", "name", "label",
                "value", "description", "title",
            ):
                if value.get(key):
                    return clean_text(value[key])
            return ""

        if isinstance(value, list):
            return ", ".join(
                clean_text(item)
                for item in value
                if item is not None
            )

        return re.sub(r"\s+", " ", str(value)).strip()

    def normalized_text(value):
        value = clean_text(value).lower()
        value = value.replace("node.js", "nodejs")
        value = value.replace("c++", "cplusplus")
        value = value.replace("c#", "csharp")
        value = value.replace("&", " and ")
        return re.sub(r"\s+", " ", value).strip()

    def get_first(data, keys, default=""):
        if not isinstance(data, dict):
            return default

        for key in keys:
            value = data.get(key)
            if value is not None and value != "":
                return value

        return default

    def flatten_job_text(value):
        """Extract readable text from nested API fields."""

        parts = []

        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).lower() in {
                    "url", "redirect_url", "link",
                    "job_url", "id", "created", "updated",
                }:
                    continue

                parts.append(flatten_job_text(item))

        elif isinstance(value, list):
            for item in value:
                parts.append(flatten_job_text(item))

        elif value is not None:
            text_value = clean_text(value)
            if text_value and not text_value.isdigit():
                parts.append(text_value)

        return " ".join(part for part in parts if part)

    def normalize_url(url):
        url = clean_text(url)

        if not url:
            return ""

        if url.startswith("//"):
            url = "https:" + url
        elif url.startswith("www."):
            url = "https://" + url
        elif not url.startswith(("http://", "https://")):
            return ""

        try:
            parsed = urlparse(url)

            if (
                parsed.scheme not in ("http", "https")
                or not parsed.netloc
            ):
                return ""

            return (
                parsed.scheme.lower()
                + "://"
                + parsed.netloc.lower()
                + parsed.path.rstrip("/")
            )

        except Exception:
            return ""

    def parse_posted_date(value):
        """Return a timezone-aware datetime or None."""

        if value is None or value == "":
            return None

        if isinstance(value, (int, float)):
            try:
                if value > 10_000_000_000:
                    value = value / 1000

                return datetime.fromtimestamp(
                    value,
                    tz=timezone.utc,
                )
            except (ValueError, OverflowError, OSError):
                return None

        text_value = clean_text(value)

        if not text_value:
            return None

        try:
            parsed = datetime.fromisoformat(
                text_value.replace("Z", "+00:00")
            )

            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)

            return parsed

        except (ValueError, TypeError):
            pass

        formats = [
            "%d %b %Y",
            "%d %B %Y",
            "%Y-%m-%d",
            "%Y/%m/%d",
            "%d-%m-%Y",
            "%m/%d/%Y",
        ]

        for date_format in formats:
            try:
                return datetime.strptime(
                    text_value,
                    date_format,
                ).replace(tzinfo=timezone.utc)
            except ValueError:
                continue

        match = re.search(
            r"(\d+)\s+(minute|hour|day|week|month|year)s?\s+ago",
            text_value.lower(),
        )

        if match:
            amount = int(match.group(1))
            unit = match.group(2)
            now = datetime.now(timezone.utc)

            if unit == "minute":
                return now - timedelta(minutes=amount)
            if unit == "hour":
                return now - timedelta(hours=amount)
            if unit == "day":
                return now - timedelta(days=amount)
            if unit == "week":
                return now - timedelta(weeks=amount)
            if unit == "month":
                return now - timedelta(days=30 * amount)
            if unit == "year":
                return now - timedelta(days=365 * amount)

        if text_value.lower() in ("today", "just now"):
            return datetime.now(timezone.utc)

        if text_value.lower() == "yesterday":
            return datetime.now(timezone.utc) - timedelta(days=1)

        return None

   
    def normalize_adzuna_job(job):
        title = clean_text(job.get("title")) or "Untitled vacancy"
        company = clean_text(job.get("company")) or "Company not provided"
        location = clean_text(job.get("location")) or "Location not provided"

        description = clean_text(
            get_first(
                job,
                [
                    "description",
                    "full_description",
                    "summary",
                    "snippet",
                    "content",
                ],
            )
        )

        searchable_text = " ".join(
            part
            for part in [
                title,
                company,
                description,
                flatten_job_text(job),
            ]
            if part
        )

        return {
            "title": title,
            "company": company,
            "location": location,
            "description": description,
            "full_description": description,
            "summary": description,
            "skills": clean_text(job.get("skills")),
            "searchable_text": searchable_text,
            "url": clean_text(
                get_first(job, ["redirect_url", "url", "link"])
            ),
            "posted": get_first(
                job, ["created", "posted", "posted_at", "date"]
            ),
            "source": "Adzuna",
            "job_type": clean_text(job.get("contract_type")),
            "salary_min": job.get("salary_min"),
            "salary_max": job.get("salary_max"),
        }


    def normalize_jooble_job(job):
        title = clean_text(
            get_first(job, ["title", "position"])
        ) or "Untitled vacancy"

        company = clean_text(
            get_first(job, ["company", "company_name"])
        ) or "Company not provided"

        location = clean_text(
            get_first(job, ["location", "city"])
        ) or "Location not provided"

        description = clean_text(
            get_first(
                job,
                [
                    "description",
                    "snippet",
                    "full_description",
                    "summary",
                    "content",
                ],
            )
        )

        searchable_text = " ".join(
            part
            for part in [
                title,
                company,
                description,
                flatten_job_text(job),
            ]
            if part
        )

        return {
            "title": title,
            "company": company,
            "location": location,
            "description": description,
            "full_description": description,
            "summary": description,
            "skills": clean_text(job.get("skills")),
            "searchable_text": searchable_text,
            "url": clean_text(
                get_first(job, ["url", "link", "job_url"])
            ),
            "posted": get_first(
                job, ["updated", "updated_at", "date", "posted"]
            ),
            "source": "Jooble",
            "job_type": clean_text(
                get_first(job, ["type", "job_type"])
            ),
            "salary_min": None,
            "salary_max": None,
        }

   

    # ------------------------------------------------------------
    # 2.SKILL MATCHING — IMPROVED
    # Handles case differences, aliases, punctuation and variants.
    # ------------------------------------------------------------

    SKILL_ALIASES = {
        "python": [
            "python",
            "python programming",
            "python developer",
            "python development",
        ],
        "java": [
            "java",
            "java programming",
            "java developer",
            "java development",
            "core java",
            "spring boot",
        ],
        "sql": [
            "sql",
            "mysql",
            "postgresql",
            "postgres",
            "sql server",
            "database queries",
        ],
        "data structures": [
            "data structures",
            "data structure",
            "data structures and algorithms",
            "data structure and algorithms",
            "dsa",
            "algorithms",
        ],
        "cloud computing": [
            "cloud computing",
            "cloud technology",
            "cloud technologies",
            "cloud services",
            "cloud platform",
            "cloud platforms",
            "aws",
            "amazon web services",
            "microsoft azure",
            "azure",
            "google cloud",
            "gcp",
        ],
        "data analytics": [
            "data analytics",
            "data analysis",
            "data analyst",
            "data analytics tools",
            "data visualization",
            "business analytics",
            "business intelligence",
            "power bi",
            "tableau",
        ],
        "dbms": [
            "dbms",
            "database management system",
            "database management systems",
            "database management",
            "relational database",
            "relational databases",
        ],
        "c programming": [
            "c programming",
            "programming in c",
            "c language",
            "c programming language",
        ],
        "c++": [
            "c++",
            "cpp",
            "cplusplus",
        ],
        "machine learning": [
            "machine learning",
            "machine-learning",
            "ml algorithms",
            "predictive modeling",
            "predictive modelling",
        ],
        "artificial intelligence": [
            "artificial intelligence",
            "ai",
            "generative ai",
        ],
        "deep learning": [
            "deep learning",
            "neural networks",
            "deep neural networks",
        ],
        "html": [
            "html",
            "html5",
        ],
        "css": [
            "css",
            "css3",
        ],
        "javascript": [
            "javascript",
            "java script",
            "js",
        ],
        "react": [
            "react",
            "react.js",
            "reactjs",
        ],
        "node.js": [
            "node.js",
            "nodejs",
            "node js",
        ],
        "django": [
            "django",
        ],
        "flask": [
            "flask",
        ],
        "fastapi": [
            "fastapi",
            "fast api",
        ],
        "streamlit": [
            "streamlit",
        ],
        "pandas": [
            "pandas",
        ],
        "numpy": [
            "numpy",
        ],
        "scikit-learn": [
            "scikit-learn",
            "scikit learn",
            "sklearn",
        ],
        "tensorflow": [
            "tensorflow",
        ],
        "pytorch": [
            "pytorch",
            "torch",
        ],
        "git": [
            "git",
            "github",
            "gitlab",
            "version control",
        ],
        "docker": [
            "docker",
            "containerization",
            "containers",
        ],
        "kubernetes": [
            "kubernetes",
            "k8s",
        ],
        "rest api": [
            "rest api",
            "rest apis",
            "restful api",
            "restful apis",
            "api development",
        ],
        "software testing": [
            "software testing",
            "test automation",
            "automated testing",
            "unit testing",
            "integration testing",
            "quality assurance",
        ],
        "communication": [
            "communication skills",
            "verbal communication",
            "written communication",
            "interpersonal skills",
        ],
        "agile scrum": [
            "agile",
            "scrum",
            "agile scrum",
        ],
    }


    def normalize_skill_text(value):
        """Normalize text without losing important programming symbols."""
        import re
        import html

        text = html.unescape(str(value or "")).lower()

        replacements = {
            "node.js": "nodejs",
            "node js": "nodejs",
            "react.js": "react",
            "c++": "cplusplus",
            "c#": "csharp",
            "scikit-learn": "scikitlearn",
            "scikit learn": "scikitlearn",
            "restful api": "rest api",
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        # Convert punctuation into spaces, retaining word boundaries.
        text = re.sub(r"[^a-z0-9+#.]+" , " ", text)
        return re.sub(r"\s+", " ", text).strip()


    def skill_mentioned(text, variant):
        """Check for a whole skill phrase, avoiding partial-word matches."""
        import re

        normalized_text = normalize_skill_text(text)
        normalized_variant = normalize_skill_text(variant)

        if not normalized_text or not normalized_variant:
            return False

        # Special handling for symbols that normalization may alter.
        if normalized_variant == "c":
            return bool(
                re.search(
                    r"(?<![a-z0-9])c(?![a-z0-9+#])",
                    normalized_text,
                )
            )

        if normalized_variant == "cplusplus":
            return bool(
                re.search(r"(?<![a-z0-9])cplusplus(?![a-z0-9])", normalized_text)
                or re.search(r"(?<![a-z0-9])cpp(?![a-z0-9])", normalized_text)
            )

        pattern = r"(?<![a-z0-9])" + re.escape(normalized_variant) + r"(?![a-z0-9])"
        return bool(re.search(pattern, normalized_text))


    def get_skill_variants(skill):
        """Return the saved skill and its recognized aliases."""
        normalized_skill = normalize_skill_text(skill)

        # Match aliases by their canonical skill name.
        for canonical, aliases in SKILL_ALIASES.items():
            if normalized_skill == normalize_skill_text(canonical):
                return list(dict.fromkeys([canonical] + aliases))

            if any(
                normalized_skill == normalize_skill_text(alias)
                for alias in aliases
            ):
                return list(dict.fromkeys([canonical] + aliases))

        # Unknown skills still receive exact phrase matching.
        return [str(skill).strip()]


    def find_skill_matches(text, skills):
        """Return saved profile skills actually found in job text."""
        matches = []

        if not text or not skills:
            return matches

        for skill in skills:
            skill = str(skill).strip()

            if not skill:
                continue

            variants = get_skill_variants(skill)

            if any(skill_mentioned(text, variant) for variant in variants):
                matches.append(skill)

        # Preserve order while removing duplicate skill names.
        return list(dict.fromkeys(matches))


    def detected_technologies(text):
        """Detect recognized technical skills mentioned in a listing."""
        detected = []

        if not text:
            return detected

        for canonical, aliases in SKILL_ALIASES.items():
            variants = [canonical] + aliases

            if any(skill_mentioned(text, variant) for variant in variants):
                detected.append(canonical)

        return list(dict.fromkeys(detected))


    # ------------------------------------------------------------
    # 3. EXPERIENCE CLASSIFICATION
    # IMPORTANT: This function is inside the page branch.
    # ------------------------------------------------------------

    def classify_experience(text):
        text = str(text or "").lower()
        text = text.replace("–", "-").replace("—", "-")

        result = {
            "experience_category": "Unknown",
            "minimum_experience": None,
            "experience_display": "Not specified",
            "experience_note": "No clear experience requirement found.",
        }

        # Explicit experience ranges, such as 1-3 years.
        range_patterns = [
            r"\b(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*\+?\s*years?\b",
            r"\b(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*\+?\s*yrs?\b",
        ]

        for pattern in range_patterns:
            match = re.search(pattern, text)

            if match:
                minimum = float(match.group(1))
                maximum = float(match.group(2))

                if maximum >= minimum:
                    result["experience_category"] = "Specified"
                    result["minimum_experience"] = minimum
                    result["experience_display"] = (
                        f"{minimum:g}-{maximum:g} years"
                    )
                    result["experience_note"] = (
                        "Experience range detected in the listing."
                    )
                    return result

        # Explicit minimum experience, such as minimum 2 years.
        minimum_patterns = [
            r"\bminimum\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*\+?\s*years?\b",
            r"\bat\s+least\s+(\d+(?:\.\d+)?)\s*\+?\s*years?\b",
            r"\b(\d+(?:\.\d+)?)\s*\+?\s*years?\s+(?:of\s+)?(?:relevant\s+)?experience\b",
            r"\bexperience\s+(?:of\s+)?(\d+(?:\.\d+)?)\s*\+?\s*years?\b",
            r"\b(\d+(?:\.\d+)?)\s*\+?\s*yrs?\s+(?:of\s+)?experience\b",
        ]

        for pattern in minimum_patterns:
            match = re.search(pattern, text)

            if match:
                years = float(match.group(1))
                result["experience_category"] = "Specified"
                result["minimum_experience"] = years

                if "+" in match.group(0):
                    result["experience_display"] = f"{years:g}+ years"
                else:
                    result["experience_display"] = (
                        f"Minimum {years:g} years"
                    )

                result["experience_note"] = (
                    "Experience requirement detected in the listing."
                )
                return result

        # Fresher and entry-level wording.
        fresher_patterns = [
            r"\bfreshers?\b",
            r"\bno experience required\b",
            r"\bentry[- ]level\b",
            r"\bzero years? of experience\b",
        ]

        if any(re.search(pattern, text) for pattern in fresher_patterns):
            result["experience_category"] = "Fresher"
            result["minimum_experience"] = 0
            result["experience_display"] = "Fresher / Entry-level"
            result["experience_note"] = (
                "Fresher or entry-level wording detected."
            )
            return result

        # Seniority wording does not establish an exact number of years.
        seniority_patterns = [
            r"\bsenior\b",
            r"\blead\b",
            r"\bmanager\b",
            r"\bprincipal\b",
            r"\barchitect\b",
            r"\bdirector\b",
            r"\bstaff engineer\b",
        ]

        if any(re.search(pattern, text) for pattern in seniority_patterns):
            result["experience_category"] = "Review"
            result["experience_display"] = (
                "Years not stated; seniority wording detected"
            )
            result["experience_note"] = (
                "Check the original listing for required experience."
            )

        return result

    # ------------------------------------------------------------
    # 4. LOAD PROFILE SKILLS
    # ------------------------------------------------------------

    try:
        profile = get_student_profile() or {}
    except Exception:
        profile = {}

    if not isinstance(profile, dict):
        profile = {}

    saved_skills = get_first(
        profile,
        ["skills", "technical_skills", "student_skills"],
        [],
    )

    if isinstance(saved_skills, str):
        saved_skills = [
            item.strip()
            for item in re.split(r"[,;\n]", saved_skills)
            if item.strip()
        ]
    elif not isinstance(saved_skills, list):
        saved_skills = []

    saved_skills = list(
        dict.fromkeys(
            clean_text(skill)
            for skill in saved_skills
            if clean_text(skill)
        )
    )

    experience_value = get_first(
        profile,
        [
            "work_experience_years",
            "experience_years",
            "work_experience",
            "experience",
        ],
        0,
    )

    try:
        experience_match = re.search(
            r"\d+(?:\.\d+)?",
            clean_text(experience_value),
        )
        saved_experience = (
            float(experience_match.group())
            if experience_match
            else 0.0
        )
    except (AttributeError, ValueError, TypeError):
        saved_experience = 0.0

    st.write(
        "**Your saved skills:**",
        ", ".join(saved_skills) or "No skills saved",
    )
    st.write(
        "**Full-time work experience saved in your profile:**",
        f"{saved_experience:g} years",
    )

    # ------------------------------------------------------------
    # 5. SEARCH FORM
    # ------------------------------------------------------------

    with st.form("live_job_search_form"):
        query = st.text_input(
            "Job title or keywords",
            value="software developer",
        )
        location = st.text_input(
            "Location",
            value="Bengaluru",
        )
        max_results = st.selectbox(
            "Maximum listings to retrieve per provider",
            options=[5, 10, 20],
            index=0,
        )
        fresher_priority = st.checkbox(
            "Prioritize fresher and entry-level jobs",
            value=True,
        )
        include_old = st.checkbox(
            "Show listings older than 90 days in a separate section",
            value=False,
        )
        search_clicked = st.form_submit_button(
            "Search Jobs",
            type="primary",
        )

    # ------------------------------------------------------------
    # 6. FETCH AND NORMALIZE PROVIDER RESULTS
    # ------------------------------------------------------------

    if search_clicked:
        if not query.strip() or not location.strip():
            st.warning("Enter both a job title and location.")
        else:
            all_jobs = []
            adzuna_total = 0
            jooble_total = 0
            errors = []

            # ADZUNA
            app_id = st.secrets.get("ADZUNA_APP_ID", "")
            app_key = st.secrets.get("ADZUNA_APP_KEY", "")

            if app_id and app_key:
                try:
                    response = requests.get(
                        "https://api.adzuna.com/v1/api/jobs/in/search/1",
                        params={
                            "app_id": app_id,
                            "app_key": app_key,
                            "what": query.strip(),
                            "where": location.strip(),
                            "results_per_page": max_results,
                            "content-type": "application/json",
                        },
                        timeout=20,
                    )
                    response.raise_for_status()
                    data = response.json()
                    adzuna_total = data.get("count", 0)

                    for job in data.get("results", []):
                        all_jobs.append(normalize_adzuna_job(job))

                except Exception as exc:
                    errors.append(f"Adzuna: {exc}")
            else:
                errors.append(
                    "Adzuna credentials are missing from Streamlit Secrets."
                )

            # JOOBLE
            try:
                jooble_response = search_jooble(
                    query.strip(),
                    location.strip(),
                    max_results,
                )

                if isinstance(jooble_response, dict):
                    jooble_total = jooble_response.get(
                        "totalCount",
                        jooble_response.get(
                            "total",
                            jooble_response.get("count", 0),
                        ),
                    )

                    jooble_jobs = jooble_response.get(
                        "jobs",
                        jooble_response.get(
                            "data",
                            jooble_response.get("results", []),
                        ),
                    )

                    if not isinstance(jooble_jobs, list):
                        jooble_jobs = []

                    for job in jooble_jobs:
                        if isinstance(job, dict):
                            all_jobs.append(normalize_jooble_job(job))

                elif isinstance(jooble_response, list):
                    for job in jooble_response:
                        if isinstance(job, dict):
                            all_jobs.append(normalize_jooble_job(job))

            except Exception as exc:
                errors.append(f"Jooble: {exc}")

            # DEDUPLICATE ACROSS PROVIDERS
            unique_jobs = []
            seen_urls = set()
            seen_fingerprints = set()

            for job in all_jobs:
                job["url"] = normalize_url(job.get("url", ""))

                fingerprint = (
                    normalized_text(job.get("title", "")),
                    normalized_text(job.get("company", "")),
                    normalized_text(job.get("location", "")),
                )

                if job["url"] and job["url"] in seen_urls:
                    continue

                if fingerprint in seen_fingerprints:
                    continue

                if job["url"]:
                    seen_urls.add(job["url"])

                seen_fingerprints.add(fingerprint)
                unique_jobs.append(job)

            st.session_state["live_job_results"] = unique_jobs
            st.session_state["live_job_search_info"] = {
                "query": query.strip(),
                "location": location.strip(),
                "adzuna_total": adzuna_total,
                "jooble_total": jooble_total,
                "errors": errors,
                "fresher_priority": fresher_priority,
                "include_old": include_old,
                "max_results": max_results,
            }

    # ------------------------------------------------------------
    # 7. DISPLAY RESULTS AND CONSISTENT COUNTS
    # ------------------------------------------------------------

    if "live_job_results" in st.session_state:
        jobs = st.session_state["live_job_results"]
        info = st.session_state.get("live_job_search_info", {})

        fresher_priority = info.get("fresher_priority", True)
        include_old = info.get("include_old", False)

        st.subheader("Search Results")
        st.write(
            f"Search: **{info.get('query', '')}** in "
            f"**{info.get('location', '')}**"
        )

        for error in info.get("errors", []):
            st.warning(error)

        st.write("### Provider totals")
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Adzuna reported total",
            f"{info.get('adzuna_total', 0):,}",
        )
        col2.metric(
            "Jooble reported total",
            f"{info.get('jooble_total', 0):,}",
        )
        col3.metric("Unique listings retrieved", len(jobs))

        now = datetime.now(timezone.utc)
        recent_jobs = []
        undated_jobs = []
        old_jobs = []
        experience_filtered = []

        # CLASSIFY DATE, SKILLS AND EXPERIENCE
        for job in jobs:
            posted = parse_posted_date(job.get("posted"))
            job["parsed_posted"] = posted

            if posted is None:
                job["date_group"] = "undated"
                job["date_label"] = "Date not verified"
                undated_jobs.append(job)
            else:
                age_days = (now - posted).total_seconds() / 86400

                if age_days < 0:
                    job["date_group"] = "undated"
                    job["date_label"] = "Posting date needs verification"
                    undated_jobs.append(job)
                elif age_days > 90:
                    job["date_group"] = "old"
                    job["date_label"] = posted.strftime("%d %b %Y")
                    old_jobs.append(job)
                else:
                    job["date_group"] = "recent"
                    job["date_label"] = posted.strftime("%d %b %Y")
                    recent_jobs.append(job)

            text_for_analysis = " ".join(
                [
                    clean_text(job.get("title", "")),
                    clean_text(job.get("description", "")),
                    clean_text(job.get("searchable_text", "")),
                    clean_text(job.get("job_type", "")),
                    clean_text(job.get("company", "")),
                ]
            )
            text_for_analysis = re.sub(
                r"\s+", " ", text_for_analysis
            ).strip()

            exp = classify_experience(text_for_analysis)

            job["experience_category"] = exp["experience_category"]
            job["experience_requirement"] = exp["experience_display"]
            job["minimum_experience"] = exp["minimum_experience"]
            job["experience_note"] = exp["experience_note"]

            
            
            # Match saved profile skills against all available job text.
            text_for_analysis = " ".join(
                str(part)
                for part in [
                    job.get("title", ""),
                    job.get("description", ""),
                    job.get("full_description", ""),
                    job.get("summary", ""),
                    job.get("skills", ""),
                    job.get("category", ""),
                    job.get("company", ""),
                    job.get("searchable_text", ""),
                ]
                if part
            )

            job["matching_skills"] = find_skill_matches(
                text_for_analysis,
                saved_skills,
            )

            matched_skills_normalized = {
                normalize_skill_text(skill)
                for skill in job["matching_skills"]
            }

            job["missing_skills"] = [
                skill
                for skill in saved_skills
                if normalize_skill_text(skill)
                not in matched_skills_normalized
            ]

            job["technologies"] = detected_technologies(
                text_for_analysis
            )

            job["skill_overlap"] = (
                round(
                    100 * len(job["matching_skills"]) / len(saved_skills)
                )
                if saved_skills
                else 0
            )


            # Exclude only explicitly stated requirements exceeding one year.
            is_excluded = False
            minimum_experience = job.get("minimum_experience")

            if (
                fresher_priority
                and minimum_experience is not None
                and minimum_experience > 1
            ):
                is_excluded = True

            job["experience_excluded"] = is_excluded

            if is_excluded:
                experience_filtered.append(job)

        def eligible(items):
            return [
                job for job in items
                if not job.get("experience_excluded", False)
            ]

        eligible_recent = eligible(recent_jobs)
        eligible_undated = eligible(undated_jobs)
        eligible_old = eligible(old_jobs)
        visible_old = eligible_old if include_old else []

        displayed_jobs = (
            eligible_recent + eligible_undated + visible_old
        )

        # RESULT SUMMARY
        st.subheader("Result Summary")
        m1, m2, m3 = st.columns(3)

        m1.metric("Recent listings", len(recent_jobs))
        m2.metric("Undated listings", len(undated_jobs))
        m3.metric("Displayed listings", len(displayed_jobs))

        m4, m5, m6 = st.columns(3)

        m4.metric("Old listings found", len(old_jobs))
        m5.metric(
            "Experience-filtered listings",
            len(experience_filtered),
        )
        m6.metric(
            "Old listings hidden",
            len(eligible_old) if not include_old else 0,
        )

        st.caption(
            "Date counts classify every unique listing independently "
            "of experience filtering. Experience-filtered listings may "
            "overlap with recent, undated, or old date groups."
        )

        if fresher_priority:
            st.info(
                "Fresher prioritization is ON. "
                f"{len(experience_filtered)} job(s) with an explicitly "
                "detected minimum experience exceeding one year were "
                "excluded. Unknown requirements remain visible."
            )

        # JOB CARD DISPLAY
        st.subheader("Available Job Listings")

        if not displayed_jobs:
            st.info(
                "No job listings are available with the current filters. "
                "Try disabling fresher prioritization, including older "
                "listings, or searching for another job title or location."
            )
        else:
            st.write(
                f"Displaying **{len(displayed_jobs)}** "
                "eligible job listing(s)."
            )

            for index, job in enumerate(displayed_jobs, start=1):
                title = clean_text(job.get("title", "")) or "Job title not provided"
                company_value = job.get("company", "")
                if isinstance(company_value, dict):
                    company_value = (
                        company_value.get("display_name")
                        or company_value.get("name")
                        or ""
                    )
                company = clean_text(company_value) or "Company not specified"

                location_value = job.get("location", "")
                if isinstance(location_value, dict):
                    location_value = (
                        location_value.get("display_name")
                        or location_value.get("name")
                        or ""
                    )
                location_text = (
                    clean_text(location_value) or "Location not specified"
                )

                description = clean_text(job.get("description", ""))
                job_url = (
                    job.get("url")
                    or job.get("redirect_url")
                    or job.get("link")
                    or job.get("job_url")
                    or ""
                )
                source = (
                    clean_text(job.get("source", ""))
                    or "Job provider not specified"
                )
                date_label = job.get("date_label", "Date not verified")
                experience_category = job.get(
                    "experience_category", "Not classified"
                )
                experience_requirement = job.get(
                    "experience_requirement", "Not specified"
                )

                matching_skills = job.get("matching_skills", [])
                missing_skills = job.get("missing_skills", [])
                technologies = job.get("technologies", [])
                skill_overlap = job.get("skill_overlap", 0)

                with st.container(border=True):
                    st.markdown(f"### {index}. {title}")
                    st.write(f"**Company:** {company}")
                    st.write(f"**Location:** {location_text}")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Skill overlap", f"{skill_overlap}%")
                    col2.metric("Experience category", experience_category)
                    col3.metric("Posting date", date_label)

                    st.write(
                        "**Experience requirement:** "
                        f"{experience_requirement}"
                    )

                    experience_note = job.get("experience_note", "")
                    if experience_note:
                        st.caption(experience_note)

                    st.write(
                        "**Matching skills:** "
                        + (", ".join(map(str, matching_skills))
                           if matching_skills else "No matches identified")
                    )

                    if missing_skills:
                        st.write(
                            "**Skills to strengthen:** "
                            + ", ".join(map(str, missing_skills))
                        )

                    if technologies:
                        st.write(
                            "**Technologies mentioned:** "
                            + ", ".join(map(str, technologies))
                        )

                    if description:
                        with st.expander("View job description"):
                            st.write(description)

                    st.caption(
                        f"Source: {source} | Listing date: {date_label}"
                    )

                    if job_url:
                        st.link_button(
                            "View Original Job / Apply",
                            str(job_url),
                            use_container_width=True,
                        )
                    else:
                        st.caption(
                            "An application link was not provided "
                            "by the job provider."
                        )



# ============================================================
# CLOUD STORAGE
# ============================================================

elif page == "☁️ Cloud Storage":

    import json
    from datetime import datetime

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">YOUR PERSONAL WORKSPACE</div>
            <h1>☁️ Cloud Storage</h1>
            <p>
                Access your saved profile, placement predictions,
                and career analysis history in one place.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")

    tab_profile, tab_history = st.tabs(
        [
            "👤 Saved Profile",
            "📊 Prediction & Analysis History",
        ]
    )

    # ========================================================
    # SAVED PROFILE
    # ========================================================

    with tab_profile:

        st.subheader("👤 Your Saved Profile")
        st.caption(
            "Review the student information saved to your cloud account."
        )

        try:
            profile = get_student_profile()

            if profile:

                # Profile overview card.
                st.markdown(
                    """
                    <div class="feature-card">
                        <div class="feature-icon">🎓</div>
                        <div class="feature-title">
                            Student Information
                        </div>
                        <div class="feature-description">
                            Your saved academic and career details.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("")

                col1, col2 = st.columns(2)

                with col1:
                    with st.container(border=True):
                        st.markdown("#### 👤 Personal Details")

                        st.markdown("**Full name**")
                        st.write(
                            profile.get("full_name") or "Not specified"
                        )

                        st.markdown("**Course**")
                        st.write(
                            profile.get("course") or "Not specified"
                        )

                        st.markdown("**Graduation year**")
                        st.write(
                            profile.get("graduation_year")
                            or "Not specified"
                        )

                with col2:
                    with st.container(border=True):
                        st.markdown("#### 💼 Experience")

                        st.markdown("**Experience level**")
                        st.write(
                            profile.get("experience_level")
                            or "Not specified"
                        )

                        st.markdown("**Work experience**")
                        st.write(
                            f"{profile.get('work_experience_years') or 0} years"
                        )

                        st.markdown("**Internship experience**")
                        st.write(
                            f"{profile.get('internship_experience_months') or 0} months"
                        )

                with st.container(border=True):
                    st.markdown("#### 🧠 Skills & Projects")

                    st.markdown("**Skills**")
                    skills = profile.get("skills")

                    if skills:
                        if isinstance(skills, (list, tuple, set)):
                            st.write(
                                " · ".join(str(skill) for skill in skills)
                            )
                        else:
                            st.write(str(skills))
                    else:
                        st.write("No skills added yet.")

                    st.markdown("**Project experience**")
                    st.write(
                        profile.get("project_experience")
                        or "Not specified"
                    )

            else:
                st.info(
                    "No saved profile was found. "
                    "Complete your Student Profile to get started."
                )

        except Exception as error:
            st.error("Could not load your saved profile.")
            st.caption(str(error))

    # ========================================================
    # PREDICTION AND ANALYSIS HISTORY
    # ========================================================

    with tab_history:

        st.subheader("📊 Your Activity History")
        st.caption(
            "Review previous predictions and analyses saved to the cloud."
        )

        refresh_col, _ = st.columns([1, 3])

        with refresh_col:
            if st.button(
                "🔄 Refresh History",
                key="refresh_cloud_history",
                use_container_width=True,
            ):
                st.rerun()

        try:
            response = cloud_select(
                "placementai_prediction_history"
            )

            history = response.data or []

            # ------------------------------------------------
            # HISTORY SUMMARY
            # ------------------------------------------------

            total_records = len(history)
            placed_count = 0
            not_placed_count = 0

            for record in history:
                result_text = str(
                    record.get("prediction", "")
                ).strip().casefold()

                if result_text == "placed":
                    placed_count += 1
                elif result_text in (
                    "notplaced",
                    "not placed",
                    "not_placed",
                ):
                    not_placed_count += 1

            metric1, metric2, metric3 = st.columns(3)

            with metric1:
                st.metric(
                    "Total Records",
                    total_records,
                    help="Total saved prediction and analysis records.",
                )

            with metric2:
                st.metric(
                    "Predicted Placed",
                    placed_count,
                    help="Records whose saved result is Placed.",
                )

            with metric3:
                st.metric(
                    "Predicted Not Placed",
                    not_placed_count,
                    help="Records whose saved result is NotPlaced.",
                )

            st.markdown("---")

            if not history:

                st.info(
                    "Your cloud history is empty. "
                    "Your saved predictions and analyses will appear here."
                )

            else:

                # Most recent records first, when timestamps are available.
                history = sorted(
                    history,
                    key=lambda item: str(
                        item.get("created_at", "")
                    ),
                    reverse=True,
                )

                for index, record in enumerate(history):

                    action = str(
                        record.get("action", "Saved record")
                    )

                    result = str(
                        record.get("prediction") or "Result unavailable"
                    )

                    created_at = record.get("created_at", "")

                    # Format the activity name.
                    action_label = action.replace(
                        "_", " "
                    ).replace("-", " ").title()

                    # Format the saved date.
                    formatted_date = str(
                        created_at or "Date unavailable"
                    )

                    if created_at:
                        try:
                            parsed_date = datetime.fromisoformat(
                                str(created_at).replace(
                                    "Z", "+00:00"
                                )
                            )

                            formatted_date = parsed_date.strftime(
                                "%d %b %Y, %I:%M %p"
                            )
                        except (ValueError, TypeError):
                            pass

                    result_normalized = result.strip().casefold()

                    if result_normalized == "placed":
                        status_icon = "✅"
                        status_label = "Placed"
                    elif result_normalized in (
                        "notplaced",
                        "not placed",
                        "not_placed",
                    ):
                        status_icon = "📘"
                        status_label = "Not Placed"
                    else:
                        status_icon = "📋"
                        status_label = result

                    # Read saved inputs without displaying raw JSON.
                    input_data = record.get("input_data", {})

                    if isinstance(input_data, str):
                        try:
                            input_data = json.loads(input_data)
                        except (json.JSONDecodeError, TypeError):
                            input_data = {}

                    if not isinstance(input_data, dict):
                        input_data = {}

                    # Confidence can be stored separately or inside
                    # the saved input data, depending on the record.
                    confidence = None

                    for confidence_key in (
                        "confidence",
                        "confidence_score",
                        "probability",
                    ):
                        confidence_value = record.get(
                            confidence_key
                        )

                        if confidence_value is None:
                            confidence_value = input_data.get(
                                confidence_key
                            )

                        if confidence_value is not None:
                            try:
                                confidence = float(confidence_value)
                                break
                            except (ValueError, TypeError):
                                pass

                    with st.container(border=True):

                        # Record heading.
                        heading_col, date_col = st.columns(
                            [2, 1]
                        )

                        with heading_col:
                            st.markdown(
                                f"#### {status_icon} {action_label}"
                            )

                            st.caption(
                                f"Result: {status_label}"
                            )

                        with date_col:
                            st.caption("SAVED ON")
                            st.write(formatted_date)

                        # Confidence display.
                        if confidence is not None:
                            # Convert a probability fraction to percent.
                            if 0 <= confidence <= 1:
                                confidence_percent = confidence * 100
                            else:
                                confidence_percent = confidence

                            if 0 <= confidence_percent <= 100:
                                st.markdown(
                                    "**Prediction confidence**"
                                )

                                st.progress(
                                    int(round(confidence_percent)),
                                    text=(
                                        f"{confidence_percent:.1f}%"
                                    ),
                                )
                            else:
                                st.caption(
                                    f"Saved confidence: {confidence:g}"
                                )

                        # Expandable, readable saved inputs.
                        with st.expander(
                            "🔎 View Saved Details",
                            expanded=False,
                        ):

                            if input_data:

                                st.markdown(
                                    "##### 📋 Input Details"
                                )

                                # Show known student inputs as
                                # readable metric cards.
                                input_columns = st.columns(3)

                                for field_index, (
                                    field_name,
                                    field_value,
                                ) in enumerate(input_data.items()):

                                    if str(field_name).casefold() in (
                                        "confidence",
                                        "confidence_score",
                                        "probability",
                                    ):
                                        continue

                                    column = input_columns[
                                        field_index % 3
                                    ]

                                    readable_name = str(
                                        field_name
                                    ).replace("_", " ").replace(
                                        "/", " / "
                                    )

                                    if isinstance(
                                        field_value,
                                        (dict, list, tuple),
                                    ):
                                        display_value = json.dumps(
                                            field_value,
                                            ensure_ascii=False,
                                        )
                                    elif field_value is None:
                                        display_value = "Not specified"
                                    else:
                                        display_value = str(
                                            field_value
                                        )

                                    with column:
                                        st.markdown(
                                            f"**{readable_name}**"
                                        )
                                        st.write(display_value)

                            else:
                                st.info(
                                    "No input details were saved "
                                    "for this record."
                                )

                            # Show any additional saved metadata
                            # without rendering raw JSON code.
                            extra_fields = {
                                key: value
                                for key, value in record.items()
                                if key not in (
                                    "action",
                                    "prediction",
                                    "created_at",
                                    "input_data",
                                    "confidence",
                                    "confidence_score",
                                    "probability",
                                )
                                and value is not None
                            }

                            if extra_fields:
                                st.markdown("---")
                                st.markdown("##### Additional Details")

                                for key, value in extra_fields.items():
                                    readable_key = str(
                                        key
                                    ).replace("_", " ").title()

                                    if isinstance(
                                        value,
                                        (dict, list, tuple),
                                    ):
                                        display_value = json.dumps(
                                            value,
                                            ensure_ascii=False,
                                        )
                                    else:
                                        display_value = str(value)

                                    st.markdown(
                                        f"**{readable_key}:** "
                                        f"{display_value}"
                                    )


        except Exception as error:
            st.error("Could not load cloud history.")
            st.caption(str(error))


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        PlacementAI · Student Placement & Career Support Platform<br>
        Machine learning · Career exploration · Guided learning roadmap
    </div>
    """,
    unsafe_allow_html=True,
)
