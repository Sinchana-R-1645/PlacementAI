# 🎓 PlacementAI — Intelligent Student Placement Prediction and Recommendation System

PlacementAI is a cloud-based application designed to help students assess their placement readiness, explore suitable career opportunities, identify skill gaps, and follow personalized learning roadmaps.

The system combines machine learning, student profile analysis, job-role recommendations, and live job vacancy search in one application.

## ✨ Features

### 📊 Placement Prediction
- Predicts placement status using a trained Logistic Regression model.
- Uses academic performance, internships, projects, certifications, aptitude scores, soft skills, and other student attributes.
- Presents prediction results through an interactive interface.

### 👤 Student Profile
- Manage academic details, graduation year, skills, and experience.
- Use saved profile information across relevant application features.

### 💼 Job Role Recommendations
- Explore job roles based on required skills.
- Compare student skills with job-role requirements.
- View job descriptions and relevant certifications.

### 🧩 Skill Gap Analysis
- Compare existing skills with the requirements of a target job role.
- Identify missing skills.
- Follow a guided learning roadmap to improve career readiness.

### 🌐 Live Job Vacancies
- Search job listings using supported job-search providers, including Adzuna and Jooble.
- Filter opportunities by job title and location.
- Review estimated skill matches and experience requirements.
- Visit original vacancy listings to verify application details.

### ☁️ Cloud Storage
- Store and retrieve supported student profile information and application history through Supabase integration.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Web Framework:** Streamlit
- **Machine Learning:** scikit-learn
- **Data Processing:** Pandas, NumPy
- **Model Storage:** Joblib
- **Database and Authentication:** Supabase
- **Job Search APIs:** Adzuna and Jooble
- **Version Control:** Git and GitHub
- **Deployment:** Streamlit Community Cloud

## 🏗️ Project Structure

```text
PlacementAI/
├── app.py
├── auth.py
├── requirements.txt
├── models/
│   ├── placement_model.pkl
│   └── placement_model_logistic.pkl
├── data/
│   ├── placement_dataset.csv
│   └── job_roles.csv
└── README.md
```

*The structure above describes the main project files. Additional configuration and supporting files may also exist in the repository.*

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.11 recommended
- Git
- A Supabase project with the required database tables and authentication configured
- API credentials for any external job-search services you enable

### 1. Clone the repository

```bash
git clone https://github.com/Sinchana-R-1645/PlacementAI.git
cd PlacementAI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Configure your Supabase URL, Supabase key, and any required job-search API credentials using the configuration method expected by the application.

**Security:** Do not commit API keys, passwords, access tokens, or `.env` files containing secrets to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

The terminal will display the local URL for opening PlacementAI in your browser.

## ☁️ Deployment

PlacementAI can be deployed using Streamlit Community Cloud.

1. Push the project to GitHub.
2. Open Streamlit Community Cloud.
3. Connect your GitHub account and select the PlacementAI repository.
4. Set `app.py` as the application entry point.
5. Configure the required secrets in the deployment settings.
6. Deploy the application.

Ensure that the required data files, trained model files, dependencies, and external service configurations are available to the deployed app.

## 🔐 Security and Privacy

- Keep API credentials and database secrets out of source control.
- Configure database access policies and authentication appropriately.
- Use secure access controls for student information.
- Verify external job listings on their original websites.

## ⚠️ Disclaimer

PlacementAI provides estimated placement predictions and career recommendations for guidance. Predictions are not guarantees of employment, and job listings or skill matches may not always be complete or current. Students should verify opportunities and requirements independently.

## 👩‍💻 Repository

**GitHub:** https://github.com/Sinchana-R-1645/PlacementAI

---

Developed as an academic project to support student placement preparation through machine learning, career recommendations, skill-gap identification, and job discovery.