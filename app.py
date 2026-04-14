import streamlit as st
import pandas as pd
from utils import *
import json, os

USER_FILE = "users.json"

# ---------------- USER SYSTEM ----------------
def load_users():
    if not os.path.exists(USER_FILE):
        return {}
    with open(USER_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    with open(USER_FILE, "w") as f:
        json.dump(users, f)

def register():
    st.sidebar.subheader("📝 Register")
    u = st.sidebar.text_input("New Username", key="reg_user")
    p = st.sidebar.text_input("New Password", type="password", key="reg_pass")
    if st.sidebar.button("Register"):
        users = load_users()
        if u in users:
            st.sidebar.error("User exists")
        else:
            users[u] = p
            save_users(users)
            st.sidebar.success("Registered ✅")

def login():
    st.sidebar.subheader("🔐 Login")
    u = st.sidebar.text_input("Username", key="log_user")
    p = st.sidebar.text_input("Password", type="password", key="log_pass")
    if st.sidebar.button("Login"):
        users = load_users()
        if u in users and users[u] == p:
            st.session_state.logged_in = True
        else:
            st.sidebar.error("Invalid login")

# ---------------- AUTH ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

choice = st.sidebar.radio("Select", ["Login","Register"])

if choice == "Register":
    register()
else:
    login()

if not st.session_state.logged_in:
    st.stop()

# ---------------- MENU ----------------
menu = st.sidebar.selectbox("Menu", ["🏠 Home","📊 Dashboard","ℹ️ About"])

# ---------------- PREMIUM UI ----------------
st.markdown("""
<style>
.title {
    text-align:center;
    font-size:45px;
    font-weight:bold;
    background: linear-gradient(90deg,#4CAF50,#00FFAA,#00CFFF,#FF00FF);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}
.card {
    background:#262730;
    padding:15px;
    border-radius:10px;
    margin:10px;
}
.score {
    color:#00FFAA;
    font-size:18px;
    font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🤖 AI Resume Screening System</div>', unsafe_allow_html=True)

# ---------------- PROCESS FUNCTION ----------------
def process(files, job):
    results = []
    job_clean = preprocess(job)
    job_skills = extract_skills(job_clean)

    for file in files:
        text = extract_resume_text(file)
        clean = preprocess(text)

        sim = get_similarity(clean, job_clean)
        skills = extract_skills(clean)
        skill_score = skill_match_score(skills, job_skills)

        final = (0.7 * sim) + (0.3 * skill_score)

        results.append({
            "Resume": file.name,
            "Score": round(final,2)
        })

    return pd.DataFrame(results).sort_values(by="Score", ascending=False)

# ---------------- HOME ----------------
if menu == "🏠 Home":

    files = st.file_uploader("Upload Resumes", type=["pdf"], accept_multiple_files=True)
    job = st.text_area("Paste Job Description")

    if files:
        st.session_state.files = files
    if job:
        st.session_state.job = job

    if files and job:
        st.success("Processing...")

        df = process(files, job)

        st.subheader("🏆 Results")
        st.dataframe(df)
        st.bar_chart(df.set_index("Resume"))

# ---------------- DASHBOARD ----------------
elif menu == "📊 Dashboard":

    files = st.session_state.get("files")
    job = st.session_state.get("job")

    if not files or not job:
        st.warning("Upload data in Home")
    else:
        df = process(files, job)

        st.subheader("📊 Dashboard")
        st.dataframe(df)
        st.bar_chart(df.set_index("Resume"))

# ---------------- ABOUT ----------------
elif menu == "ℹ️ About":
    st.write("AI Resume Screening System using NLP")