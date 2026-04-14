import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader

nltk.download('stopwords')
from nltk.corpus import stopwords

def extract_resume_text(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def preprocess(text):
    if not text:
        return ""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)

def get_similarity(resume, job_desc):
    if not resume or not job_desc:
        return 0
    tfidf = TfidfVectorizer()
    vectors = tfidf.fit_transform([resume, job_desc])
    score = cosine_similarity(vectors[0:1], vectors[1:2])
    return score[0][0] * 100

skills_list = [
    "python","machine learning","data science","sql",
    "aws","deep learning","nlp","pandas","numpy",
    "react","node","docker","kubernetes"
]

def extract_skills(text):
    return [skill for skill in skills_list if skill in text]

def skill_match_score(resume_skills, job_skills):
    if not job_skills:
        return 0
    match = set(resume_skills) & set(job_skills)
    return (len(match) / len(job_skills)) * 100