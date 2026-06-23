
import re
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor

RANDOM_STATE = 42

SKILLS_VOCAB = sorted(set([
    'python', 'sql', 'pandas', 'numpy', 'scikit-learn', 'tensorflow', 'pytorch', 'machine learning', 'nlp',
    'estatística', 'power bi', 'tableau', 'excel', 'data visualization', 'data storytelling', 'docker',
    'kubernetes', 'fastapi', 'aws', 'spark', 'airflow', 'etl', 'git', 'java', 'api', 'rest', 'scrum',
    'product management', 'ux', 'jira', 'comunicação', 'liderança', 'marketing digital', 'seo', 'sem',
    'ads', 'google analytics', 'customer success', 'crm', 'salesforce', 'negociação', 'problem solving'
]))


def normalize_text(text):
    if pd.isna(text):
        return ''
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'[^a-zA-ZÀ-ÿ0-9+#\.\s-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def extract_skills(text):
    clean = normalize_text(text)
    found = []
    for skill in SKILLS_VOCAB:
        pattern = r'(?<![a-zA-Z0-9+#])' + re.escape(skill.lower()) + r'(?![a-zA-Z0-9+#])'
        if re.search(pattern, clean):
            found.append(skill)
    return sorted(set(found))


def make_demo_jobs():
    data = [
        [1, 'Cientista de Dados Júnior', 'DataHealth', 'Remoto - Brasil', 'Python SQL pandas scikit-learn estatística machine learning comunicação data visualization', 4500, 7000],
        [2, 'Analista de Dados Pleno', 'Retail Insights', 'São Paulo - Híbrido', 'SQL Power BI Excel pensamento analítico data storytelling Python comunicação', 6000, 9500],
        [3, 'Engenheiro de Machine Learning', 'FinAI', 'Remoto - LATAM', 'Python Docker Kubernetes FastAPI MLOps AWS feature engineering model deployment', 12000, 20000],
        [4, 'Desenvolvedor Backend Java', 'BankCore', 'Curitiba - Híbrido', 'Java SQL API REST Git Docker Scrum comunicação', 8000, 13000],
        [5, 'Especialista em Marketing Digital', 'GrowthLab', 'Rio de Janeiro - Remoto', 'marketing digital SEO SEM Google Analytics Ads copywriting growth data analysis', 5000, 9000],
        [6, 'Data Engineer', 'CloudData', 'Belo Horizonte - Remoto', 'Python SQL Spark Airflow ETL AWS Redshift Docker Git data engineering', 10000, 17000],
        [7, 'Product Manager', 'AppWay', 'São Paulo - Presencial', 'product management Scrum Kanban Jira UX comunicação liderança data analysis', 11000, 18000],
        [8, 'Analista de Business Intelligence', 'MarketBI', 'Porto Alegre - Híbrido', 'SQL Tableau Power BI Excel data visualization data storytelling comunicação', 6500, 10500],
        [9, 'NLP Engineer', 'TextAI', 'Remoto', 'Python NLP deep learning PyTorch TensorFlow scikit-learn API FastAPI model deployment', 13000, 22000],
        [10, 'Customer Success Analyst', 'SaaSPro', 'Florianópolis - Remoto', 'customer success CRM Salesforce comunicação negociação problem solving data analysis', 4000, 7500],
    ]
    df = pd.DataFrame(data, columns=['job_id', 'title', 'company', 'location', 'job_text', 'min_salary', 'max_salary'])
    df['job_text'] = (df['title'] + ' ' + df['job_text']).map(normalize_text)
    return df


def make_demo_pairs():
    rows = [
        ('Python SQL pandas scikit-learn estatística dashboards Power BI', 'Python SQL pandas scikit-learn machine learning comunicação', 1),
        ('Marketing SEO Google Analytics Ads copywriting growth', 'marketing digital SEO SEM Ads Google Analytics', 1),
        ('Backend Java API REST SQL Git Docker Scrum', 'Java SQL API REST Docker Git backend', 1),
        ('Spark Airflow ETL AWS SQL Python Docker', 'data engineering Spark Airflow ETL AWS Python SQL', 1),
        ('Designer gráfico Photoshop ilustração', 'Python SQL machine learning scikit-learn estatística', 0),
        ('Vendas presenciais atendimento sem Java', 'backend Java API REST SQL Docker Git', 0),
        ('Professor história pesquisa acadêmica', 'Spark Airflow ETL AWS Python SQL engenharia de dados', 0),
        ('Excel básico sem SEO campanhas pagas', 'marketing digital SEO SEM Ads Google Analytics', 0),
    ]
    return pd.DataFrame(rows, columns=['resume_text', 'job_text', 'target'])


@st.cache_resource
def train_demo():
    jobs = make_demo_jobs()
    pairs = make_demo_pairs()
    pairs['combined'] = ('CANDIDATO ' + pairs['resume_text'] + ' VAGA ' + pairs['job_text']).map(normalize_text)
    clf = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2), strip_accents='unicode')),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE))
    ])
    clf.fit(pairs['combined'], pairs['target'])

    job_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), strip_accents='unicode')
    job_matrix = job_vectorizer.fit_transform(jobs['job_text'])

    salary_y = jobs[['min_salary', 'max_salary']].mean(axis=1)
    salary_model = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2), strip_accents='unicode')),
        ('reg', RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE))
    ])
    salary_model.fit(jobs['job_text'], salary_y)
    return jobs, clf, job_vectorizer, job_matrix, salary_model


def recommend(profile, top_k=5):
    jobs, clf, job_vectorizer, job_matrix, salary_model = train_demo()
    profile_clean = normalize_text(profile)
    similarities = cosine_similarity(job_vectorizer.transform([profile_clean]), job_matrix).ravel()
    pair_texts = ['CANDIDATO ' + profile_clean + ' VAGA ' + jt for jt in jobs['job_text']]
    probs = clf.predict_proba(pair_texts)[:, 1]
    scores = 0.60 * similarities + 0.40 * probs

    candidate_skills = set(extract_skills(profile))
    rows = []
    for idx, job in jobs.iterrows():
        job_skills = set(extract_skills(job['job_text']))
        compatible = sorted(candidate_skills & job_skills)
        missing = sorted(job_skills - candidate_skills)
        salary = float(salary_model.predict([job['job_text']])[0])
        rows.append({
            'Vaga': job['title'],
            'Empresa': job['company'],
            'Local': job['location'],
            'Score': round(scores[idx] * 100, 2),
            'Classificação': 'Fit' if probs[idx] >= 0.5 else 'No Fit',
            'Skills compatíveis': ', '.join(compatible) if compatible else 'Não identificadas',
            'Skills faltantes': ', '.join(missing[:6]) if missing else 'Nenhuma skill crítica identificada',
            'Faixa salarial': f'R$ {salary*0.85:,.0f} a R$ {salary*1.15:,.0f}'.replace(',', '.')
        })
    return pd.DataFrame(rows).sort_values('Score', ascending=False).head(top_k)


st.set_page_config(page_title='JobMatch AI', layout='wide')
st.title('JobMatch AI')
st.write('Recomendação inteligente de vagas com score de aderência, Fit/No Fit, skills faltantes e faixa salarial estimada.')

profile = st.text_area(
    'Descreva seu perfil ou cole seu currículo:',
    height=180,
    value='Sou analista de dados com Python, SQL, pandas, Power BI, Excel, comunicação e machine learning com scikit-learn.'
)

top_k = st.slider('Quantidade de vagas recomendadas', min_value=1, max_value=10, value=5)

if st.button('Gerar recomendações'):
    result = recommend(profile, top_k=top_k)
    st.subheader('Top vagas recomendadas')
    st.dataframe(result, use_container_width=True)
    st.info('Use as skills faltantes como plano de desenvolvimento para melhorar sua aderência às vagas desejadas.')
