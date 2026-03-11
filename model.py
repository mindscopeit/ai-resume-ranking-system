# model.py

import numpy as np
import pickle
import os
import hashlib
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer
import cohere

from config import (
    MODEL_PATH, SKILLS_LIST, CERTIFICATIONS_LIST,
    TRANSFORMER_MODEL, COHERE_MODEL, EMBEDDING_CACHE_SIZE
)
from utils import (
    extract_years_experience,
    extract_education_level,
    extract_certifications,
    extract_skills_from_text,
    extract_required_experience,
    extract_required_education
)

class ResumeRanker:
    def __init__(self, cohere_api_key: str = None):
        self.transformer = SentenceTransformer(TRANSFORMER_MODEL)
        self.use_cohere = cohere_api_key is not None
        if self.use_cohere:
            self.co = cohere.Client(cohere_api_key)
        else:
            self.co = None
        
        self.model = None
        self.scaler = StandardScaler()
        self.tfidf_vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
        self.svd = TruncatedSVD(n_components=50, random_state=42)
        self.transformer_pca = PCA(n_components=20)
        self.cohere_pca = PCA(n_components=20)
        
        self.is_trained = False
        self.jd_text = None
        self.skill_list = SKILLS_LIST
        self.cert_list = CERTIFICATIONS_LIST
        self.jd_transformer_emb = None
        self.jd_cohere_emb = None
        self.embedding_cache = {}

    def _get_transformer_embedding(self, text: str) -> np.ndarray:
        text_hash = hashlib.md5(text.encode()).hexdigest()
        if text_hash in self.embedding_cache:
            return self.embedding_cache[text_hash]
        emb = self.transformer.encode(text, convert_to_numpy=True)
        if len(self.embedding_cache) > EMBEDDING_CACHE_SIZE:
            self.embedding_cache.pop(next(iter(self.embedding_cache)))
        self.embedding_cache[text_hash] = emb
        return emb

    def _get_cohere_embedding(self, text: str) -> np.ndarray:
        if not self.use_cohere:
            return np.zeros(1024)
        try:
            response = self.co.embed(
                texts=[text],
                model=COHERE_MODEL,
                input_type="search_document"
            )
            return np.array(response.embeddings[0])
        except Exception as e:
            print(f"Cohere embedding error: {e}")
            return np.zeros(1024)

    def _jd_similarity_transformer(self, resume_text: str, jd_text: str) -> float:
        if self.jd_transformer_emb is None:
            self.jd_transformer_emb = self._get_transformer_embedding(jd_text)
        resume_emb = self._get_transformer_embedding(resume_text)
        norm_product = np.linalg.norm(resume_emb) * np.linalg.norm(self.jd_transformer_emb)
        if norm_product == 0:
            return 0.0
        return float(np.dot(resume_emb, self.jd_transformer_emb) / norm_product)

    def _jd_similarity_cohere(self, resume_text: str, jd_text: str) -> float:
        if not self.use_cohere:
            return 0.0
        if self.jd_cohere_emb is None:
            self.jd_cohere_emb = self._get_cohere_embedding(jd_text)
        resume_emb = self._get_cohere_embedding(resume_text)
        norm_product = np.linalg.norm(resume_emb) * np.linalg.norm(self.jd_cohere_emb)
        if norm_product == 0:
            return 0.0
        return float(np.dot(resume_emb, self.jd_cohere_emb) / norm_product)

    def compute_similarity_only(self, resume_text, jd_text):
        return self._jd_similarity_transformer(resume_text, jd_text)

    def extract_features(self, resume_text: str, jd_text: str, jd_skills: list = None, include_embeddings=False):
        base_features = []
        sim_trans = self._jd_similarity_transformer(resume_text, jd_text)
        base_features.append(sim_trans)
        if self.use_cohere:
            sim_cohere = self._jd_similarity_cohere(resume_text, jd_text)
            base_features.append(sim_cohere)
        else:
            base_features.append(0.0)
        words = resume_text.split()
        base_features.append(len(words))
        base_features.append(len(resume_text))
        import re
        email_present = 1 if re.search(r'[\w\.-]+@[\w\.-]+', resume_text) else 0
        phone_present = 1 if re.search(r'\d{10}|\(\d{3}\)\s*\d{3}-\d{4}', resume_text) else 0
        base_features.append(email_present)
        base_features.append(phone_present)
        edu_level = extract_education_level(resume_text)
        base_features.append(edu_level)
        exp_years = extract_years_experience(resume_text)
        base_features.append(exp_years)
        if jd_skills is None:
            jd_skills = extract_skills_from_text(jd_text, self.skill_list)
        resume_lower = resume_text.lower()
        matched_skills = sum(1 for skill in jd_skills if skill.lower() in resume_lower)
        skill_match_ratio = matched_skills / max(len(jd_skills), 1)
        base_features.append(skill_match_ratio)
        cert_count = extract_certifications(resume_text, self.cert_list)
        base_features.append(cert_count)
        base_features.append(exp_years * skill_match_ratio)
        resume_skills = extract_skills_from_text(resume_text, self.skill_list)
        base_features.append(len(resume_skills))
        base_array = np.array(base_features)
        if include_embeddings:
            trans_emb = self._get_transformer_embedding(resume_text)
            cohere_emb = self._get_cohere_embedding(resume_text) if self.use_cohere else np.zeros(1024)
            return base_array, trans_emb, cohere_emb
        else:
            return base_array

    def prepare_training_data(self, labeled_data, jd_text):
        base_features = []
        transformer_embeddings = []
        cohere_embeddings = []
        resumes = []
        y = []
        jd_skills = extract_skills_from_text(jd_text, self.skill_list)
        self.jd_transformer_emb = self._get_transformer_embedding(jd_text)
        if self.use_cohere:
            self.jd_cohere_emb = self._get_cohere_embedding(jd_text)
        for text, label in labeled_data:
            resumes.append(text)
            base, trans_emb, cohere_emb = self.extract_features(text, jd_text, jd_skills, include_embeddings=True)
            base_features.append(base)
            transformer_embeddings.append(trans_emb)
            cohere_embeddings.append(cohere_emb)
            y.append(label)
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(resumes)
        tfidf_dense = self.svd.fit_transform(tfidf_matrix)
        trans_matrix = np.array(transformer_embeddings)
        trans_reduced = self.transformer_pca.fit_transform(trans_matrix)
        if self.use_cohere:
            cohere_matrix = np.array(cohere_embeddings)
            cohere_reduced = self.cohere_pca.fit_transform(cohere_matrix)
        else:
            cohere_reduced = np.zeros((len(labeled_data), 20))
        X = np.hstack([base_features, trans_reduced, cohere_reduced, tfidf_dense])
        return X, np.array(y)

    def train(self, labeled_data, jd_text):
        if len(labeled_data) < 10:
            raise ValueError("Not enough training data (need at least 10).")
        X, y = self.prepare_training_data(labeled_data, jd_text)
        X_scaled = self.scaler.fit_transform(X)
        self.model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        self.model.fit(X_scaled, y)
        self.is_trained = True
        self.jd_text = jd_text

    def predict_proba(self, resume_text, jd_text):
        if not self.is_trained:
            return None
        jd_skills = extract_skills_from_text(jd_text, self.skill_list)
        if self.jd_transformer_emb is None or jd_text != self.jd_text:
            self.jd_transformer_emb = self._get_transformer_embedding(jd_text)
            if self.use_cohere:
                self.jd_cohere_emb = self._get_cohere_embedding(jd_text)
        base, trans_emb, cohere_emb = self.extract_features(resume_text, jd_text, jd_skills, include_embeddings=True)
        trans_reduced = self.transformer_pca.transform(trans_emb.reshape(1, -1))
        cohere_reduced = self.cohere_pca.transform(cohere_emb.reshape(1, -1)) if self.use_cohere else np.zeros((1,20))
        tfidf_vec = self.tfidf_vectorizer.transform([resume_text])
        tfidf_reduced = self.svd.transform(tfidf_vec)
        X = np.hstack([base.reshape(1, -1), trans_reduced, cohere_reduced, tfidf_reduced])
        X_scaled = self.scaler.transform(X)
        proba = self.model.predict_proba(X_scaled)[0][1]
        return proba

    def predict(self, resume_text, jd_text):
        proba = self.predict_proba(resume_text, jd_text)
        if proba is None:
            return None
        return 1 if proba >= 0.5 else 0

    def analyze_gaps(self, resume_text: str, jd_text: str) -> dict:
        jd_skills = extract_skills_from_text(jd_text, self.skill_list)
        resume_skills = extract_skills_from_text(resume_text, self.skill_list)
        missing_skills = list(set(jd_skills) - set(resume_skills))
        candidate_exp = extract_years_experience(resume_text)
        required_exp = extract_required_experience(jd_text)
        experience_gap = required_exp - candidate_exp
        candidate_edu = extract_education_level(resume_text)
        required_edu = extract_required_education(jd_text)
        education_gap = required_edu - candidate_edu
        jd_certs = extract_skills_from_text(jd_text, self.cert_list)
        candidate_certs = extract_skills_from_text(resume_text, self.cert_list)
        missing_certs = list(set(jd_certs) - set(candidate_certs))
        return {
            'missing_skills': missing_skills,
            'experience_gap': round(experience_gap, 1),
            'education_gap': education_gap,
            'missing_certifications': missing_certs
        }

    def save(self, path=MODEL_PATH):
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'tfidf_vectorizer': self.tfidf_vectorizer,
                'svd': self.svd,
                'transformer_pca': self.transformer_pca,
                'cohere_pca': self.cohere_pca,
                'is_trained': self.is_trained,
                'jd_text': self.jd_text,
                'use_cohere': self.use_cohere
            }, f)

    def load(self, path=MODEL_PATH):
        if os.path.exists(path):
            with open(path, 'rb') as f:
                data = pickle.load(f)
            self.model = data['model']
            self.scaler = data['scaler']
            self.tfidf_vectorizer = data['tfidf_vectorizer']
            self.svd = data['svd']
            self.transformer_pca = data.get('transformer_pca', None)
            self.cohere_pca = data.get('cohere_pca', None)
            self.is_trained = data['is_trained']
            self.jd_text = data.get('jd_text', None)
            self.use_cohere = data.get('use_cohere', False)
            return True
        return False