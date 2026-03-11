import streamlit as st
import pandas as pd
import plotly.express as px
import os
import uuid

from database import Database
from model import ResumeRanker
from utils import (
    extract_text, clean_text,
    extract_emails, extract_phone_numbers, extract_location,
    extract_years_experience, extract_education_level,
    extract_skills_from_text, extract_required_experience,
    extract_required_education
)
from config import THRESHOLD, SKILLS_LIST, CERTIFICATIONS_LIST


def format_gap_text(gaps):
    text = ""
    if gaps['missing_skills']:
        text += f"**Missing skills:** {', '.join(gaps['missing_skills'][:5])}"
        if len(gaps['missing_skills']) > 5:
            text += f" and {len(gaps['missing_skills']) - 5} more"
        text += "\n"
    if gaps['experience_gap'] > 0:
        text += f"**Experience shortfall:** {gaps['experience_gap']} years\n"
    elif gaps['experience_gap'] < 0:
        text += f"**Experience exceeds requirement** by {abs(gaps['experience_gap'])} years\n"
    if gaps['education_gap'] > 0:
        text += f"**Education gap:** Candidate's level is {gaps['education_gap']} levels below required.\n"
    elif gaps['education_gap'] < 0:
        text += f"**Education exceeds requirement** by {abs(gaps['education_gap'])} levels.\n"
    if gaps['missing_certifications']:
        text += f"**Missing certifications:** {', '.join(gaps['missing_certifications'])}\n"
    if not text:
        text = "No major gaps detected."
    return text


st.set_page_config(page_title="AI Resume Ranker", layout="wide")

logo_path = "photo.jpg"
if os.path.exists(logo_path):
    col_logo, col_title = st.columns([1, 5])
    with col_logo:
        st.image(logo_path, width=100)
    with col_title:
        st.title("📄 AI Resume Ranking System")
        st.markdown("Learn from your feedback to automatically rank resumes. AI suggestions are shown even before model training.")
else:
    st.title("📄 AI Resume Ranking System")
    st.markdown("Learn from your feedback to automatically rank resumes. AI suggestions are shown even before model training.")
    st.warning("Logo file not found. Place 'photo.jpg' in the app directory to display branding.")

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "db" not in st.session_state:
    st.session_state.db = Database()
if "ranker" not in st.session_state:
    st.session_state.ranker = None
if "current_jd" not in st.session_state:
    st.session_state.current_jd = ""
if "model_trained_for_jd" not in st.session_state:
    st.session_state.model_trained_for_jd = None

with st.sidebar:
    st.header("🔑 Cohere API Key")
    api_key = st.text_input("Enter your Cohere API key (optional, but boosts accuracy)", type="password")
    st.session_state.ranker = ResumeRanker(api_key if api_key else None)

    if st.session_state.ranker and st.session_state.ranker.load():
        st.success("Model loaded from disk.")
        st.session_state.model_trained_for_jd = st.session_state.ranker.jd_text
    else:
        st.info("No pre-trained model found.")

    st.markdown("---")
    if st.button("🗑️ Reset Database (Clear all data)"):
        st.session_state.db.reset_database()
        if os.path.exists("resume_ranker_model.pkl"):
            os.remove("resume_ranker_model.pkl")
        st.session_state.ranker = None
        st.session_state.current_jd = ""
        st.session_state.model_trained_for_jd = None
        st.success("Database reset. Refresh the page.")
        st.rerun()

st.header("1. Enter Job Description")
jd_input_method = st.radio(
    "Choose input method:",
    ["Paste text", "Upload PDF"],
    horizontal=True
)

if jd_input_method == "Paste text":
    new_jd = st.text_area("Paste the job description here", height=200, value=st.session_state.current_jd)
    if new_jd:
        st.session_state.current_jd = new_jd
else:
    uploaded_jd_file = st.file_uploader(
        "Upload a PDF file containing the job description",
        type=["pdf"],
        key="jd_uploader"
    )
    if uploaded_jd_file is not None:
        try:
            jd_raw_text = extract_text(uploaded_jd_file)
            jd_cleaned = clean_text(jd_raw_text)
            st.session_state.current_jd = jd_cleaned
            st.success("Job description extracted from PDF.")
            with st.expander("Preview extracted text"):
                st.text(jd_cleaned[:1000] + "..." if len(jd_cleaned) > 1000 else jd_cleaned)
        except Exception as e:
            st.error(f"❌ Could not extract text: {str(e)}")
            st.info("Please try pasting the job description manually using the 'Paste text' option.")

if not st.session_state.current_jd:
    st.info("Please provide a job description to begin.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📤 Upload Resumes",
    "👤 Human Review",
    "🤖 Auto Rank",
    "📊 Stats & Model",
    "✅ Accepted Resumes"
])

with tab1:
    st.header("Upload Resumes")
    uploaded_files = st.file_uploader(
        "Choose resume files (txt, pdf, docx)",
        type=["txt", "pdf", "docx"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for file in uploaded_files:
            text = extract_text(file)
            if text:
                cleaned = clean_text(text)
                resume_id = st.session_state.db.add_resume(
                    file.name,
                    cleaned,
                    st.session_state.current_jd,
                    st.session_state.session_id
                )
                st.success(f"Uploaded: {file.name} (ID: {resume_id})")
            else:
                st.error(f"Could not extract text from {file.name}")

with tab2:
    st.header("Human Review")
    st.markdown(f"**Current Job Description:** {st.session_state.current_jd[:200]}...")

    labeled_count = st.session_state.db.get_labeled_count(st.session_state.current_jd)
    st.metric("Labeled Resumes", f"{labeled_count} / {THRESHOLD}")

    if labeled_count >= THRESHOLD:
        st.success(f"✅ Target of {THRESHOLD} human-labeled resumes reached! You can now use Auto Rank.")
    else:
        st.info(f"Need {THRESHOLD - labeled_count} more labels to train the model.")

    unprocessed = st.session_state.db.get_unprocessed_resumes_unique(
        st.session_state.current_jd,
        st.session_state.session_id
    )

    if not unprocessed:
        st.write("No unprocessed resumes. Upload more in the Upload tab.")
    else:
        for rid, fname, text in unprocessed:
            emails = extract_emails(text)
            phones = extract_phone_numbers(text)
            location = extract_location(text)
            candidate_exp = extract_years_experience(text)
            candidate_edu = extract_education_level(text)
            resume_skills = extract_skills_from_text(text, SKILLS_LIST)
            resume_certs = extract_skills_from_text(text, CERTIFICATIONS_LIST)

            jd_skills = extract_skills_from_text(st.session_state.current_jd, SKILLS_LIST)
            jd_certs = extract_skills_from_text(st.session_state.current_jd, CERTIFICATIONS_LIST)
            required_exp = extract_required_experience(st.session_state.current_jd)
            required_edu = extract_required_education(st.session_state.current_jd)

            matched_skills = list(set(resume_skills) & set(jd_skills))
            missing_skills = list(set(jd_skills) - set(resume_skills))
            matched_certs = list(set(resume_certs) & set(jd_certs))
            missing_certs = list(set(jd_certs) - set(resume_certs))

            lines = text.split('\n')
            name_guess = lines[0].strip() if lines else fname
            if len(name_guess) > 60:
                name_guess = name_guess[:60] + "..."

            with st.expander(f"📄 {fname} – {name_guess}"):
                col1, col2 = st.columns([2, 1])

                with col1:
                    st.markdown(
                        f"**Location:** {location} | "
                        f"**Email:** {emails[0] if emails else 'N/A'} | "
                        f"**Phone:** {phones[0] if phones else 'N/A'}"
                    )
                    st.markdown("#### 📊 JD Match Summary")
                    st.markdown(f"**Skills:** ✅ {len(matched_skills)} matched, ❌ {len(missing_skills)} missing")

                    if matched_skills:
                        st.markdown(
                            f"*Matched:* {', '.join(matched_skills[:5])}"
                            f"{'...' if len(matched_skills) > 5 else ''}"
                        )
                    if missing_skills:
                        st.markdown(
                            f"*Missing:* {', '.join(missing_skills[:5])}"
                            f"{'...' if len(missing_skills) > 5 else ''}"
                        )

                    st.markdown(f"**Certifications:** ✅ {len(matched_certs)} matched, ❌ {len(missing_certs)} missing")

                    if matched_certs:
                        st.markdown(
                            f"*Matched:* {', '.join(matched_certs[:3])}"
                            f"{'...' if len(matched_certs) > 3 else ''}"
                        )
                    if missing_certs:
                        st.markdown(
                            f"*Missing:* {', '.join(missing_certs[:3])}"
                            f"{'...' if len(missing_certs) > 3 else ''}"
                        )

                    exp_status = "✅ Meets" if candidate_exp >= required_exp else "❌ Below"
                    edu_names = ['None', 'High School', 'Bachelor', 'Master', 'PhD']
                    edu_status = "✅ Meets" if candidate_edu >= required_edu else "❌ Below"

                    st.markdown(f"**Experience:** {candidate_exp} yrs (req {required_exp}) – {exp_status}")
                    st.markdown(f"**Education:** {edu_names[candidate_edu]} (req {edu_names[required_edu]}) – {edu_status}")

                    summary_text = text[:200].replace('\n', ' ') + "..." if len(text) > 200 else text
                    st.markdown("**Brief:** " + summary_text)

                    st.text_area("Show full resume text", text, height=300, key=f"full_text_{rid}")

                with col2:
                    if st.button("✅ Accept", key=f"acc_{rid}"):
                        st.session_state.db.add_feedback(rid, 1)
                        st.success("Feedback recorded.")
                        st.rerun()

                    if st.button("❌ Reject", key=f"rej_{rid}"):
                        st.session_state.db.add_feedback(rid, 0)
                        st.success("Feedback recorded.")
                        st.rerun()

                    if st.button("⏭️ Skip", key=f"skip_{rid}"):
                        st.session_state.db.skip_resume(rid)
                        st.info("Resume skipped (will not appear again).")
                        st.rerun()

with tab3:
    st.header("Auto Ranking & Interview Offers")
    st.markdown(
        "AI's assessment is shown even before model training (based on semantic similarity). "
        "After training, model predictions appear. You can offer interviews to top candidates."
    )

    unlabeled_resumes = st.session_state.db.get_unlabeled_resumes_for_jd(
        st.session_state.current_jd,
        st.session_state.session_id
    )

    if not unlabeled_resumes:
        st.info("No unlabeled resumes found for this session. Upload more or label existing ones.")
    else:
        model_ready = (
            st.session_state.ranker is not None and
            st.session_state.ranker.is_trained and
            st.session_state.ranker.jd_text == st.session_state.current_jd
        )

        results = []
        for rid, fname, text in unlabeled_resumes:
            gaps = st.session_state.ranker.analyze_gaps(text, st.session_state.current_jd)
            gap_text = format_gap_text(gaps)

            if model_ready:
                proba = st.session_state.ranker.predict_proba(text, st.session_state.current_jd)
                ai_score = f"{proba:.2%}"
                ai_value = proba
            else:
                sim = st.session_state.ranker.compute_similarity_only(text, st.session_state.current_jd)
                ai_score = f"{sim:.2%} (preliminary)"
                ai_value = sim

            interview_status = st.session_state.db.get_interview_status(rid)
            interview_display = "✅ Offered" if interview_status else "—"

            results.append({
                "ID": rid,
                "Filename": fname,
                "AI Score": ai_score,
                "Interview": interview_display,
                "Gap Analysis": gap_text,
                "_sort_score": ai_value
            })

        results.sort(key=lambda x: x["_sort_score"], reverse=True)

        for i, r in enumerate(results):
            r["Rank"] = i + 1

        df_display = pd.DataFrame(results)
        df_display = df_display[["Rank", "Filename", "AI Score", "Interview"]]

        st.dataframe(df_display, use_container_width=True)

        for r in results:
            with st.expander(f"Details for {r['Filename']} (Rank {r['Rank']})"):
                st.markdown(r["Gap Analysis"])

                if r["Interview"] == "—" and r["_sort_score"] > 0.8:
                    if st.button("📞 Offer Interview", key=f"offer_{r['ID']}"):
                        st.session_state.db.add_interview_offer(r["ID"])
                        st.success(f"Interview offered for {r['Filename']}")
                        st.rerun()
                elif r["Interview"] == "✅ Offered":
                    st.info("Interview already offered.")

        if not model_ready:
            labeled = st.session_state.db.get_labeled_count(st.session_state.current_jd)
            if labeled >= THRESHOLD:
                if st.button("🚀 Train Model Now"):
                    with st.spinner("Training model..."):
                        data = st.session_state.db.get_labeled_data(st.session_state.current_jd)
                        try:
                            st.session_state.ranker.train(data, st.session_state.current_jd)
                            st.session_state.ranker.save()
                            st.session_state.model_trained_for_jd = st.session_state.current_jd
                            st.success("Model trained successfully!")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Training failed: {e}")
            else:
                st.info(f"Need {THRESHOLD - labeled} more labels to train the model.")

with tab4:
    st.header("Statistics & Model Info")
    all_resumes = st.session_state.db.get_all_resumes_for_jd(st.session_state.current_jd)
    total = len(all_resumes)
    labeled = sum(1 for r in all_resumes if r[3] is not None)
    accepted = sum(1 for r in all_resumes if r[3] == 1)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Resumes (this JD)", total)
    col2.metric("Labeled", labeled)
    col3.metric("Accepted", accepted)

    if labeled > 0:
        fig = px.pie(
            values=[accepted, labeled - accepted],
            names=["Accepted", "Rejected"],
            title="Labeled Resume Decisions"
        )
        st.plotly_chart(fig)

    st.subheader("Model Status")
    if st.session_state.ranker and st.session_state.ranker.is_trained:
        st.success(f"Model is trained for JD: {st.session_state.ranker.jd_text[:100]}...")
        st.info(f"Using Cohere: {'Yes' if st.session_state.ranker.use_cohere else 'No'}")

        if st.button("Retrain Model with all labeled data"):
            data = st.session_state.db.get_labeled_data(st.session_state.current_jd)
            with st.spinner("Retraining..."):
                st.session_state.ranker.train(data, st.session_state.current_jd)
                st.session_state.ranker.save()
                st.success("Model retrained.")
                st.rerun()
    else:
        st.warning("Model not yet trained.")

with tab5:
    st.header("✅ Accepted Resumes")
    st.markdown("All accepted resumes for this job description, ranked by AI score.")

    accepted_resumes = st.session_state.db.get_accepted_resumes_for_jd(st.session_state.current_jd)

    if not accepted_resumes:
        st.info("No accepted resumes for this JD yet.")
    else:
        scored = []
        for rid, fname, text in accepted_resumes:
            if st.session_state.ranker and st.session_state.ranker.is_trained:
                score = st.session_state.ranker.predict_proba(text, st.session_state.current_jd)
                score_display = f"{score:.2%}"
            else:
                if st.session_state.ranker:
                    score = st.session_state.ranker.compute_similarity_only(text, st.session_state.current_jd)
                    score_display = f"{score:.2%} (preliminary)"
                else:
                    score = 0.0
                    score_display = "N/A"

            scored.append({
                "id": rid,
                "filename": fname,
                "text": text,
                "score": score,
                "score_display": score_display
            })

        scored.sort(key=lambda x: x["score"], reverse=True)
        st.write(f"**Total unique accepted resumes:** {len(scored)}")

        for item in scored:
            with st.expander(f"📄 {item['filename']} – Score: {item['score_display']}"):
                st.text(item['text'][:500] + "..." if len(item['text']) > 500 else item['text'])
                st.download_button(
                    label="📥 Download as TXT",
                    data=item['text'],
                    file_name=f"{item['filename']}.txt",
                    mime="text/plain",
                    key=f"download_{item['id']}"
                )