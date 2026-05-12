import streamlit as st
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load pretrained model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Function: Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W+', ' ', text)
    return (text)
#################################################################
#text1="This is Machine Learning Feb 2026 batch. @#$"
#print(clean_text(text1))

# Streamlit UI
st.title("Resume Screening App")

st.write("Upload Resume and Job Description files")

resume_file = st.file_uploader("Upload Resume File", type=["txt"])

jd_file = st.file_uploader("Upload Job Description File", type=["txt"])

if st.button("Check Match"):
    if resume_file is not None and jd_file is not None:
        resume_text = resume_file.read().decode("utf-8")
        job_description = jd_file.read().decode("utf-8")

        #st.write(resume_text)

        # Clean Text
        resume_clean = clean_text(resume_text)
        jd_clean = clean_text(job_description)

        # Convert to embeddings (numerical vectors)
        resume_embedding = model.encode(resume_clean)
        jd_embedding = model.encode(jd_clean)
        print(resume_embedding)

        # Compute similarity
        similarity = cosine_similarity([resume_embedding], [jd_embedding])[0][0]

        st.subheader("Resume Screening Result")
        st.write(f"Match Score: {round(similarity * 100, 2)}%")

        if similarity > 0.7:
            st.success("Result: Strong Match! ✅")

        elif similarity > 0.5:
            st.warning("Result: Moderate Match! ⚠️")

        else:
            st.error("Result: Poor Match! ❌")
#python -m streamlit run resume_screening3.py