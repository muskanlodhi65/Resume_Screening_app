import streamlit as st
import pickle
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Download NLTK resources
nltk.download("punkt")
nltk.download("stopwords")

# Load model and vectorizer
clf = pickle.load(open("clf.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

# Resume cleaning function
def cleanResume(txt):
    cleanText = re.sub(r"http\S+\s", " ", txt)
    cleanText = re.sub(r"\r\n\s*", " ", cleanText)
    cleanText = re.sub(r"#\s+", " ", cleanText)
    cleanText = re.sub(r'[%s]' % re.escape("""!"#$%&'()*+,=,/:;<=>?@[\]^_`{|}~"""), " ", cleanText)
    cleanText = re.sub(r"\s+", " ", cleanText)
    return cleanText

# Mapping predicted category ID to label
category_mapping = {
    0: "Advocate",
    1: "Arts",
    2: "Automation Testing",
    3: "Blockchain",
    4: "Business Analyst",
    5: "Civil Engineer",
    6: "Data Science",
    7: "Database",
    8: "DevOps Engineer",
    9: "DotNet Developer",
    10: "ETL Developer",
    11: "Electrical Engineering",
    12: "HR",
    13: "Hadoop",
    14: "Health and fitness",
    15: "Java Developer",
    16: "Mechanical Engineer",
    17: "Network Security Engineer",
    18: "Operations Manager",
    19: "PMO",
    20: "Python Developer",
    21: "SAP Developer",
    22: "Sales",
    23: "Testing",
    24: "Web Designing",
}

# Streamlit UI
def main():
    st.title("📄 Resume Screening App")
    uploaded_file = st.file_uploader("Upload your resume (.txt or .pdf)", type=['txt', 'pdf'])

    if uploaded_file is not None:
        try:
            resume_bytes = uploaded_file.read()
            resume_text = resume_bytes.decode('utf-8')
        except UnicodeDecodeError:
            resume_text = resume_bytes.decode('latin-1')

        st.subheader("📄 Original Resume (First 300 characters):")
        st.write(resume_text[:300] + " ...")

        # Clean and predict
        cleaned_resume = cleanResume(resume_text)
        input_features = tfidf.transform([cleaned_resume])
        prediction_id = clf.predict(input_features)[0]
        category_name = category_mapping.get(prediction_id, 'Unknown')

        st.subheader("✅ Predicted Category:")
        st.success(category_name)

if __name__ == "__main__":
    main()
