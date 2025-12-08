import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import pickle
import streamlit as st
import nltk
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv(r"C:\Users\Dell\Downloads\UpdatedResumeDataSet.csv.zip")
print(df)
print(df.head())
print(df.shape)
print(df['Category'].value_counts())

# ==========================
# Plot Category Distribution
# ==========================
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x='Category')
plt.xticks(rotation=90)
plt.title("Category Value in Resume")
plt.tight_layout()
plt.show()

# Pie Chart
counts = df['Category'].value_counts()
labels = df['Category'].unique()
plt.figure(figsize=(15, 10))
plt.xticks(rotation=45)
plt.pie(counts, labels=labels, autopct="%1.1f%%", shadow=True,
        colors=plt.cm.viridis(np.linspace(0, 1, len(counts))))
plt.show()

# ==========================
# Resume Cleaning Function
# ==========================
def cleanResume(txt):
    cleanText = re.sub("http\S+\s", " ", txt)
    cleanText = re.sub("\r\n\s", '', cleanText)
    cleanText = re.sub("#\s+\s", '', cleanText)
    cleanText = re.sub('[%s]' % re.escape("""!"#$%&'()*+,=,/:;<=>?@[\]^_`{|}~"""),
                       " ", cleanText)
    cleanText = re.sub("\s+", " ", cleanText)
    return cleanText

print("\n🔹 Original Resume (First 500 chars):\n")
print(df["Resume"][0][:500])

print("\n🔹 Cleaned Resume (First 500 chars):\n")
print(cleanResume(df["Resume"][0])[:500])

df["Cleaned_Resume"] = df["Resume"].apply(lambda x: cleanResume(x))
print("\n🔹 Cleaned Resume Column Added!")
print(df[["Category", "Cleaned_Resume"]].head())

# ==========================
# Label Encoding
# ==========================
le = LabelEncoder()
le.fit(df['Category'])
df['Category'] = le.transform(df['Category'])
print(df['Category'])
print(df['Category'].unique())

# ==========================
# TF-IDF Vectorization
# ==========================
tfidf = TfidfVectorizer(stop_words="english")
tfidf.fit(df['Resume'])
required_text = tfidf.transform(df['Resume'])

# Train-Test Split
X_train, X_test, Y_train, Y_test = train_test_split(required_text, df["Category"], random_state=42)
print(X_train.shape)
print(X_test.shape)

# ==========================
# Model Training
# ==========================
clf = OneVsRestClassifier(KNeighborsClassifier())
clf.fit(X_train, Y_train)
ypred = clf.predict(X_test)
print("Accuracy:", accuracy_score(Y_test, ypred))

# ==========================
# Save Model
# ==========================
pickle.dump(tfidf, open('tfidf.pkl', 'wb'))
pickle.dump(clf, open('clf.pkl', 'wb'))

# ==========================
# Test with Example Resume
# ==========================
myresume = """Muskan Lodhi
💻 GitHub: muskanlodhi65 | 🌐 LinkedIn: https://www.linkedin.com/in/muskan-lodhi-6b4259298 | 📧 muskanlodhi5190@gmail.com | 📱 +91 8602208320
Summary:
Self-motivated and detail-oriented B.Tech (Artificial Intelligence & Machine Learning) student...
"""

clf = pickle.load(open("clf.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

cleaned_resume = cleanResume(myresume)
input_features = tfidf.transform([cleaned_resume])
prediction_id = clf.predict(input_features)[0]

category_mapping = {
    15: 'Java Developer',
    23: 'Testing',
    8: 'Devops Engineer',
    20: 'Python Engineer',
    24: 'Web Designing',
    12: "HR",
    13: "Hadoop",
    3: "Blockchain",
    10: "ETL Developer",
    18: "Operation Manager",
    6: "Data Science",
    22: "Sales",
    16: "Mechanical Engineer",
    1: "Arts",
    7: "Database",
    11: "Electrical Engineering",
    14: "Health and Fitness",
    19: "PMO",
    4: "Business Analyst",
    9: "DotNet Developer",
    2: "Automation Testing",
    17: "Network Security Engineer",
    21: "SAP Developer",
    5: "Civil Engineer",
    0: "Advocate",
}

category_name = category_mapping.get(prediction_id, 'Unknown')
print("Predicted Name:", category_name)
print("Prediction ID:", prediction_id)

# ==========================
# Streamlit App
# ==========================
nltk.download("punkt")
nltk.download("stopwords")

def main():
    st.title("Resume Screening App")
    uploaded_file = st.file_uploader("Upload Resume", type=['txt', 'pdf'])

    if uploaded_file is not None:
        try:
            resume_bytes = uploaded_file.read()
            resume_text = resume_bytes.decode('utf-8')
        except UnicodeDecodeError:
            resume_text = resume_bytes.decode('latin-1')

        cleaned_resume = cleanResume(resume_text)
        input_features = tfidf.transform([cleaned_resume])

        prediction_id = clf.predict(input_features)[0]
        category_name = category_mapping.get(prediction_id, 'Unknown')

        st.write("Predicted Category:", category_name)

if __name__ == "__main__":
    main()
