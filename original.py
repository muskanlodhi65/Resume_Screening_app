import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv(r"C:\Users\Dell\Downloads\UpdatedResumeDataSet.csv.zip")
print(df)
print(df.head())
print(df.shape)
print(df['Category'].value_counts())


plt.figure(figsize=(10,5))
sns.countplot(data=df, x='Category')
plt.xticks(rotation=90)
plt.title("category value in resume")
plt.tight_layout()
plt.show()

counts = df['Category'].value_counts()
labels = df['Category'].unique()
plt.figure(figsize=(15,10))
plt.xticks(rotation=45)

plt.pie(counts,labels = labels,autopct="%1.1f%%",shadow=True,colors=plt.cm.viridis(np.linspace(0,1,2)))
plt.show() 

print(df.Resume),[0]
print(df["Resume"][0])

import re
def cleanResume(txt):
    cleanText= re.sub("http\S +\s"," ",txt)
    cleanText=re.sub("\r\n\s", '',cleanText)
    cleanText=re.sub("#\s+\s", '',cleanText)
    cleanText = re.sub('[%s]' % re.escape("""!"#$%&'()*+,=,/:;<=>?@[\]^_`{|}~"""), " ", cleanText)
    cleanText=re.sub("\s+"," ",cleanText)
    return cleanText

print("\n🔹 Original Resume (First 500 chars):\n")
print(df["Resume"][0][:500])

print("\n🔹 Cleaned Resume (First 500 chars):\n")
print(cleanResume(df["Resume"][0])[:500])

df["Cleaned_Resume"] = df["Resume"].apply(lambda x: cleanResume(x))
print("\n🔹 Cleaned Resume Column Added!")
print(df[["Category", "Cleaned_Resume"]].head())

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

le.fit(df['Category'])
df['Category'] = le.transform(df['Category'])
print(df['Category'])

print(df['Category'].unique())

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(stop_words="english")
tfidf.fit(df['Resume'])
required_text= tfidf.transform(df['Resume'])

from sklearn.model_selection import train_test_split
X_train,X_test,Y_train,Y_test = train_test_split(required_text,df["Category"],random_state=42)
print(X_train.shape)
print(X_test.shape)

from sklearn.neighbors import KNeighborsClassifier
clf= KNeighborsClassifier()
clf.fit(X_train,Y_train)
ypred= clf.predict(X_test)
print(ypred)

from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score
clf= OneVsRestClassifier(KNeighborsClassifier())
clf.fit(X_train,Y_train)
ypred=clf.predict(X_test)
print(accuracy_score(Y_test,ypred))

import pickle
pickle.dump(tfidf,open('tfidf.pkl','wb'))
pickle.dump(clf,open('clf.pkl','wb'))

myresume="""Muskan Lodhi
💻 GitHub: muskanlodhi65| | 🌐 LinkedIn:  https://www.linkedin.com/in/muskan-lodhi-6b4259298| |muskanlodhi5190@gmail.com | +91 8602208320
Summary
 
Self-motivated and detail-oriented B.Tech (Artificial Intelligence & Machine Learning) student with strong problem-solving skills and a passion for building impactful software solutions. Skilled in Python, C, CPP, SQL, and Data Analysis, with hands-on experience in projects across AI,  and Web Development. Seeking opportunities to apply technical knowledge in real-world applications and contribute to innovative projects.
Education
 
Indore Institute of Science and Technology (2023 – 2027) | CGPA: 7.5
Class 12th – MP Board (2022) | Percentage: 89%
Class 10th – MP Board (2020) | Percentage: 78 %

Technical Skills
 
•	Programming Languages: Python(main programing language), C, CPP
•	Web Technologies: HTML, CSS, JavaScript
•	Databases: MySQL
•	Tools & Platforms: VS code, Git/GitHub, Tableau
•	Core Skills: Data Structures & Algorithms, Frontend Developer, Data Visualization
Project
		.
1.	4. Precision Agriculture Research Project :
Researched IoT and ML applications in smart farming, presented in an internal research conference.
2.	5. Sign Language Translation Browser Extension (Ongoing):
Developing an AI-based extension for translating sign language in videos for accessibility.
3.	Face Recognition System (Python, OpenCV, face_recognition library):
Built a real-time face recognition system using OpenCV and deep learning models. Implemented image          capture, face encoding, and recognition functionalities for security applications.
Achievements and Certifications
	
Presented "Advancement in Agriculture: Using IoT & ML" at Internal Research Conference (2024). Selected for Internal Hackathon (2024) , developing AI and IoT-based solutions. Completed NPTEL Python: Joy of Computing (2025), Tableau Workshop (2024), and Python Internship at CodeSoft (2025). 
Soft skills
	
1.	Problem Solving
2.	Communication Skills
3.	Team Collaboration
4.	Time Management
5.	Adaptability

"""
import pickle
clf = pickle.load(open("clf.pkl","rb"))

cleaned_resume= cleanResume(myresume)
input_features = tfidf.transform([cleaned_resume])

prediction_id = clf.predict(input_features)[0]

category_mapping = {
    15: 'Java Developer',
    23: 'Testing',
    8: 'Devops Engineer',
    20: 'python Engineer',
    24: 'web designing',
    12: "HR",
    13:"Hadoop",
    3:"Blockchain",
    10: "ETL Developer",
    18:"Operation Maager",
    6:"DAta Science",
    22:"Sales",
    16:"Mechanical Engineer",
    1:"Arts",
    7:"Database",
    11:"Electrical Engineering",
    14:"Health and fitness",
    19:"PMO",
    4:"BUsiness Analyst",
    9:"DotNEt Developer",
    2:"Automation Testing",
    17:"NEtwork Security Emgineer",
    21:"SAP Developer",
    5:"Civil Engineer",
    0:"ADvocate",
}

category_name = category_mapping.get(prediction_id,' unknown')
print("predicted name:",category_name )
print(prediction_id)

import streamlit as st
import pickle
import re
import nltk
nltk.download("puntk")
nltk.download("stopwords")

clf= pickle.load(open("clf.pkl","rb"))
tfidfd= pickle.load(open("tfidf.pkl","rb"))



def main():
    st.title("Resume Screening App")
    uploaded_file = st.file_uploader("Upload resume",type['txt','pdf'])


    if uploaded_file is not None:
        try:
            resume_bytes= uploaded_file.read()
            resume_text= resume_bytes.decode('utf 8')
        except UnicodeDecodeError:
            # if utf 8 decoding fail than decoding in latin-1
            resume_text= resume_bytes.decode('latin -1')

        cleaned_resume= cleanResume(myresume)
        input_features = tfidf.transform([cleaned_resume])

        prediction_id = clf.predict(input_features)[0]
        st.write(prediction_id)

        category_mapping = {

             15: 'Java Developer',
    23: 'Testing',
    8: 'Devops Engineer',
    20: 'python Engineer',
    24: 'web designing',
    12: "HR",
    13:"Hadoop",
    3:"Blockchain",
    10: "ETL Developer",
    18:"Operation Maager",
    6:"DAta Science",
    22:"Sales",
    16:"Mechanical Engineer",
    1:"Arts",
    7:"Database",
    11:"Electrical Engineering",
    14:"Health and fitness",
    19:"PMO",
    4:"BUsiness Analyst",
    9:"DotNEt Developer",
    2:"Automation Testing",
    17:"NEtwork Security Emgineer",
    21:"SAP Developer",
    5:"Civil Engineer",
    0:"ADvocate",
        }

        category_name=category_mapping.get(prediction_id, 'unknown')

        st.write("Predicted Category:",category_name)
       




    







