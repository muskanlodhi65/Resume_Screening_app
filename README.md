# Resume_Screening_app
A Streamlit-based Resume Screening App using Machine Learning to analyze and classify resumes based on skills and job relevance.
Resume Screening and ATS Tracker Application

The "Resume Screening and ATS Tracker" is an intelligent web-based application developed using "Streamlit", *Machine Learning (ML)", and "Natural Language Processing (NLP)".  
The system is designed to automate the resume evaluation process and assist recruiters in efficiently identifying suitable candidates by analyzing resumes and generating an "Applicant Tracking System (ATS)" compatibility score.

In recruitment, the process of manually reviewing and shortlisting resumes can be highly time-consuming and subjective.  
This application automates the screening process by leveraging "machine learning algorithms" to extract key information from resumes, assess skill relevance, and calculate an ATS score that indicates how closely a candidate’s resume matches a given job description.  
The system enhances the accuracy, fairness, and efficiency of candidate evaluation, reducing manual effort and bias in the initial screening phase.

Objectives

- To automate the resume screening process using ML and NLP.  
- To predict the most relevant job category for a given resume.  
- To calculate an ATS score by comparing resume content with a provided job description.  
- To present results through an interactive and user-friendly interface built with Streamlit.  

---
System Features

- Resume Upload: Supports `.pdf` and `.txt` formats.  
- Text Extraction: Extracts relevant data from resumes using NLP techniques.  
- Skill Extraction: Identifies candidate skills and keywords for job relevance.  
- ATS Tracker: Calculates a similarity-based score to evaluate resume-job matching.  
- Job Role Prediction: Predicts the most suitable job category based on extracted information.  
- Interactive Interface: Provides real-time visualization and result display through Streamlit.  

---

Technical Specifications

Category  Technologies Used 
->Programming Language - Python
->Framework - Streamlit
->Machine Learning Libraries - Scikit-Learn, Pandas, Numpy, Matplotlib
->NLP Liraries - nltk, re
->Deployment Platform - Streamli Cloud
->Version Control - Git and Github

System Architecture

1. Input Layer: User uploads resume(s) and provides a job description.  
2. Preprocessing Layer: The application cleans and tokenizes text data using NLP methods.  
3. Feature Extraction: Extracts keywords and skills from both resume and job description.  
4. ML Model Prediction: A trained ML model classifies the resume into a job role.  
5. ATS Calculation: The system computes a similarity score to measure resume-job alignment.  
6. Output Layer: Displays predicted job category, ATS score, and skill match insights.



