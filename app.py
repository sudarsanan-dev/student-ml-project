import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Title
st.title("Student Marks Predictor 🎓")

# Input
study_hours = st.slider("Study Hours", 0, 10, 5)
sleep_hours = st.slider("Sleep Hours", 0, 10, 7)
social_media = st.slider("Social Media Hours", 0, 10, 2)

# Dataset
data = {
    "study_hours": [2,3,4,5,6,7,8,1,2,6],
    "sleep_hours": [6,7,6,7,8,7,8,5,6,7],
    "social_media_hours": [4,3,2,2,1,1,0,5,4,1],
    "marks": [40,50,55,65,75,80,90,30,35,78]
}

df = pd.DataFrame(data)

X = df[['study_hours', 'sleep_hours', 'social_media_hours']]
y = df['marks']

model = LinearRegression()
model.fit(X, y)

# Predict
if st.button("Predict"):
    result = model.predict([[study_hours, sleep_hours, social_media]])
    st.success(f"Predicted Marks: {result[0]:.2f}")