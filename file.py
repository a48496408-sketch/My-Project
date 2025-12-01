import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import altair as alt
import pickle
import streamlit as st
import statsmodels.api as sm
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Kidney Disease ML App", page_icon="🧬", layout="wide")

# -------------------------------------------------------
# LOAD DATASET
# -------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("kidney_disease_dataset.csv")
    return df

df = load_data()
st.title("🧬 Kidney Disease Prediction Dashboard")

st.subheader("📌 Raw Dataset Preview")
st.dataframe(df.head())

# -------------------------------------------------------
# DATA CLEANING & ENCODING
# -------------------------------------------------------
num_cols = df.select_dtypes(include=['int64','float64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

label = LabelEncoder()
for col in cat_cols:
    df[col] = label.fit_transform(df[col])

st.success("✔ Data Cleaned & Encoded Successfully!")

# -------------------------------------------------------
# ADVANCED VISUALIZATION SECTION
# -------------------------------------------------------
st.header("📊 Data Visualization")

tab1, tab2, tab3 = st.tabs(["Correlation", "Distribution", "Interactive Plots"])

with tab1:
    fig, ax = plt.subplots(figsize=(10,5))
    sns.heatmap(df.corr(), cmap="coolwarm", annot=False, ax=ax)
    st.pyplot(fig)

with tab2:
    target_col = st.selectbox("Select column for distribution", df.columns)
    fig = px.histogram(df, x=target_col, color="CKD_Status")
    fig.show()
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    col_x = st.selectbox("Select X axis", df.columns)
    col_y = st.selectbox("Select Y axis", df.columns)
    if 'classification' not in df.columns:
        df['classification'] = 0
    df['classification'] = df['classification'].astype(str)
    scatter = alt.Chart(df).mark_circle(size=70).encode(
        x=col_x,
        y=col_y,
        color=alt.Color('classification:N'),  # N = nominal
        tooltip=['classification', col_x, col_y]
    ).interactive()
    st.altair_chart(scatter, use_container_width=True)

# -------------------------------------------------------
# TRAIN MODEL
# -------------------------------------------------------
st.header("🤖 Model Training")

X = df.drop(columns=[target_col])
y = df[target_col]


test_size = st.slider("Test Size (%)", 10, 50, 20)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100, random_state=42)

model = RandomForestClassifier(random_state=42)


if st.button("Train Model"):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    st.success(f"🎯 Model Accuracy: {accuracy*100:.2f}%")
    st.text("classification Report")
    st.text(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    fig_cm = px.imshow(cm, text_auto=True, title="Confusion Matrix")
    st.plotly_chart(fig_cm)

    pickle.dump(model, open("model.pkl", "wb"))
    st.success("Model saved successfully as model.pkl")

# -------------------------------------------------------
# LIVE PREDICTION AREA
# -------------------------------------------------------
st.header("🧪 Make Prediction")

if os.path.exists("model.pkl"):
    model = pickle.load(open("model.pkl", "rb"))

    user_data = []
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_col = pd.to_numeric(df[col], errors='coerce')
            default_value = numeric_col.mean(skipna=True) 
            value = st.number_input(f"Enter {col}", value=float(default_value))
        else:
        
            default_value = df[col].mode()[0]
            value = st.selectbox(f"Select {col}", options=df[col].unique(), index=list(df[col].unique()).index(default_value))
        user_data.append(value)

    if st.button("Predict"):
        result = model.predict([user_data])[0]
        if result == 1:
            st.error("⚠ Kidney Disease Detected")
        else:
            st.success("🟢 No Kidney Disease Detected")
