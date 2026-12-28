import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.title("🫆Can AI Predict a Product Return?")
st.info("Classification Project: Will customer return this product?")

df = pd.DataFrame({
    "Price_k": [5, 8, 45, 60, 12, 50, 7, 55, 10, 48, 6, 65, 15, 42, 9, 58, 11, 52, 14, 70],
    "Delivery_Days": [2, 3, 7, 8, 2, 6, 1, 9, 3, 7, 2, 8, 4, 6, 2, 7, 3, 8, 4, 9],
    "Rating": [5, 4, 2, 1, 5, 2, 5, 1, 4, 2, 5, 1, 4, 3, 5, 2, 4, 1, 4, 1],
    "Previous_Returns": [0, 0, 3, 4, 0, 2, 0, 5, 1, 3, 0, 4, 1, 2, 0, 3, 0, 4, 1, 5],
    "Returned": [0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
})

X = df.drop("Returned", axis=1)
y = df["Returned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

model = XGBClassifier(eval_metric="logloss")
model.fit(X_train, y_train)

pred = model.predict(X_test)

st.subheader("☄️Testing Metrics")
st.write("Accuracy:", round(accuracy_score(y_test, pred), 3))
st.write("Precision:", round(precision_score(y_test, pred, zero_division=0), 3))
st.write("Recall:", round(recall_score(y_test, pred, zero_division=0), 3))
st.write("F1:", round(f1_score(y_test, pred, zero_division=0), 3))

st.subheader("🐻‍❄️Try Your Own Customer")
currency = st.selectbox("Currency",["£","¢","$","¥"])
price = st.number_input("Price", 0, 800, 10)
delivery = st.slider("Delivery Days", 1, 14, 7)
rating = st.slider("Product Rating", 1, 5, 2)
previous = st.slider("Previous Returns", 0, 100, 3)

if st.button("Predict"):
    result = model.predict([[price, delivery, rating, previous]])[0]
    if result == 1:
        st.error("♨️High Return Risk")
    else:
        st.success("💡Customer Will Keep It")

st.caption("⚠️ Stay within the ranges below. This model was trained on Price 0–800, Delivery 1–14 days, Rating 1–5, and Previous Returns 0–100. Values outside these ranges are extrapolation and predictions may be unreliable.")