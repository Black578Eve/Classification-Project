import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.title("🫆Can AI Predict a Product Return?")
st.info("Classification Project: Will customer return this product?")

df = pd.DataFrame({
    'Price':    [5, 8, 45, 60, 12, 50, 7, 55, 10, 40, 65, 15, 48, 9, 70, 20, 42, 6, 58, 11,
        14, 52, 68, 18, 38, 72, 13, 44, 62, 16,
                 75, 22, 46, 8, 57, 25, 66, 12, 49, 19,
                 54, 7, 63, 28, 41, 80, 10, 51, 35, 17],

    'Delivery': [2, 3, 7, 8, 2, 6, 2, 7, 3, 5,
                 8, 3, 6, 2, 9, 4, 6, 2, 7, 3,
                 3, 7, 8, 3, 5, 9, 2, 6, 8, 3,
                 9, 4, 6, 2, 7, 4, 8, 2, 6, 3,
                 7, 2, 8, 4, 5, 10, 3, 6, 5, 3],

    'Rating':   [5, 4, 2, 1, 5, 2, 5, 2, 4, 3,
                 1, 4, 2, 5, 1, 4, 2, 5, 1, 4,
                 4, 2, 1, 4, 3, 1, 5, 2, 1, 4,
                 1, 3, 2, 5, 2, 3, 1, 5, 2, 4,
                 2, 5, 1, 3, 3, 1, 4, 2, 3, 4],

    'Previous': [0, 1, 0, 0, 1, 0, 0, 1, 0, 0,
                 1, 0, 0, 0, 1, 0, 0, 0, 1, 0,
                 0, 1, 1, 0, 0, 1, 0, 0, 1, 0,
                 1, 0, 1, 0, 0, 0, 1, 0, 1, 0,
                 0, 0, 1, 0, 0, 1, 0, 1, 0, 0],

    'Returned': [0, 0, 1, 1, 0, 1, 0, 1, 0, 1,
                 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                 0, 1, 1, 0, 0, 1, 0, 1, 1, 0,
                 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                 1, 0, 1, 0, 1, 1, 0, 1, 0, 0]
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
price = st.number_input("Price", 5, 80, 10, step = 1, key = "price_v2" )
delivery = st.slider("Delivery Days", 2, 10, 3)
rating = st.slider("Rating", 1, 5, 2)
previous = st.slider("Previous Returns", 0, 1,0)

if st.button("Predict"):
    proba = model.predict_proba([[price, delivery, rating, previous]])[0][1]
    result = model.predict([[price, delivery, rating, previous]])[0]

    st.write(f"Return probability: {proba:.1%}")
    st.progress(float(proba))

    if result == 1:
        st.error("♨️High Return Risk")
    else:
        st.success("💡Customer Will Keep It")

st.caption("⚠️ Warning: This model was trained on only 50 sample customers. Stay within Price 5-80, Delivery 2-10 days, Rating 1-5, and Previous Returns 0-1. Values outside these ranges are extrapolation, and predictions may be unreliable. This is a learning project, not a real business decision tool.")