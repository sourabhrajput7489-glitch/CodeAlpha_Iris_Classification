import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import darsh as da

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="wide"
)

st.title("🌸 Iris Flower Classification")

st.markdown(
    "Predict Iris flower species using Machine Learning."
)

st.divider()
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["target"] = iris.target

df["species"] = df["target"].map({
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica"
})

df = df.drop_duplicates()

X = df[iris.feature_names]
y = df["target"]
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Samples", len(df))
col2.metric("Total Features", X.shape[1])
col3.metric("Flower Species", 3)
col4.metric("ML Models", 4)

st.subheader("Iris Dataset")

st.dataframe(df, use_container_width=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

for model in models.values():
    model.fit(X_train, y_train)
st.sidebar.header("🌸 Flower Measurements")

sepal_length = st.sidebar.slider(
    "Sepal Length (cm)", 4.0, 8.0, 5.1
)

sepal_width = st.sidebar.slider(
    "Sepal Width (cm)", 2.0, 4.5, 3.5
)

petal_length = st.sidebar.slider(
    "Petal Length (cm)", 1.0, 7.0, 1.4
)

petal_width = st.sidebar.slider(
    "Petal Width (cm)", 0.1, 2.5, 0.2
)

selected_model = st.sidebar.selectbox(
    "Select ML Model",
    list(models.keys())
)
st.subheader("🌺 Flower Species Prediction")

input_data = pd.DataFrame(
    [[sepal_length, sepal_width, petal_length, petal_width]],
    columns=X.columns
)

if st.sidebar.button("Predict Flower", type="primary"):

    model = models[selected_model]

    prediction = model.predict(input_data)[0]

    species = iris.target_names[prediction].capitalize()

    accuracy = model.score(X_test, y_test) * 100

    st.success(f"Predicted Flower: {species}")

    col1, col2 = st.columns(2)

    col1.metric("Selected Model", selected_model)

    col2.metric("Model Test Accuracy", f"{accuracy:.2f}%")
   