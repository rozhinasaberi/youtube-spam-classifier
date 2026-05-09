from pathlib import Path
import re

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "YoutubeSpamClassifier" / "Youtube02-KatyPerry.csv"


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\\S+|www\\S+", " ", text)
    text = re.sub(r"[^a-z\\s]", " ", text)
    return re.sub(r"\\s+", " ", text).strip()


@st.cache_data
def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df = df[["CONTENT", "CLASS"]].copy()
    df["clean"] = df["CONTENT"].map(clean_text)
    return df


@st.cache_resource
def train_pipeline() -> tuple[Pipeline, float]:
    df = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        df["clean"],
        df["CLASS"],
        test_size=0.25,
        random_state=42,
        stratify=df["CLASS"],
    )

    model = Pipeline(
        [
            ("vectorizer", CountVectorizer(stop_words="english")),
            ("tfidf", TfidfTransformer()),
            ("classifier", MultinomialNB()),
        ]
    )
    model.fit(x_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(x_test))
    return model, accuracy


st.set_page_config(
    page_title="YouTube Spam Classifier",
    page_icon="▶️",
    layout="centered",
)

st.title("▶️ YouTube Spam Classifier")
st.write(
    "Classify a YouTube comment as **Spam** or **Not Spam** using a text "
    "classification model based on Bag-of-Words, TF-IDF, and Naive Bayes."
)

df = load_dataset()
model, accuracy = train_pipeline()

with st.expander("Project Snapshot", expanded=True):
    col1, col2, col3 = st.columns(3)
    col1.metric("Comments", f"{len(df):,}")
    col2.metric("Spam comments", f"{int(df['CLASS'].sum()):,}")
    col3.metric("Test accuracy", f"{accuracy:.1%}")

comment = st.text_area(
    "Paste a YouTube comment",
    value="WIN a FREE iPhone now! Click my profile!",
    height=140,
)

if st.button("Classify Comment", type="primary", use_container_width=True):
    cleaned = clean_text(comment)
    if not cleaned:
        st.warning("Enter a comment first.")
    else:
        prediction = int(model.predict([cleaned])[0])
        probabilities = model.predict_proba([cleaned])[0]

        if prediction == 1:
            st.error("Prediction: SPAM")
        else:
            st.success("Prediction: NOT SPAM")

        c1, c2 = st.columns(2)
        c1.metric("Spam probability", f"{probabilities[1]:.1%}")
        c2.metric("Not spam probability", f"{probabilities[0]:.1%}")

st.caption(
    "Dataset: YouTube Spam Collection. This Streamlit version trains the model "
    "from the included dataset when the app starts."
)
