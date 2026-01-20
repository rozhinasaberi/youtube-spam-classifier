# Youtube Spam Detection Project
# using Bag of Words + TF-IDF + Naive Bayes

import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# sklearn stuff
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# load file
df = pd.read_csv("Youtube02-KatyPerry.csv")

# just showing what the data looks like
print(df.head())
print(df.columns)

# project only needs text + label
df = df[["CONTENT", "CLASS"]]

print("shape:", df.shape)
print(df["CLASS"].value_counts())

# quick check on lengths
df["text_length"] = df["CONTENT"].astype(str).str.len()
print(df["text_length"].describe())

# nltk prep
try:
    stop_words = set(stopwords.words("english"))
except:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))

stemmer = PorterStemmer()

# kind of messy basic cleaning but works fine
def clean_text(txt):
    txt = str(txt).lower()
    txt = re.sub(r"http\S+|www\S+", "", txt)
    txt = re.sub(r"[^a-z\s]", " ", txt)
    words = txt.split()
    cleaned = [stemmer.stem(w) for w in words if w not in stop_words]
    return " ".join(cleaned)

# apply cleaning
df["clean"] = df["CONTENT"].apply(clean_text)

print("before:", df["CONTENT"][0])
print("after :", df["clean"][0])

# bag of words
vectorizer = CountVectorizer()
X_counts = vectorizer.fit_transform(df["clean"])
y = df["CLASS"].values

print("bow shape:", X_counts.shape)
print("sample features:", vectorizer.get_feature_names_out()[:20])

# tfidf
tfidf = TfidfTransformer()
X_tfidf = tfidf.fit_transform(X_counts)

print("tfidf shape:", X_tfidf.shape)

# shuffle everything
df_shuf = df.sample(frac=1, random_state=42).reset_index(drop=True)

X_counts_shuf = vectorizer.transform(df_shuf["clean"])
X_tfidf_shuf = tfidf.transform(X_counts_shuf)
y_shuf = df_shuf["CLASS"].values

# manual train/test split (no train_test_split allowed)
n = X_tfidf_shuf.shape[0]
split = int(0.75 * n)

X_train = X_tfidf_shuf[:split]
X_test = X_tfidf_shuf[split:]
y_train = y_shuf[:split]
y_test = y_shuf[split:]

print("train:", X_train.shape)
print("test:", X_test.shape)

# train Naive Bayes
nb = MultinomialNB()
nb.fit(X_train, y_train)

# 5-fold CV on training part only
cv = cross_val_score(nb, X_train, y_train, cv=5, scoring="accuracy")
print("cv scores:", cv)
print("cv mean:", cv.mean())

# test the model
y_pred = nb.predict(X_test)
print("confusion matrix:")
print(confusion_matrix(y_test, y_pred))
print("accuracy:", accuracy_score(y_test, y_pred))

# testing with new comments we wrote
new_comments = [
    "I love this song so much, I've been replaying it all day!",
    "Katy Perry never disappoints, the visuals in this video are amazing.",
    "This brings back so many childhood memories, thank you for uploading.",
    "Her voice is so unique, I got chills listening to this live performance.",
    "Win a FREE iPhone now!!! Click this link and claim your prize today!",
    "Make $$$ working from home, visit my channel and subscribe!!!"
]

new_clean = [clean_text(x) for x in new_comments]
new_counts = vectorizer.transform(new_clean)
new_tfidf = tfidf.transform(new_counts)

new_pred = nb.predict(new_tfidf)

print("\nResults for new comments:")
for txt, p in zip(new_comments, new_pred):
    print(("SPAM" if p == 1 else "NOT SPAM"), "-", txt)
