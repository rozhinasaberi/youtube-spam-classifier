# Youtube Spam Detection Project 

## Team Members
# Noor Ahmad 
# Josias Ndam Mefire 
# Semir Osman 
# Rojina Saberi
# Umer Sikander

import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# Load the dataset
df = pd.read_csv("Youtube02-KatyPerry.csv")

# exploring the data
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nFirst 5 rows:\n", df.head())
print("\nMissing values:\n", df.isnull().sum())
print("\nClass distribution:\n", df["CLASS"].value_counts())

# We only need the text + class columns
df = df[["CONTENT", "CLASS"]]
df["text_length"] = df["CONTENT"].astype(str).str.len()
print("\nText length summary:\n", df["text_length"].describe())

# NLTK prep
try:
    stop_words = set(stopwords.words("english"))
except:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))

stemmer = PorterStemmer()

#cleaning data
def clean_text(txt):
    txt = str(txt).lower()
    txt = re.sub(r"http\S+|www\S+", "", txt)
    txt = re.sub(r"[^a-z\s]", " ", txt)
    words = txt.split()
    cleaned = [stemmer.stem(w) for w in words if w not in stop_words]
    return " ".join(cleaned)

df["clean"] = df["CONTENT"].apply(clean_text)

print("\nExample before cleaning:\n", df["CONTENT"][0])
print("\nAfter cleaning:\n", df["clean"][0])

#bag of Words
vectorizer = CountVectorizer()
X_counts = vectorizer.fit_transform(df["clean"])
y = df["CLASS"].values

print("\nBag-of-Words shape:", X_counts.shape)
print("Total features (vocab size):", len(vectorizer.get_feature_names_out()))
print("Sample features:", vectorizer.get_feature_names_out()[:15])

# TFIDF
tfidf = TfidfTransformer()
X_tfidf = tfidf.fit_transform(X_counts)

print("\nTF-IDF shape:", X_tfidf.shape)
print("TF-IDF average value:", X_tfidf.mean())
print("TF-IDF max value:", X_tfidf.max())

# shuffling the data 
df_shuf = df.sample(frac=1, random_state=42).reset_index(drop=True)

X_counts_shuf = vectorizer.transform(df_shuf["clean"])
X_tfidf_shuf = tfidf.transform(X_counts_shuf)
y_shuf = df_shuf["CLASS"].values

# manual 75/25 split
n = X_tfidf_shuf.shape[0]
split = int(0.75 * n)

X_train = X_tfidf_shuf[:split]
X_test = X_tfidf_shuf[split:]
y_train = y_shuf[:split]
y_test = y_shuf[split:]

print("\nTraining set size:", X_train.shape)
print("Testing set size:", X_test.shape)

#training the  model
nb = MultinomialNB()
nb.fit(X_train, y_train)

# cross validation
cv_scores = cross_val_score(nb, X_train, y_train, cv=5, scoring="accuracy")
print("\nCross-validation scores:", cv_scores)
print("Mean CV accuracy:", cv_scores.mean())

# testing the model
y_pred = nb.predict(X_test)
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
print("\nAccuracy on test set:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))

# Break down confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix Breakdown:")
print("True Non-Spam (correct):", cm[0][0])
print("False Positive (non-spam → spam):", cm[0][1])
print("False Negative (spam → non-spam):", cm[1][0])
print("True Spam (correct):", cm[1][1])

#comments 
new_comments = [
    "This video always makes me smile, I love her energy!",   # non-spam
    "Came back to listen in 2025, still a masterpiece.",      # non-spam
    "Honestly this brought back memories from high school.",  # non-spam
    "Her voice is so impressive live, I wasn’t expecting that.", # non-spam
    "WIN a FREE iPhone now! Click my profile!",               # spam
    "Make $$$ fast working from home, limited spots!"         # spam
]

new_clean = [clean_text(x) for x in new_comments]
new_counts = vectorizer.transform(new_clean)
new_tfidf = tfidf.transform(new_counts)

new_pred = nb.predict(new_tfidf)

print("\nResults for new comments:")
for txt, p in zip(new_comments, new_pred):
    label = "SPAM" if p == 1 else "NOT SPAM"
    print(label, "-", txt)
