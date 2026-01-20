# Youtube Spam Detection Project – Bag of Words + Naive Bayes
# Dataset: Youtube02-KatyPerry.csv

import pandas as pd
import numpy as np

# sklearn imports
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

# nltk imports
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re

# -----------------------------------------------------------
# 1. Load the data into a pandas data frame
# -----------------------------------------------------------

df = pd.read_csv("Youtube02-KatyPerry.csv")

print("First 5 rows:")
print(df.head(), "\n")

print("Columns:", df.columns.tolist(), "\n")

# We expect the two useful columns to be something like:
# 'CONTENT' (text) and 'CLASS' (label 0/1)
# Adjust these names if your file uses slightly different ones.
TEXT_COL = "CONTENT"
LABEL_COL = "CLASS"

# Keep only the two needed columns
df = df[[TEXT_COL, LABEL_COL]]

print("Data shape (rows, columns):", df.shape)
print("Class distribution:")
print(df[LABEL_COL].value_counts(), "\n")

# Basic exploration: comment length
df["text_length"] = df[TEXT_COL].str.len()
print("Comment length stats:")
print(df["text_length"].describe(), "\n")

# -----------------------------------------------------------
# 2. NLTK-based text preprocessing (for model building)
#    (similar idea to 'Category text predictor' lab)
# -----------------------------------------------------------

# Make sure NLTK stopwords are available
try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))

stemmer = PorterStemmer()

def clean_text(text):
    # lowercase
    text = text.lower()
    # remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    # keep only letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)
    # tokenize
    tokens = text.split()
    # remove stopwords and stem
    tokens = [stemmer.stem(t) for t in tokens if t not in stop_words]
    return " ".join(tokens)

print("Cleaning text with NLTK (this may take a few seconds)...")
df["clean_text"] = df[TEXT_COL].astype(str).apply(clean_text)

print("Original vs cleaned sample:")
print("Original:", df[TEXT_COL].iloc[0])
print("Cleaned :", df["clean_text"].iloc[0], "\n")

# -----------------------------------------------------------
# 3. Bag-of-Words using CountVectorizer.fit_transform()
# -----------------------------------------------------------

vectorizer = CountVectorizer()   # You could also pass stop_words, ngram_range, etc.
X_counts = vectorizer.fit_transform(df["clean_text"])

print("Bag-of-Words (CountVectorizer) shape:", X_counts.shape)
print("Sample feature names (first 20):")
print(vectorizer.get_feature_names_out()[:20], "\n")

# -----------------------------------------------------------
# 4. Downscale using TF-IDF (TfidfTransformer)
# -----------------------------------------------------------

tfidf = TfidfTransformer()
X_tfidf = tfidf.fit_transform(X_counts)

print("TF-IDF feature matrix shape:", X_tfidf.shape)
print("Type of X_tfidf:", type(X_tfidf), "\n")

# Labels
y = df[LABEL_COL].values

# -----------------------------------------------------------
# 5. Shuffle dataset using pandas.sample(frac=1)
# -----------------------------------------------------------

df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)

# IMPORTANT: we must shuffle features and labels consistently.
# So we recompute X and y in the same shuffled order.

X_counts_shuffled = vectorizer.transform(df_shuffled["clean_text"])
X_tfidf_shuffled = tfidf.transform(X_counts_shuffled)
y_shuffled = df_shuffled[LABEL_COL].values

print("Shuffled data shape:", X_tfidf_shuffled.shape, "\n")

# -----------------------------------------------------------
# 6. Manual 75% / 25% split using pandas / numpy
#    (NO train_test_split)
# -----------------------------------------------------------

n_total = X_tfidf_shuffled.shape[0]
n_train = int(0.75 * n_total)

X_train = X_tfidf_shuffled[:n_train]
X_test = X_tfidf_shuffled[n_train:]
y_train = y_shuffled[:n_train]
y_test = y_shuffled[n_train:]

print("Train size :", X_train.shape[0])
print("Test size  :", X_test.shape[0], "\n")

# -----------------------------------------------------------
# 7. Fit Naive Bayes classifier on training data
# -----------------------------------------------------------

nb = MultinomialNB()
nb.fit(X_train, y_train)

# -----------------------------------------------------------
# 8. 5-fold Cross-validation on TRAINING data
# -----------------------------------------------------------

# We cross-validate using only training data X_train, y_train
cv_scores = cross_val_score(nb, X_train, y_train, cv=5, scoring="accuracy")

print("5-fold cross-validation accuracies on TRAINING data:")
print(cv_scores)
print("Mean CV accuracy:", cv_scores.mean(), "\n")

# -----------------------------------------------------------
# 9. Test the model on TEST data – Confusion Matrix + Accuracy
# -----------------------------------------------------------

y_pred = nb.predict(X_test)

print("Confusion Matrix (TEST data):")
print(confusion_matrix(y_test, y_pred), "\n")

print("Classification Report (TEST data):")
print(classification_report(y_test, y_pred), "\n")

test_acc = accuracy_score(y_test, y_pred)
print("Test Accuracy:", test_acc, "\n")

# -----------------------------------------------------------
# 10. Classify 6 NEW comments (4 non-spam, 2 spam)
# -----------------------------------------------------------

new_comments = [
    # non-spam (ham)
    "I love this song so much, I've been replaying it all day!",
    "Katy Perry never disappoints, the visuals in this video are amazing.",
    "This brings back so many childhood memories, thank you for uploading.",
    "Her voice is so unique, I got chills listening to this live performance.",
    # spam
    "Win a FREE iPhone now!!! Click this link and claim your prize today!",
    "Make $$$ working from home, visit my channel and subscribe!!!"
]

# Preprocess using the same cleaning function
new_clean = [clean_text(c) for c in new_comments]

# Transform using the same vectorizer + tfidf
new_counts = vectorizer.transform(new_clean)
new_tfidf = tfidf.transform(new_counts)

new_pred = nb.predict(new_tfidf)

print("New comments classification:")
for comment, label in zip(new_comments, new_pred):
    label_name = "SPAM" if label == 1 else "NOT SPAM"
    print(f"[{label_name}] {comment}")
