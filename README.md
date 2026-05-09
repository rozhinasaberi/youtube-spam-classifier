# YouTube Spam Classifier

A natural language processing project that classifies YouTube comments as **spam** or **not spam** using text preprocessing and machine learning.

## What This Project Is About

This project analyzes comment text from YouTube and builds a classifier that can distinguish spam from legitimate comments. It focuses on the full basic NLP pipeline: text cleaning, feature extraction, model training, and evaluation.

This is an **AI / machine learning NLP project** built as a Python script rather than a deployed web app.

## Approach

The project uses:

- text cleaning with regular expressions
- stopword removal
- stemming with NLTK
- Bag-of-Words features with `CountVectorizer`
- TF-IDF transformation
- `MultinomialNB` for classification

## Evaluation Included

The script includes:

- dataset inspection
- class distribution checks
- 5-fold cross-validation
- confusion matrix
- accuracy score
- classification report
- predictions on sample new comments

## Dataset

- `Youtube02-KatyPerry.csv`

## Tech Stack

- Python
- pandas
- NumPy
- NLTK
- scikit-learn

## Main Files

- `YoutubeSpamClassifier/YoutubeSpamClassifier.py` - main NLP pipeline
- `YoutubeSpamClassifier/Youtube02-KatyPerry.csv` - dataset used by the script
- `NLP Project Report (1).pdf` - project report
- `YouTube Spam Detection Using Bag-of-Words and Naive Bayes.pptx` - presentation

## Run Locally

```bash
cd YoutubeSpamClassifier
python YoutubeSpamClassifier.py
```

If NLTK stopwords are not installed yet, the script will download them automatically.
