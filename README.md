# YouTube Spam Classifier

A natural language processing project that classifies YouTube comments as **spam** or **not spam** using text preprocessing and machine learning.

## What This Project Is About

This project analyzes comment text from YouTube and builds a classifier that can distinguish spam from legitimate comments. It focuses on the full basic NLP pipeline: text cleaning, feature extraction, model training, and evaluation.

This is an **AI / machine learning NLP project** built as a Python script rather than a deployed web app.

The repository now also includes a **Streamlit app** entrypoint in `app.py` so the classifier can be deployed interactively.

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

- `app.py` - Streamlit app for interactive spam classification
- `requirements.txt` - deployment dependencies
- `YoutubeSpamClassifier/YoutubeSpamClassifier.py` - main NLP pipeline
- `YoutubeSpamClassifier/Youtube02-KatyPerry.csv` - dataset used by the script
- `NLP Project Report (1).pdf` - project report
- `YouTube Spam Detection Using Bag-of-Words and Naive Bayes.pptx` - presentation

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

If you want to run the original script version instead, you can still use:

```bash
cd YoutubeSpamClassifier
python YoutubeSpamClassifier.py
```
