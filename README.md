# Spam Detection ML Pipeline

This project is a complete machine learning pipeline that classifies SMS messages as spam or legitimate (ham). I built it from scratch to understand how text classification works end-to-end — from raw data all the way to a deployed API.

The dataset used is the SMS Spam Collection from the UCI Machine Learning Repository. It contains about 5,500 real SMS messages, each labeled as either "spam" or "ham".


## What the project does

The pipeline takes in raw text messages and runs them through several stages:

1. **Text preprocessing** — each message is lowercased, stripped of punctuation and numbers, filtered for stopwords, and stemmed down to root words using Porter Stemmer.

2. **Feature extraction** — the cleaned text is converted into numerical vectors using TF-IDF (Term Frequency-Inverse Document Frequency), which captures how important each word is relative to the full dataset.

3. **Model training** — three different classifiers are trained and compared:
   - Multinomial Naive Bayes (fast, good baseline for text)
   - Logistic Regression (interpretable, strong performance)
   - Support Vector Machine with linear kernel (good at high-dimensional data)

4. **Evaluation** — each model is tested on a held-out 20% test set. The pipeline generates accuracy scores, precision/recall/F1 reports, confusion matrix heatmaps, and a comparison bar chart.

5. **Prediction** — trained models can classify new messages interactively from the command line.

6. **REST API** — a FastAPI service that accepts messages via HTTP and returns predictions with confidence scores.


## Project structure

```
spam_detection/
├── data/
│   └── spam.csv              # SMS Spam Collection dataset (TSV format)
├── models/
│   ├── spam_model_nb.pkl     # Saved Naive Bayes model
│   ├── spam_model_lr.pkl     # Saved Logistic Regression model
│   ├── spam_model_svm.pkl    # Saved SVM model
│   ├── confusion_matrix_*.png
│   └── model_comparison.png
├── src/
│   ├── preprocess.py         # Data loading and text cleaning
│   ├── train.py              # Model training and saving
│   ├── evaluate.py           # Metrics, confusion matrix, model comparison
│   ├── predict.py            # Interactive command-line predictor
│   └── spam_detection_service.py  # FastAPI REST API
├── notebooks/
├── main.py                   # Runs the full pipeline automatically
├── requirements.txt
└── README.md
```


## How to set it up

Make sure you have Python 3.10+ installed.

```bash
git clone <repo-url>
cd spam_detection
pip install -r requirements.txt
```

The dataset is already in `data/spam.csv`. If it's missing, download the SMS Spam Collection and place it there as a tab-separated file with two columns (label and message, no header).


## How to run the full pipeline

```bash
python3 main.py
```

This runs everything in sequence — loads the data, cleans it, trains all three models, evaluates them, and runs some sample predictions. The whole thing takes about 10-15 seconds.


## How to use the API

Start the server:

```bash
cd src
uvicorn spam_detection_service:app --reload --port 8000
```

Then send a POST request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "You won a free prize! Call now to claim!"}'
```

Response:
```json
{
  "text": "You won a free prize! Call now to claim!",
  "prediction": "spam",
  "confidence": 0.9987
}
```

You can also send multiple messages at once to `/predict/batch`, or open `http://localhost:8000/docs` for an interactive testing interface.


## How preprocessing works

Raw text goes through these transformations:

- `"FREE entry to win £1000!!! Text NOW"` 
- → lowercase: `"free entry to win £1000!!! text now"`
- → remove non-letters: `"free entry to win  text now"`
- → remove stopwords: `"free entry win text"`
- → stemming: `"free entri win text"`

This reduces noise and helps the model focus on the words that actually distinguish spam from ham.


## Results

All three models perform well on this dataset. Typical results:

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|-------|----------|---------------|-------------|---------|
| Naive Bayes | ~97% | ~99% | ~87% | ~93% |
| Logistic Regression | ~97% | ~97% | ~91% | ~94% |
| SVM | ~98% | ~98% | ~92% | ~95% |

SVM edges out the others slightly, but all three are production-viable for this task. Naive Bayes is the fastest to train and still very accurate.


## Things I learned

- TF-IDF works surprisingly well for spam detection — you don't necessarily need deep learning for this kind of task.
- Class imbalance matters. The dataset is about 87% ham and 13% spam, so stratified splitting is important to avoid biased evaluation.
- Stemming helps reduce the vocabulary size significantly, which improves both training speed and generalization.
- sklearn's Pipeline object keeps the vectorizer and model together, which makes saving and loading much cleaner.


## Possible improvements

- Add n-gram features (bigrams/trigrams) to capture phrases like "call now" or "free prize"
- Try hyperparameter tuning with GridSearchCV
- Add cross-validation for more robust evaluation
- Deploy with Docker for easier portability
- Add logging and monitoring for the API in production