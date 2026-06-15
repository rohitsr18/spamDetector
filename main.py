import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__),'src'))
os.chdir(os.path.join(os.path.dirname(__file__),'src'))

from preprocess import load_data, preprocess_data
from train import train_model
from evaluate import evaluate_model, compare_models
from predict import predict

def run_pipeline():
    # Step 1: Preprocess
    print("=" * 50)
    print("STEP 1: DATA LOADING & PREPROCESSING")
    print("=" * 50)
    df = load_data('../data/spam.csv')
    df = preprocess_data(df)
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"Class distribution:\n{df['label'].value_counts()}\n")

    # Step 2: Train all models
    print("=" * 50)
    print("STEP 2: TRAINING MODELS")
    print("=" * 50)
    for model_type in ['nb', 'lr', 'svm']:
        print(f"\n--- Training {model_type.upper()} ---")
        train_model(model_type)

    # Step 3: Evaluate all models
    print("\n" + "=" * 50)
    print("STEP 3: EVALUATING MODELS")
    print("=" * 50)
    for model_type in ['nb', 'lr', 'svm']:
        print(f"\n--- Evaluating {model_type.upper()} ---")
        evaluate_model(model_type)
    compare_models()

    # Step 4: Demo predictions
    print("\n" + "=" * 50)
    print("STEP 4: SAMPLE PREDICTIONS")
    print("=" * 50)
    test_messages = [
        "Hey, are you free for lunch tomorrow?",
        "Congratulations! You won a free iPhone. Click here to claim!",
        "Can we reschedule the meeting to 3pm?",
        "URGENT: Your account has been compromised. Call 0800-123-456 now!",
        "I'll be home late tonight, don't wait up.",
    ]
    for msg in test_messages:
        result = predict(msg)
        print(f"  [{result.upper():4s}] {msg}")

    print("\n" + "=" * 50)
    print("PIPELINE COMPLETE")
    print("=" * 50)


if __name__ == '__main__':
    run_pipeline()