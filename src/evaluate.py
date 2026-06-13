import sys
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, prcision_recall_curve
) 
from preprocess import load_data, preprocess_data

def evaluate_model(model_type='nb'):
    df =load_data('../data/spam.csv')
    df = preprocess_data(df)

    X=df['cleaned']
    y = df['label']

    _, X_test,_, y_test = train_test_split(
        X,y, test_size=0.2, random_state=42, stratify=y
    )
    model_path = f'../models/spam_model_{model_type}.pkl'
    pipeline = joblib.load(model_path)
    y_pred = pipeline.predict(X_test)

    print(f"Model: {model_type}")
    print(classification_report(y_test,y_pred,target_names=['ham',"spam"]))

    #Confusion Matrix
    cm= confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,4))
    sns.heatmap(cm, annot=True,fmt='d', cmap='Blues',
                xtickables=['ham', 'spam'], ytickables=['ham','spam'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix -{model_type.upper()}')
    plt.tight_layout()
    plt.savefig(f'../models/confusion_matrix_{model_type}.png')
    plt.close()
    print(f"Confusion matrix saved to ../models/confusion_matrix_{model_type}.png")


