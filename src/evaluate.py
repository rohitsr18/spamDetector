import sys
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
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
                xticklabels=['ham', 'spam'], yticklabels=['ham','spam'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix -{model_type.upper()}')
    plt.tight_layout()
    plt.savefig(f'../models/confusion_matrix_{model_type}.png')
    plt.close()
    print(f"Confusion matrix saved to ../models/confusion_matrix_{model_type}.png")

def compare_models():
    df = load_data('../data/spam.csv')
    df = preprocess_data(df)
    
    X=df['cleaned']
    y= df['label']

    _, X_test, _,y_test =train_test_split(
        X,y,test_size=0.2,random_state=42,stratify=y
    )
    models=['nb','lr','svn']
    results ={}

    for model_type in models:
        try:
            pipeline = joblib.load(f'../models/spam_model_{model_type}.pkl')
            y_pred= pipeline.predict(X_test)
            report= classification_report(y_test,y_pred,target_names=['ham', 'spam'], output_dict=True)
            results[model_type]={
                'accuracy': report['accuracy'],
                'precision': report['spam']['precision'],
                'recall': report['spam']['recall'],
                'f1': report['spam']['f1-score']
            }
        except FileNotFoundError:
            print(f"Model {model_type} not found. Skipping.")

    #Bar chart comparison
    metrics = ['accuracy', 'precision', 'recall','f1']
    x= np.arange(len(metrics))
    width=0.25

    plt.figure(figsize=(10,5))
    for i,(name,scores) in enumerate(results.items()):
        values= [scores[m] for m in metrics]
        plt.bar(x + i * width, values, width,label=name.upper())
    
    plt.xlabel('Metrics')
    plt.ylabel('Scores')
    plt.title('Model Comparison')
    plt.xticks(x+width, [m.capitalize() for m in metrics])
    plt.ylim(0.8,1.0)
    plt.legend()
    plt.tight_layout()
    plt.savefig('../models/model_comparison.png')
    plt.close()
    print("Comparison Chart saved to ../models/model_comparison.png")

if __name__ == '__main__':
    model_type= sys.argv[1] if len(sys.argv)>1. else 'nb'

    if model_type=='all':
        for m in ['nb','lr','svm']:
            evaluate_model(m)
            print("="*50)
        compare_models()
    else:
        evaluate_model(model_type)
