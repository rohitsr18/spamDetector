import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score 
from preprocess import load_data, preprocess_data

def build_pipeline(model_type='nb'):
    if model_type=='nb':
        model= MultinomialNB()
    elif model_type=='lr':
        model= LogisticRegression(max_iter=1000)
    elif model_type=='svm':
        model= SVC(kernel='linear')
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000)),
        ('clf', model)
    ])
    return pipeline

def train_model(model_type='nb'):
    df = load_data('../data/spam.csv')
    df = preprocess_data(df)

    X=df['cleaned']
    y=df['label']

    X_train,X_test,y_train, y_test= train_test_split(
        X,y,test_size=0.2,random_state=42,stratify=y
    )

    pipeline= build_pipeline(model_type)
    pipeline.fit(X_train,y_train)

    y_pred= pipeline.predict(X_test)
    print(f"Model: {model_type}")
    print(f"Accuracy: {accuracy_score(y_test,y_pred):.4f}")
    print(classification_report(y_test,y_pred, target_names=['ham', 'spam']))

    joblib.dump(pipeline, f'../models/spam_model_{model_type}.pkl')
    print(f"Model saved to ../models/spam_model_{model_type}.pkl")
    return pipeline

if __name__ =="__main__":
    for model in ['nb', 'lr', 'svm']:
        train_model(model)
    

