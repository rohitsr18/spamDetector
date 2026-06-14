import joblib

from preprocess import preprocess_text

def load_model(model_type='nb'):
    model_path = f'../models/spam_model_{model_type}.pkl'
    pipeline = joblib.load(model_path)
    return pipeline

def predict(text, model_type='nb'):
    pipeline = load_model(model_type)
    cleaned = preprocess_text(text)
    prediction = pipeline.predict([cleaned])[0]
    label = 'spam' if prediction == 1 else 'ham'
    return label

if __name__ =="__main__":
    print("Spam Detector-  Type a message (or 'exit to quit)")
    print("_"*50)

    while True:
        text = input("\n Enter messages: ")
        if text.lower()=='exit':
            break
        result = predict(text)
        print(f"Prediction: {result.upper()}")
