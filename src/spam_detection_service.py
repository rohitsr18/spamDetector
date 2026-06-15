import os 
import joblib
import sys
from fastapi import FastAPI
from pydantic import BaseModel
from preprocess import preprocess_text

sys.path.insert(0,os.path.dirname(__file__))

app = FastAPI(title= "Spam Detector Service")

#load model at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'spam_model_nb.pkl')
pipeline= joblib.load(MODEL_PATH)

class Message(BaseModel):
    text:str

class Prediction(BaseModel):
    text:str
    prediction:str
    confidence: float

@app.get("/")
def root():
    return {"meassage": "Spam Detection Service is running."}

@app.post("/predict", response_model=Prediction)
def predict(message: Message):
    cleaned = preprocess_text(message.text)
    prediction = pipeline.predict([cleaned])[0]
    probability = pipeline.predict_proba([cleaned])[0]
    confidence = float(max(probability))
    label ="spam" if prediction== 1 else "ham"

    return Prediction(
        text=message.text,
        prediction=label,
        confidence=round(confidence,4)
    )

@app.post("/predict/batch")
def predict_batch(messages: list[Message]):
    results=[]
    for msg in messages:
        cleaned = preprocess_text(msg.text)
        prediction = pipeline.predict([cleaned])[0]
        probability = pipeline.predict_proba([cleaned])[0]
        confidence= float(max(probability))
        label = "spam" if prediction == 1 else "ham"

        results.append({
            "text":msg.text,
            "prediction": label,
            "confidence": round(confidence,4)
        })
    return results
