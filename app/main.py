
from joblib import load
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


app = FastAPI(title="Text Classification API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier = load('models/base_LogisticRegression.joblib')

class PredictionRequest(BaseModel):
    text: str

@app.post("/predict")
def predict(request:PredictionRequest):
    if not request.text.strip(): raise HTTPException(400,'Text cannot be empty')
    prediction    = classifier.predict([request.text])[0]
    probabilities = classifier.predict_proba([request.text])[0]
    confidence    = float(probabilities.max())
    labels = {0:"sadness",1:"joy",2:"love",3:"anger",4:"fear",5:"surprise"}


    return {
        "prediction": labels[prediction],
        "confidence": confidence

    }

# prediction    = classifier.predict(['mfoadlsj dfklja d fjldakl enjoy ldfja l'])[0]
# probabilities = classifier.predict_proba(['mfoadlsj dfklja d fjldakl enjoy ldfja l'])[0]
# confidence = float(probabilities.max())


# {0:"sadness",1:"joy",2:"love",3:"anger",4:"fear",5:"surprise"}

# print(prediction)