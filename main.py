# api/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
from typing import Literal

app = FastAPI(title="Healthcare Billing API")

model = joblib.load("model.pkl")

class PatientInput(BaseModel):
    Age: int = Field(..., ge=0, le=120)
    Gender: Literal["Male", "Female"]
    Blood_Type: Literal["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"]
    Medical_Condition: Literal["Cancer", "Obesity", "Diabetes", "Asthma", "Hypertension", "Arthritis"]
    Insurance_Provider: Literal["Medicare", "Blue Cross", "UnitedHealthcare", "Aetna", "Cigna"]
    Room_Number: int = Field(..., ge=100, le=500)
    Admission_Type: Literal["Urgent", "Emergency", "Elective"]
    Medication: Literal["Paracetamol", "Ibuprofen", "Lipitor", "Penicillin", "Aspirin"]
    Test_Results: Literal["Normal", "Abnormal", "Inconclusive"]
    Length_of_Stay: int = Field(..., ge=1, le=365)

@app.get("/")
def home():
    return {"message": "API Ready", "docs": "/docs"}

@app.post("/predict")
def predict(patient: PatientInput):
    df = pd.DataFrame([patient.dict()])
    pred = model.predict(df)[0]
    return {"predicted_billing_amount": round(float(pred), 2)}