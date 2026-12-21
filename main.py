from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib
from contextlib import asynccontextmanager
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from typing import Literal

ml_model = {} #{"model":"credit_risk_model.pkl"}
BASE_DIR = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_model['model'] = joblib.load(BASE_DIR / 'credit_risk_model.pkl')
    threshold = float(joblib.load(BASE_DIR / 'best_threshold.pkl'))
    if not 0 <= threshold <= 1:
        raise ValueError("The saved classification threshold must be between 0 and 1.")
    ml_model['threshold'] = threshold

    yield

    ml_model.clear()

app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


#The only columns that user will see and provide inputs.
class LoanApplication(BaseModel): #Pydantic Model (Validation)
    person_age: int = Field(ge=18, le=144)
    person_income: float = Field(ge=0)
    person_home_ownership: Literal["RENT", "MORTGAGE", "OWN", "OTHER"]
    person_emp_length: float = Field(ge=0, le=123)
    loan_intent: Literal["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(ge=0)
    loan_int_rate: float = Field(ge=0, le=40)
    loan_percent_income: float = Field(ge=0)
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(ge=0, le=60)



@app.post('/predict')
def predict(data : LoanApplication):
    input_df = pd.DataFrame([data.model_dump()])

    probability = float(ml_model['model'].predict_proba(input_df)[:, 1][0])
    threshold = float(ml_model["threshold"])

    prediction = int(probability >= threshold)

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": threshold,
        "Result": "High Risk" if prediction == 1 else "Low Risk"
    }

app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True), name="static")