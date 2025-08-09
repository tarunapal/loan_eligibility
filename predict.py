# loan_eligibility/predict.py
from pathlib import Path
import joblib
import pandas as pd

def load_model():
    model_path = Path(__file__).resolve().parent / "loan_model.joblib"
    return joblib.load(model_path)

def predict_loan(record: dict):
    """record is a dict with the same feature names (except Loan_status)"""
    model = load_model()
    df = pd.DataFrame([record])
    pred = model.predict(df)[0]
    return "Y" if pred == 1 else "N"

if __name__ == "__main__":
    # quick manual test
    sample = {
        "loan_ID": "LN0021",
        "gender": "Male",
        "Married": "Y",
        "Dependents": 1,
        "Education": "Graduate",
        "Self_Employed": "N",
        "ApplicantIncome": 5000,
        "CoapplicantIncome": 2000,
        "LoanAmount": 150,
        "Loan_Amount_Term": 360,
        "Credit_History": "Y",
        "Property_Area": "Urban"
    }
    print(predict_loan(sample))
