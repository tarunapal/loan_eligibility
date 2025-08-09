from flask import Flask, request, jsonify
import joblib
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
model = joblib.load("loan_eligibility/loan_model.joblib")

@app.route("/", methods=["GET"])
def home():
    return "✅ Loan Prediction API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        features = np.array([
            data["gender"],
            data["married"],
            data["dependents"],
            data["education"],
            data["self_employed"],
            data["applicant_income"],
            data["coapplicant_income"],
            data["loan_amount"],
            data["loan_amount_term"],
            data["credit_history"],
            data["property_area"]
        ]).reshape(1, -1)

        prediction = model.predict(features)[0]
        result = "Y" if prediction == 1 else "N"
        return jsonify({"loan_status": result})

    except Exception as e:
        return jsonify({"error": str(e)})

# This is the function we'll expose for running from the terminal
def run():
    app.run(host="0.0.0.0", port=5001, debug=True)

# Still allow running with `python app.py`
if __name__ == "__main__":
    run()
