# loan_eligibility/train.py
from pathlib import Path
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from .preprocess import load_and_preprocess_data

def train_and_save(csv_path="data/loan_data.csv", output_path=None):
    X_train, X_test, y_train, y_test, preprocessor = load_and_preprocess_data(csv_path)

    model = LogisticRegression(max_iter=1000)
    clf = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.2f}")

    if output_path is None:
        output_path = Path(__file__).resolve().parent / "loan_model.joblib"

    joblib.dump(clf, output_path)
    print(f"✅ Model saved as {output_path}")

if __name__ == "__main__":
    train_and_save()
