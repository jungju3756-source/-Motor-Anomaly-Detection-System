import sys
import joblib
import pandas as pd
from feature_extraction import extract_features

MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"


def predict(file_path):
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    features = extract_features(file_path)
    feature_cols = [k for k in features.keys()]
    X = pd.DataFrame([features])[feature_cols]
    X_scaled = scaler.transform(X)

    result = model.predict(X_scaled)[0]
    score = model.decision_function(X_scaled)[0]

    label = "NORMAL" if result == 1 else "FAULT"
    print(f"File  : {file_path}")
    print(f"Result: {label}")
    print(f"Score : {score:.4f}  (negative = more anomalous)")
    return label


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python predict.py <csv_file>")
        print("Example: uv run python predict.py training-data/normal/0000.csv")
        sys.exit(1)

    predict(sys.argv[1])
