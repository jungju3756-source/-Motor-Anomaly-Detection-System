import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

from feature_extraction import extract_features

MODEL_PATH = "model.pkl"
SCALER_PATH = "scaler.pkl"

BASE_DIR = "training-data"
CLASSES = ["normal", "fault1", "fault2", "fault3"]
NORMAL_TRAIN_RATIO = 0.8
RANDOM_STATE = 42


def load_all_features():
    records = []
    for cls in CLASSES:
        cls_dir = os.path.join(BASE_DIR, cls)
        if not os.path.exists(cls_dir):
            print(f"[Warning] {cls_dir} not found, skipping.")
            continue
        files = sorted(f for f in os.listdir(cls_dir) if f.endswith(".csv"))
        print(f"  {cls}: loading {len(files)} files...")
        for f in files:
            try:
                feat = extract_features(os.path.join(cls_dir, f))
                feat["class"] = cls
                feat["label"] = 0 if cls == "normal" else 1
                records.append(feat)
            except Exception as e:
                print(f"    Error ({f}): {e}")
    return pd.DataFrame(records)


def main():
    print("=== Feature Extraction ===")
    df = load_all_features()
    counts = df["class"].value_counts().to_dict()
    print(f"Total {len(df)} samples  |  {counts}\n")

    feature_cols = [c for c in df.columns if c not in ("class", "label")]

    # Split normal data into train/test
    normal_df = df[df["class"] == "normal"].sample(frac=1, random_state=RANDOM_STATE)
    n_train = int(len(normal_df) * NORMAL_TRAIN_RATIO)
    train_df = normal_df.iloc[:n_train]
    test_df = pd.concat([normal_df.iloc[n_train:], df[df["class"] != "normal"]])

    print(f"Train: {len(train_df)} normal samples")
    print(f"Test : {len(normal_df) - n_train} normal + {len(df[df['class'] != 'normal'])} fault\n")

    # Normalize
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols])
    X_test = scaler.transform(test_df[feature_cols])
    y_test = test_df["label"].values

    # Train Isolation Forest
    print("=== Training Isolation Forest ===")
    model = IsolationForest(n_estimators=200, contamination=0.05, random_state=RANDOM_STATE)
    model.fit(X_train)

    # Predict: -1(anomaly) -> 1(fault), 1(normal) -> 0(normal)
    y_pred = (model.predict(X_test) == -1).astype(int)

    # Overall performance
    print("\n=== Overall Performance ===")
    print(classification_report(y_test, y_pred, target_names=["normal", "fault"]))

    # Per-class detection rate
    print("=== Anomaly Detection Rate per Class ===")
    test_df = test_df.copy()
    test_df["pred_fault"] = y_pred
    cls_results = []
    for cls in CLASSES:
        sub = test_df[test_df["class"] == cls]
        if sub.empty:
            continue
        rate = sub["pred_fault"].sum() / len(sub) * 100
        marker = "(false positive - lower is better)" if cls == "normal" else "(detection rate - higher is better)"
        print(f"  {cls}: {sub['pred_fault'].sum()}/{len(sub)} = {rate:.1f}%  {marker}")
        cls_results.append({"class": cls, "rate": rate})

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", ax=axes[0],
                xticklabels=["Normal (pred)", "Fault (pred)"],
                yticklabels=["Normal (actual)", "Fault (actual)"],
                cmap="Blues")
    axes[0].set_title("Confusion Matrix")

    # Per-class detection rate bar chart
    rates_df = pd.DataFrame(cls_results)
    colors = ["steelblue" if c == "normal" else "tomato" for c in rates_df["class"]]
    axes[1].bar(rates_df["class"], rates_df["rate"], color=colors, alpha=0.8, edgecolor="white")
    axes[1].axhline(50, color="gray", linestyle="--", alpha=0.5, label="50% baseline")
    axes[1].set_ylabel("Anomaly Detection Rate (%)")
    axes[1].set_ylim(0, 110)
    axes[1].set_title("Anomaly Detection Rate per Class\n(normal=lower is better, fault=higher is better)")
    for i, row in rates_df.iterrows():
        axes[1].text(i, row["rate"] + 1.5, f"{row['rate']:.1f}%", ha="center", fontsize=11)

    plt.tight_layout()
    plt.savefig("anomaly_detection_results.png", dpi=150)
    print("\nResult saved: anomaly_detection_results.png")

    # Save model and scaler
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Model saved: {MODEL_PATH}, {SCALER_PATH}")


if __name__ == "__main__":
    main()
