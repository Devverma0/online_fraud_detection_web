import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, classification_report, confusion_matrix
import json
import matplotlib.pyplot as plt

# -----------------------------
# Load model and test data
# -----------------------------
print("\n🔍 Loading trained model and dataset...")

model_data = joblib.load("model.pkl")
model = model_data["model"] if isinstance(model_data, dict) else model_data
features = model_data.get("features", None) if isinstance(model_data, dict) else None

df = pd.read_csv("dataset/sample_fraud_data.csv")
df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]

# Handle type encoding
df = pd.get_dummies(df, columns=["type"], drop_first=False)

# Drop columns safely
drop_cols = ['nameOrig', 'nameDest', 'isFlaggedFraud']
for col in drop_cols:
    if col in df.columns:
        df = df.drop(col, axis=1)

# -----------------------------
# Feature Engineering
# -----------------------------
df["org_change"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
df["dest_change"] = df["newbalanceDest"] - df["oldbalanceDest"]
df["amount_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1)
df["is_sender_zero"] = (df["oldbalanceOrg"] == 0).astype(int)
df["is_full_credit"] = (df["dest_change"] == df["amount"]).astype(int)

# Separate target
if "isFraud" not in df.columns:
    raise ValueError("❌ 'isFraud' column not found in dataset!")

X = df.drop("isFraud", axis=1)
y = df["isFraud"]

if features:
    missing_feats = [f for f in features if f not in X.columns]
    if missing_feats:
        print(f"⚠️ Missing features in dataset: {missing_feats}")
    X = X.reindex(columns=features, fill_value=0)

# -----------------------------
# Predict probabilities
# -----------------------------
y_scores = model.predict_proba(X)[:, 1]

precisions, recalls, thresholds = precision_recall_curve(y, y_scores)

# Compute F-beta (beta > 1 emphasizes recall)
beta = 2
f_beta = (1 + beta**2) * (precisions * recalls) / ((beta**2 * precisions) + recalls)
best_idx = np.argmax(f_beta)
best_threshold = thresholds[best_idx]

print("\n✅ Best threshold found:", round(best_threshold, 3))
print(f"Precision={precisions[best_idx]:.2f}, Recall={recalls[best_idx]:.2f}, F2={f_beta[best_idx]:.2f}")

# -----------------------------
# Save optimized threshold
# -----------------------------
info = {"threshold": float(best_threshold), "features": list(X.columns)}
with open("model_info.json", "w") as f:
    json.dump(info, f, indent=4)

# -----------------------------
# Evaluate Model
# -----------------------------
y_pred = (y_scores >= best_threshold).astype(int)
print("\nClassification Report:\n", classification_report(y, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y, y_pred))

# -----------------------------
# Visualize tradeoff
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(thresholds, recalls[:-1], label="Recall", color='g')
plt.plot(thresholds, precisions[:-1], label="Precision", color='b')
plt.axvline(best_threshold, color='r', linestyle='--', label=f"Best Threshold = {best_threshold:.3f}")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Precision vs Recall Tradeoff")
plt.legend()
plt.grid(True)
plt.show()
