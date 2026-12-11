import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# Load trained model
model = joblib.load("model.pkl")

# Load dataset
df = pd.read_csv("dataset/sample_fraud_data.csv")

# Filter relevant transaction types
df = df[df['type'].isin(['TRANSFER', 'CASH_OUT'])]

# One-hot encode transaction type
df = pd.get_dummies(df, columns=['type'], drop_first=False)

# Drop unnecessary columns
df = df.drop(['nameOrig', 'nameDest', 'isFlaggedFraud'], axis=1)

# ---------------------------
# Feature Engineering (same as training)
# ---------------------------
df["org_change"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
df["dest_change"] = df["newbalanceDest"] - df["oldbalanceDest"]
df["amount_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1)
df["is_sender_zero"] = (df["oldbalanceOrg"] == 0).astype(int)
df["is_full_credit"] = (df["dest_change"] == df["amount"]).astype(int)

# Split data
X = df.drop('isFraud', axis=1)
y = df['isFraud']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("Model Evaluation Results\n")
print("Classification Report:\n")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
