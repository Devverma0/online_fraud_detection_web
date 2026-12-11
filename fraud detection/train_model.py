import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib

print("\n🚀 Training Fraud Detection Model...\n")

# Step 1: Load Data
df = pd.read_csv("dataset/sample_fraud_data.csv")

# Keep only relevant transaction types
df = df[df['type'].isin(['TRANSFER', 'CASH_OUT'])]

# One-hot encode transaction type
df = pd.get_dummies(df, columns=['type'], drop_first=False)

# Drop unused columns
df = df.drop(['isFlaggedFraud'], axis=1, errors='ignore')

# Step 2: Feature Engineering
df["org_change"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
df["dest_change"] = df["newbalanceDest"] - df["oldbalanceDest"]
df["amount_ratio"] = df["amount"] / (df["oldbalanceOrg"] + 1)
df["is_sender_zero"] = (df["oldbalanceOrg"] == 0).astype(int)
df["is_full_credit"] = (df["dest_change"] == df["amount"]).astype(int)

# Step 3: Define X and y
X = df.drop('isFraud', axis=1)
y = df['isFraud']

# Step 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Step 5: Handle imbalance
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X_train, y_train)

# Step 6: Train Model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    class_weight='balanced',
    random_state=42
)
model.fit(X_res, y_res)

# Step 7: Save Model + Feature Columns
joblib.dump({"model": model, "features": list(X.columns)}, "model.pkl")

# Step 8: Evaluate Model
print("\n✅ Model trained and saved as model.pkl\n")
print("Classification Report:\n", classification_report(y_test, model.predict(X_test)))
print("Confusion Matrix:\n", confusion_matrix(y_test, model.predict(X_test)))
