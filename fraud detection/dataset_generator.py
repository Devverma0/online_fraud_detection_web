# dataset_generator.py
import pandas as pd
import numpy as np

print("\n🚀 Generating Realistic Online Payment Fraud Dataset...")

np.random.seed(42)
n = 1000  # total rows

# Transaction step (like hour or batch)
steps = np.random.randint(1, 744, n)

# Transaction types
types = np.random.choice(["TRANSFER", "CASH_OUT"], n, p=[0.5, 0.5])

# Random transaction amounts
amounts = np.round(np.random.uniform(100, 50000, n), 2)

# Generate realistic balances
oldbalanceOrg = np.round(np.random.uniform(0, 100000, n), 2)
newbalanceOrig = np.maximum(oldbalanceOrg - amounts, 0)

oldbalanceDest = np.round(np.random.uniform(0, 200000, n), 2)
newbalanceDest = oldbalanceDest + amounts

# Create fraud column logically
isFraud = np.zeros(n)

for i in range(n):
    # Case 1: Sender has zero balance but sends a large amount
    if oldbalanceOrg[i] == 0 and amounts[i] > 5000:
        isFraud[i] = 1
    # Case 2: Sender's balance mismatch (difference not equal to amount)
    elif abs((oldbalanceOrg[i] - newbalanceOrig[i]) - amounts[i]) > 10_000:
        isFraud[i] = 1
    # Case 3: Very high transaction with small sender balance
    elif amounts[i] > 0.8 * (oldbalanceOrg[i] + 1) and amounts[i] > 30_000:
        isFraud[i] = 1

# Small portion of flagged frauds (for realism)
isFlaggedFraud = np.random.choice([0, 1], n, p=[0.97, 0.03])

# Build DataFrame
df = pd.DataFrame({
    "step": steps,
    "type": types,
    "amount": amounts,
    "oldbalanceOrg": oldbalanceOrg,
    "newbalanceOrig": newbalanceOrig,
    "oldbalanceDest": oldbalanceDest,
    "newbalanceDest": newbalanceDest,
    "isFraud": isFraud.astype(int),
    "isFlaggedFraud": isFlaggedFraud.astype(int)
})

# Save dataset
output_path = "dataset/sample_fraud_data.csv"
df.to_csv(output_path, index=False)

# Summary
fraud_count = int(df["isFraud"].sum())
legit_count = n - fraud_count
fraud_ratio = round((fraud_count / n) * 100, 2)

print("\n✅ Dataset generated successfully!")
print(f"📊 Total records: {n}")
print(f"💰 Fraudulent transactions: {fraud_count} ({fraud_ratio}%)")
print(f"✅ Legitimate transactions: {legit_count}")
print(f"\n📁 Saved to: {output_path}")
print("\nExample rows:\n")
print(df.sample(5))
