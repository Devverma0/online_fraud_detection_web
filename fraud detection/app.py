from flask import Flask, render_template, request, jsonify
import numpy as np, os, joblib, json, pandas as pd

app = Flask(__name__)

# -----------------------------
# Load model and info
# -----------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')
model_data = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

model = model_data["model"] if model_data and "model" in model_data else None
model_features = model_data["features"] if model_data and "features" in model_data else []
threshold = model_data.get("threshold", 0.35) if model_data else 0.35  # more sensitive to fraud

# -----------------------------
# Rule-based fallback
# -----------------------------
def rule_flag(data):
    amount = float(data.get('amount', 0))
    old_org = float(data.get('oldbalanceOrg', 0))
    new_org = float(data.get('newbalanceOrig', 0))
    old_dest = float(data.get('oldbalanceDest', 0))
    new_dest = float(data.get('newbalanceDest', 0))
    flags = []
    if old_org == 0 and amount > 0:
        flags.append('Sender had zero balance but sent money')
    if (old_org - new_org) != amount and amount > 0:
        flags.append('Sender balance mismatch')
    if (new_dest - old_dest) == amount and (old_org - new_org) == 0 and old_org == 0:
        flags.append('Receiver credited full amount while sender unchanged')
    if amount > 5000:
        flags.append('Large transaction amount')
    return flags

# -----------------------------
# Routes
# -----------------------------
@app.route('/')
def home():
    return render_template('index.html', model_available=(model is not None))

@app.route('/sample')
def sample():
    sample = {
        'amount': 10000,
        'oldbalanceOrg': 0,
        'newbalanceOrig': 0,
        'oldbalanceDest': 0,
        'newbalanceDest': 10000,
        'type': 'TRANSFER'
    }
    return render_template('index.html', sample=sample, model_available=(model is not None))

@app.route('/predict', methods=['POST'])
def predict():
    data = {
        'amount': request.form.get('amount', 0),
        'oldbalanceOrg': request.form.get('oldbalanceOrg', 0),
        'newbalanceOrig': request.form.get('newbalanceOrig', 0),
        'oldbalanceDest': request.form.get('oldbalanceDest', 0),
        'newbalanceDest': request.form.get('newbalanceDest', 0),
        'type': request.form.get('type', 'TRANSFER')
    }

    try:
        amount = float(data['amount'])
        old_org = float(data['oldbalanceOrg'])
        new_org = float(data['newbalanceOrig'])
        old_dest = float(data['oldbalanceDest'])
        new_dest = float(data['newbalanceDest'])
    except ValueError:
        return render_template('index.html', error='Please enter valid numeric values', model_available=(model is not None))

    # Encode type
    type_cash_out = 1 if data['type'] == 'CASH_OUT' else 0
    type_transfer = 1 if data['type'] == 'TRANSFER' else 0

    # Feature Engineering
    org_change = old_org - new_org
    dest_change = new_dest - old_dest
    amount_ratio = amount / (old_org + 1)
    is_sender_zero = int(old_org == 0)
    is_full_credit = int(dest_change == amount)

    if model is None:
        flags = rule_flag(data)
        flagged = len(flags) > 0
        result = 'Fraudulent' if flagged else 'Legitimate'
        return render_template('index.html', result=result, flags=flags, model_available=False)

    # ✅ Ensure input columns match training
    input_dict = {
        'step': 1,
        'amount': amount,
        'oldbalanceOrg': old_org,
        'newbalanceOrig': new_org,
        'oldbalanceDest': old_dest,
        'newbalanceDest': new_dest,
        'type_CASH_OUT': type_cash_out,
        'type_TRANSFER': type_transfer,
        'org_change': org_change,
        'dest_change': dest_change,
        'amount_ratio': amount_ratio,
        'is_sender_zero': is_sender_zero,
        'is_full_credit': is_full_credit
    }

    # Align input to model's feature order
    input_df = pd.DataFrame([[input_dict.get(col, 0) for col in model_features]], columns=model_features)

    # Predict
    prob = model.predict_proba(input_df)[0][1]
    pred = int(prob >= threshold)

    result = '🚨 Fraudulent Transaction' if pred == 1 else '✅ Legitimate Transaction'
    flags = rule_flag(data)

    return render_template('index.html', result=result, probability=round(prob, 3), flags=flags, model_available=True)

# -----------------------------
# API Endpoint
# -----------------------------
@app.route('/api/predict', methods=['POST'])
def api_predict():
    if not model:
        return jsonify({'error': 'Model not available'}), 400

    payload = request.json or {}
    try:
        amount = float(payload.get('amount', 0))
        old_org = float(payload.get('oldbalanceOrg', 0))
        new_org = float(payload.get('newbalanceOrig', 0))
        old_dest = float(payload.get('oldbalanceDest', 0))
        new_dest = float(payload.get('newbalanceDest', 0))
        t = payload.get('type', 'TRANSFER')
    except Exception:
        return jsonify({'error': 'Invalid payload'}), 400

    type_cash_out = 1 if t == 'CASH_OUT' else 0
    type_transfer = 1 if t == 'TRANSFER' else 0
    org_change = old_org - new_org
    dest_change = new_dest - old_dest
    amount_ratio = amount / (old_org + 1)
    is_sender_zero = int(old_org == 0)
    is_full_credit = int(dest_change == amount)

    input_dict = {
        'step': 1,
        'amount': amount,
        'oldbalanceOrg': old_org,
        'newbalanceOrig': new_org,
        'oldbalanceDest': old_dest,
        'newbalanceDest': new_dest,
        'type_CASH_OUT': type_cash_out,
        'type_TRANSFER': type_transfer,
        'org_change': org_change,
        'dest_change': dest_change,
        'amount_ratio': amount_ratio,
        'is_sender_zero': is_sender_zero,
        'is_full_credit': is_full_credit
    }

    input_df = pd.DataFrame([[input_dict.get(col, 0) for col in model_features]], columns=model_features)

    prob = model.predict_proba(input_df)[0][1]
    pred = int(prob >= threshold)
    flags = rule_flag(payload)

    return jsonify({'prediction': pred, 'probability': round(float(prob), 3), 'flags': flags})


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0')
