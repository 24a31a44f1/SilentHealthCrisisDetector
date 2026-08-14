import pickle, numpy as np, os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, 'model', 'health_prediction_model.pkl'), 'rb') as f:
    model = pickle.load(f)
with open(os.path.join(BASE_DIR, 'model', 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

def convert_bp(val):
    try:
        num = float(val)
        return int(num) if num <= 2 else (0 if num < 120 else (1 if num < 130 else 2))
    except:
        return 1 if "elevat" in str(val).lower() else (2 if "high" in str(val).lower() else 0)

def convert_glucose(val):
    try:
        num = float(val)
        return int(num) if num <= 1 else (0 if num < 100 else 1)
    except:
        return 1 if any(x in str(val).lower() for x in ["high", "diabet"]) else 0

def convert_cholesterol(val):
    try:
        num = float(val)
        return int(num) if num <= 2 else (0 if num < 200 else (1 if num < 240 else 2))
    except:
        return 1 if "border" in str(val).lower() else (2 if "high" in str(val).lower() else 0)

def convert_binary(val):
    return 1 if str(val).strip().lower() in ["1", "yes", "y", "true", "regularly (30m+ daily)", "healthy / balanced"] else 0

def predict_individual(age, weight, bp, glucose, cholesterol, smoking, drinking, exercise, diet, family_diabetes):
    features = np.array([[
        float(age), float(weight),
        convert_bp(bp), convert_glucose(glucose), convert_cholesterol(cholesterol),
        convert_binary(smoking), convert_binary(drinking), convert_binary(exercise), convert_binary(diet),
        convert_binary(family_diabetes)
    ]])
    prob_high = model.predict_proba(scaler.transform(features))[0][1]
    risk = "HIGH RISK ⚠️" if prob_high >= 0.75 else ("MEDIUM RISK ⚠️" if prob_high >= 0.45 else "LOW RISK ✅")
    return risk, round(prob_high * 100, 2)