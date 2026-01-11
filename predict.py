import pickle
import numpy as np
import os

# ----------------- LOAD MODEL & SCALER -----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, 'model', 'health_prediction_model.pkl'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, 'model', 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

# ----------------- PREDICTION FUNCTION -----------------
def predict_individual(age, weight, bp, glucose, cholesterol, smoking, drinking, exercise, diet, family_diabetes):
    """
    Predict health risk with 10 features to match the Scaler.
    """
    # Convert 'Yes'/'No' to 1/0 for the 10th feature
    fam_hist = 1 if family_diabetes == "Yes" else 0

    # Feature array (MUST HAVE 10 ELEMENTS)
    # Order: [age, weight, bp, glucose, cholesterol, smoking, drinking, exercise, diet, fam_hist]
    features = np.array([[age, weight, bp, glucose, cholesterol, smoking, drinking, exercise, diet, fam_hist]])

    # Scale features (This will now work because it receives 10 inputs)
    features_scaled = scaler.transform(features)

    # Predict probability
    prob_high = model.predict_proba(features_scaled)[0][1]

    if prob_high >= 0.50:
        risk = "HIGH RISK ⚠️"
    elif prob_high >= 0.25:
        risk = "MEDIUM RISK ⚠️"
    else:
        risk = "LOW RISK ✅"

    return risk, round(prob_high * 100, 2)

# ----------------- EXAMPLE TEST -----------------
if __name__ == "__main__":
    # Ensure you pass 10 arguments now
    risk, prob = predict_individual(50, 80, 1, 1, 2, 0, 0, 1, 1, "Yes")
    print(f"Predicted Risk: {risk}, Probability: {prob}%")