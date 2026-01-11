from flask import Flask, render_template, request, redirect, url_for, flash
import pickle
import numpy as np
import os
import sqlite3
import pandas as pd

app = Flask(__name__)
app.secret_key = "hospital_secret_key" # Required for flashing messages

# ================= CONFIG & ASSET LOADING =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "health_prediction_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")

def load_ml_assets():
    """Loads the trained model and scaler files."""
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)
        return model, scaler
    except Exception as e:
        print(f"CRITICAL ERROR: Could not load assets. {e}")
        return None, None

model, scaler = load_ml_assets()

# ================= DATABASE SETUP =================
def init_db():
    conn = sqlite3.connect('healthcare.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            age REAL,
            weight REAL,
            risk_level TEXT,
            probability REAL,
            feeling TEXT,
            family_history TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# ================= MAPPINGS =================
bp_map = {"Normal": 0, "Elevated": 1, "High": 2}
glucose_map = {"Normal": 0, "High": 1}
cholesterol_map = {"Normal": 0, "Borderline": 1, "High": 2}
yes_no_map = {"No": 0, "Yes": 1}
exercise_map = {"Rarely": 0, "Regularly (30m+ daily)": 1}
diet_map = {"Poor": 0, "Healthy / Balanced": 1}

# ================= RECOMMENDATIONS =================
def get_recommendations(risk_text):
    if "HIGH" in risk_text:
        return [
            "Consult a medical professional immediately.",
            "Strictly monitor blood pressure and glucose levels.",
            "Eliminate processed sugars and high-sodium foods."
        ]
    elif "MEDIUM" in risk_text:
        return [
            "Increase physical activity to 150 minutes per week.",
            "Incorporate more fiber and whole grains into your diet.",
            "Schedule a follow-up health screening in 6 months."
        ]
    else:
        return [
            "Maintain your current healthy habits.",
            "Stay hydrated and keep a balanced diet.",
            "Continue annual routine health checkups."
        ]

# ================= ROUTES =================

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        if model is None or scaler is None:
            return "Server Error: Model or Scaler not loaded. Run train.py first."
            
        try:
            # 1. Capture Form Data
            age = float(request.form["age"])
            weight = float(request.form["weight"])
            bp = bp_map[request.form["bp"]]
            glucose = glucose_map[request.form["glucose"]]
            cholesterol = cholesterol_map.get(request.form.get("cholesterol", "Normal"), 0)
            smoking = yes_no_map[request.form["smoking"]]
            drinking = yes_no_map[request.form["drinking"]]
            exercise = exercise_map[request.form["exercise"]]
            diet = diet_map[request.form["diet"]]
            
            family_history_val = request.form.get("family_diabetes", "No")
            family_history_numeric = yes_no_map[family_history_val]
            user_feeling = request.form.get("user_feeling", "No description provided.")

            # 2. Predict
            feature_values = [age, weight, bp, glucose, cholesterol, smoking, drinking, exercise, diet, family_history_numeric]
            features_scaled = scaler.transform(np.array([feature_values]))
            probability_high = model.predict_proba(features_scaled)[0][1]

            if probability_high >= 0.75:
                risk, color = "HIGH RISK ⚠️", "risk-high"
            elif probability_high >= 0.45:
                risk, color = "MEDIUM RISK ⚠️", "risk-medium"
            else:
                risk, color = "LOW RISK ✅", "risk-low"

            # 3. SAVE TO DATABASE
            conn = sqlite3.connect('healthcare.db')
            cursor = conn.cursor()
            cursor.execute('''INSERT INTO patients (age, weight, risk_level, probability, feeling, family_history)
                              VALUES (?, ?, ?, ?, ?, ?)''', 
                           (age, weight, risk, round(probability_high * 100, 2), user_feeling, family_history_val))
            conn.commit()
            conn.close()

            # REDIRECT TO RESULT PAGE (Even when coming from Dashboard)
            return render_template("result.html", 
                                   prediction_text=risk, 
                                   probability=round(probability_high * 100, 2), 
                                   color_class=color, 
                                   recommendations=get_recommendations(risk),
                                   user_feeling=user_feeling, 
                                   family_history=family_history_val)

        except Exception as e:
            return f"Prediction Error: {e}."

    return render_template("index.html")

# ---------------- HOSPITAL DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    """Fetches all persistent records for the hospital view."""
    conn = sqlite3.connect('healthcare.db')
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients ORDER BY timestamp DESC")
    patients = cursor.fetchall()
    conn.close()
    return render_template("dashboard.html", patients=patients)

# ---------------- DELETE RECORD FEATURE ----------------
@app.route("/delete/<int:patient_id>", methods=["POST"])
def delete_record(patient_id):
    """Deletes a patient record that is incorrect."""
    try:
        conn = sqlite3.connect('healthcare.db')
        cursor = conn.cursor()
        cursor.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
        conn.commit()
        conn.close()
        flash("Record deleted successfully.")
    except Exception as e:
        flash(f"Error: {e}")
    return redirect(url_for('dashboard'))

@app.route("/upload", methods=["POST"])
def upload():
    """Processes CSV files using the 10-feature model logic."""
    file = request.files.get('file')
    if not file or not file.filename.endswith('.csv'):
        flash("Please upload a valid CSV file.")
        return redirect(url_for('dashboard'))
    
    try:
        df = pd.read_csv(file)
        for _, row in df.iterrows():
            features = [
                row['age'], row['weight'], bp_map[row['bp']], glucose_map[row['glucose']], 
                cholesterol_map.get(row.get('cholesterol', 'Normal'), 0), 
                yes_no_map[row['smoking']], yes_no_map[row['drinking']], 
                exercise_map.get(row.get('exercise', 'Rarely'), 0), 
                diet_map.get(row.get('diet', 'Poor'), 0), 
                yes_no_map[row['family_diabetes']]
            ]
            
            scaled = scaler.transform([features])
            prob = model.predict_proba(scaled)[0][1]
            risk = "HIGH" if prob >= 0.75 else "MEDIUM" if prob >= 0.45 else "LOW"
            
            conn = sqlite3.connect('healthcare.db')
            cursor = conn.cursor()
            cursor.execute('''INSERT INTO patients (age, weight, risk_level, probability, feeling, family_history)
                              VALUES (?, ?, ?, ?, ?, ?)''', 
                           (row['age'], row['weight'], risk, round(prob*100, 2), "Batch Processed", row['family_diabetes']))
            conn.commit()
            conn.close()
            
        flash("Batch processing completed successfully!")
        return redirect(url_for('dashboard'))
    except Exception as e:
        return f"Processing Error: {e}. Check CSV column names."

# ---------------- AUTH ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST": return redirect(url_for("dashboard"))
    return render_template("login.html")

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST": return redirect(url_for("login"))
    return render_template("signup.html")

if __name__ == "__main__":
    app.run(debug=True)