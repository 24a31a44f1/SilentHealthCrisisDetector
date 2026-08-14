from flask import Flask, render_template, request, redirect, url_for, flash, session
import pickle
import numpy as np
import os
import sqlite3
import pandas as pd
from predict import predict_individual

# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)
app.secret_key = "hospital_secret_key_super_secret"

# Upload folder config for Patient Digi-Pocket Documents
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ============================================================
# CONFIG & ML ASSET LOADING
# ============================================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "health_prediction_model.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "model",
    "scaler.pkl"
)


def load_ml_assets():
    """Load trained ML model and scaler."""
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)

        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)

        print("ML model loaded successfully.")
        return model, scaler

    except Exception as e:
        print(f"CRITICAL ERROR: Could not load ML assets: {e}")
        return None, None


model, scaler = load_ml_assets()


# ============================================================
# DATABASE SETUP (PATIENTS, PROVIDERS & DIGI-HEALTH RECORDS)
# ============================================================

DATABASE = os.path.join(
    BASE_DIR,
    "healthcare.db"
)


def init_db():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    # 1. Hospital / Doctor Predictions Table
    cursor.execute(
        """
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
        """
    )

    # 2. Patient Credentials Table
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS patient_users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            email TEXT UNIQUE,
            password TEXT,
            blood_group TEXT,
            age INTEGER
        )
        """
    )

    # 3. Digi-Pocket Health Records Table (Hospital & Date-wise History)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS health_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_email TEXT,
            hospital_name TEXT,
            doctor_name TEXT,
            visit_date TEXT,
            diagnosis TEXT,
            risk_level TEXT,
            probability REAL,
            prescriptions TEXT,
            report_type TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    conn.commit()
    conn.close()


init_db()


# ============================================================
# RECOMMENDATIONS (ROLE-BASED: DOCTOR VS PATIENT)
# ============================================================

def get_recommendations(risk_text, is_doctor=False):
    if is_doctor:
        if "HIGH" in risk_text:
            return [
                "Immediate clinical intervention recommended; consider specialist referral.",
                "Initiate daily monitoring protocol for blood pressure and blood glucose.",
                "Advise strict dietary sodium and refined carbohydrate restrictions."
            ]
        elif "MEDIUM" in risk_text:
            return [
                "Recommend structured lifestyle modification (150 mins aerobic activity/week).",
                "Order follow-up lipid profile & HbA1c screening within 3 to 6 months.",
                "Provide dietary counseling for cardiometabolic risk reduction."
            ]
        else:
            return [
                "Patient profile displays low-risk biomarkers; maintain routine monitoring.",
                "Encourage continuation of current preventative lifestyle habits.",
                "Schedule standard annual wellness and laboratory assessment."
            ]
    else:
        if "HIGH" in risk_text:
            return [
                "Consult a certified medical professional for detailed evaluation.",
                "Strictly monitor your blood pressure and glucose levels at home.",
                "Eliminate processed sugars and high-sodium foods from your diet."
            ]
        elif "MEDIUM" in risk_text:
            return [
                "Increase daily physical activity to at least 150 minutes per week.",
                "Incorporate more dietary fiber, vegetables, and whole grains.",
                "Schedule a follow-up health screening with your healthcare provider in 6 months."
            ]
        else:
            return [
                "Maintain your current healthy lifestyle and dietary habits.",
                "Stay well-hydrated and ensure adequate daily physical activity.",
                "Continue with routine annual health checkups."
            ]


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():
    return render_template("home.html")


# ============================================================
# INDIVIDUAL PATIENT PREDICTION
# ============================================================

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        if model is None or scaler is None:
            return "Server Error: Model or Scaler not loaded."

        try:
            age = request.form["age"]
            weight = request.form["weight"]
            bp = request.form.get("bp", "Normal")
            glucose = request.form.get("glucose", "Normal")
            cholesterol = request.form.get("cholesterol", "Normal")
            smoking = request.form["smoking"]
            drinking = request.form["drinking"]
            exercise = request.form["exercise"]
            diet = request.form["diet"]
            family_history_val = request.form.get("family_diabetes", "No")
            user_feeling = request.form.get("user_feeling", "No description provided.")

            is_doctor = "dashboard" in request.referrer if request.referrer else False

            risk, probability_percent = predict_individual(
                age, weight, bp, glucose, cholesterol,
                smoking, drinking, exercise, diet, family_history_val
            )

            if "HIGH" in risk:
                color = "risk-high"
            elif "MEDIUM" in risk:
                color = "risk-medium"
            else:
                color = "risk-low"

            conn = sqlite3.connect(DATABASE)
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO patients
                (age, weight, risk_level, probability, feeling, family_history)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (float(age), float(weight), risk, probability_percent, user_feeling, family_history_val)
            )
            conn.commit()
            conn.close()

            return render_template(
                "result.html",
                prediction_text=risk,
                probability=probability_percent,
                color_class=color,
                recommendations=get_recommendations(risk, is_doctor=is_doctor),
                user_feeling=user_feeling,
                family_history=family_history_val,
                is_doctor=is_doctor,
                age=age,
                weight=weight,
                bp=bp,
                glucose=glucose,
                cholesterol=cholesterol
            )

        except Exception as e:
            return f"Prediction Error: {e}"

    return render_template("index.html")


# ============================================================
# PATIENT AUTHENTICATION & DIGI HEALTH POCKET
# ============================================================

@app.route("/patient_signup", methods=["GET", "POST"])
def patient_signup():
    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        password = request.form.get("password")
        blood_group = request.form.get("blood_group", "O+")
        age = request.form.get("age", 30)

        try:
            conn = sqlite3.connect(DATABASE)
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO patient_users (name, email, password, blood_group, age) VALUES (?, ?, ?, ?, ?)",
                (name, email, password, blood_group, age)
            )
            conn.commit()
            conn.close()
            session["patient_email"] = email
            return redirect(url_for("digi_health_locker"))
        except Exception as e:
            flash("Error: Email already exists or invalid input.")
            return redirect(url_for("patient_signup"))

    return render_template("patient_signup.html")


@app.route("/patient_login", methods=["GET", "POST"])
def patient_login():
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM patient_users WHERE email = ? AND password = ?", (email, password))
        patient = cursor.fetchone()
        conn.close()

        if patient:
            session["patient_email"] = email
            return redirect(url_for("digi_health_locker"))
        else:
            flash("Invalid patient credentials.")
            return redirect(url_for("patient_login"))

    return render_template("patient_login.html")


@app.route("/digi_health_locker")
def digi_health_locker():
    if "patient_email" not in session:
        return redirect(url_for("patient_login"))

    email = session["patient_email"]

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("SELECT name, email, blood_group, age FROM patient_users WHERE email = ?", (email,))
    user_row = cursor.fetchone()

    # Query matching digi_locker.html fields:
    # rec[0]: hospital_name, rec[1]: doctor_name, rec[2]: visit_date, rec[3]: diagnosis, 
    # rec[4]: risk_level, rec[5]: probability, rec[6]: prescriptions, rec[7]: report_type (file URL)
    cursor.execute(
        """
        SELECT hospital_name, doctor_name, visit_date, diagnosis, risk_level, probability, prescriptions, report_type 
        FROM health_records 
        WHERE patient_email = ? 
        ORDER BY visit_date DESC
        """, 
        (email,)
    )
    records = cursor.fetchall()
    conn.close()

    user_dict = {
        "name": user_row[0] if user_row else "Patient User",
        "email": user_row[1] if user_row else email,
        "blood_group": user_row[2] if user_row else "O+",
        "age": user_row[3] if user_row else "30"
    }

    return render_template("digi_locker.html", user=user_dict, records=records)


# ============================================================
# PATIENT REPORT UPLOAD ROUTE (NEW)
# ============================================================

@app.route("/upload_patient_report", methods=["POST"])
def upload_patient_report():
    if "patient_email" not in session:
        return redirect(url_for("patient_login"))

    email = session["patient_email"]
    hospital_name = request.form.get("hospital_name", "General Health Center")
    doctor_name = request.form.get("doctor_name", "Primary Care Doctor")
    visit_date = request.form.get("visit_date", "Today")
    diagnosis = request.form.get("diagnosis", "General Medical Checkup")
    prescriptions = request.form.get("prescriptions", "None provided.")

    file = request.files.get("report_file")
    report_url = ""

    if file and file.filename != "":
        filename = f"{email[:5]}_{file.filename}"
        save_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(save_path)
        report_url = f"/static/uploads/{filename}"

    try:
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO health_records 
            (patient_email, hospital_name, doctor_name, visit_date, diagnosis, risk_level, probability, prescriptions, report_type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (email, hospital_name, doctor_name, visit_date, diagnosis, "Uploaded Record", 0.0, prescriptions, report_url)
        )
        conn.commit()
        conn.close()
        flash("Record and Document Saved Successfully!")
    except Exception as e:
        flash(f"Upload Error: {e}")

    return redirect(url_for("digi_health_locker"))


# ============================================================
# HOSPITAL DASHBOARD
# ============================================================

@app.route("/dashboard")
def dashboard():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients ORDER BY timestamp DESC")
    patients = cursor.fetchall()
    conn.close()

    return render_template("dashboard.html", patients=patients)


# ============================================================
# DELETE PATIENT RECORD
# ============================================================

@app.route("/delete/<int:patient_id>", methods=["POST"])
def delete_record(patient_id):
    try:
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
        conn.commit()
        conn.close()
        flash("Patient record deleted successfully.")
    except Exception as e:
        flash(f"Error deleting record: {e}")

    return redirect(url_for("dashboard"))


# ============================================================
# BATCH CSV PROCESSING
# ============================================================

@app.route("/upload", methods=["POST"])
def upload():
    if model is None or scaler is None:
        alert_msg = "Model or scaler is not loaded."
        return f'<script>alert("{alert_msg}"); window.location.href = "{url_for("dashboard")}";</script>'

    file = request.files.get("file")
    if file is None or file.filename == "":
        alert_msg = "Please select a CSV file."
        return f'<script>alert("{alert_msg}"); window.location.href = "{url_for("dashboard")}";</script>'

    if not file.filename.lower().endswith(".csv"):
        alert_msg = "Please upload a valid CSV file."
        return f'<script>alert("{alert_msg}"); window.location.href = "{url_for("dashboard")}";</script>'

    try:
        df = pd.read_csv(file)
        df.columns = df.columns.str.strip()

        required_columns = [
            "age", "weight", "bp", "glucose", "cholesterol",
            "smoking", "drinking", "exercise", "diet", "family_diabetes"
        ]

        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            alert_msg = f"Missing CSV columns: {', '.join(missing_columns)}"
            return f'<script>alert("{alert_msg}"); window.location.href = "{url_for("dashboard")}";</script>'

        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        processed_count = 0
        failed_count = 0

        for index, row in df.iterrows():
            try:
                risk, probability_percent = predict_individual(
                    row["age"], row["weight"], row["bp"], row["glucose"], row["cholesterol"],
                    row["smoking"], row["drinking"], row["exercise"], row["diet"], row["family_diabetes"]
                )

                cursor.execute(
                    """
                    INSERT INTO patients
                    (age, weight, risk_level, probability, feeling, family_history)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (float(row["age"]), float(row["weight"]), risk, probability_percent, "Batch Processed", str(row["family_diabetes"]))
                )
                processed_count += 1

            except Exception as row_error:
                failed_count += 1

        conn.commit()
        conn.close()

        alert_msg = f"Batch processing completed! {processed_count} patients added."
        return f'<script>alert("{alert_msg}"); window.location.href = "{url_for("dashboard")}";</script>'

    except Exception as e:
        alert_msg = f"Batch processing failed: {e}"
        return f'<script>alert("{alert_msg}"); window.location.href = "{url_for("dashboard")}";</script>'


# ============================================================
# PROVIDER LOGIN & SIGNUP
# ============================================================

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        return redirect(url_for("dashboard"))
    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        return redirect(url_for("login"))
    return render_template("signup.html")


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    app.run(debug=True)