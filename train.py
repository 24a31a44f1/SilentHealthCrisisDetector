import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Create model directory if it doesn't exist
if not os.path.exists('model'):
    os.makedirs('model')

# --- STEP 1: LOAD OR GENERATE DATA ---
# Feature list: age, weight, bp, glucose, cholesterol, smoking, drinking, exercise, diet, family_history
def get_data():
    # If you have a CSV, use: return pd.read_csv('your_data.csv')
    np.random.seed(42)
    size = 1000
    data = {
        'age': np.random.randint(18, 90, size),
        'weight': np.random.randint(45, 130, size),
        'bp': np.random.randint(0, 3, size),           # 0:Normal, 1:Elevated, 2:High
        'glucose': np.random.randint(0, 2, size),      # 0:Normal, 1:High
        'cholesterol': np.random.randint(0, 3, size),  # 0:Normal, 1:Borderline, 2:High
        'smoking': np.random.randint(0, 2, size),      # 0:No, 1:Yes
        'drinking': np.random.randint(0, 2, size),     # 0:No, 1:Yes
        'exercise': np.random.randint(0, 2, size),     # 0:Rarely, 1:Regularly
        'diet': np.random.randint(0, 2, size),         # 0:Poor, 1:Healthy
        'family_history': np.random.randint(0, 2, size) # 0:No, 1:Yes
    }
    df = pd.DataFrame(data)
    # Simple logic to determine Risk (Target)
    df['risk'] = ((df['age'] > 60) | (df['bp'] == 2) | (df['family_history'] == 1)).astype(int)
    return df

df = get_data()
X = df.drop('risk', axis=1)
y = df['risk']

# --- STEP 2: PREPROCESSING ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- STEP 3: TRAINING ---
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)

# --- STEP 4: SAVE ASSETS ---
with open('model/health_prediction_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("✅ Retraining Complete. Model and Scaler saved in /model/")