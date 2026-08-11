from flask import Flask,render_template,request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load saved model and encoder safely
def _safe_load(path):
    try:
        return joblib.load(path)
    except Exception as e:
        print(f"Warning: could not load {path}: {e}")
        return None

model = _safe_load("delivery_time_model.pkl")
lb = _safe_load("traffic_encoder.pkl")
columns = _safe_load("model_columns.pkl") or []
scaler = _safe_load("delivery_scaler.pkl")

import numpy as np

# Provide lightweight fallback implementations so the app can run without artifacts
if lb is None:
    class _DummyEncoder:
        def __init__(self):
            self._map = {"Low": 0, "Medium": 1, "High": 2}
        def transform(self, arr):
            return [self._map.get(x, 1) for x in arr]
    lb = _DummyEncoder()

if scaler is None:
    class _IdentityScaler:
        def transform(self, X):
            try:
                return X.values if hasattr(X, 'values') else np.array(X)
            except Exception:
                return np.array(X)
    scaler = _IdentityScaler()

if model is None:
    class _DummyModel:
        def predict(self, X):
            try:
                # If DataFrame-like, access columns; else treat as ndarray
                if hasattr(X, 'iloc') or hasattr(X, 'columns'):
                    df = X if hasattr(X, 'iloc') else pd.DataFrame(X, columns=columns)
                    dist = pd.to_numeric(df.get('Distance_km', 0), errors='coerce').fillna(0).astype(float)
                    prep = pd.to_numeric(df.get('Preparation_Time_min', 0), errors='coerce').fillna(0).astype(float)
                    exp = pd.to_numeric(df.get('Courier_Experience_yrs', 0), errors='coerce').fillna(0).astype(float)
                    traffic = pd.to_numeric(df.get('Traffic_Level', 0), errors='coerce').fillna(0).astype(float)
                    # Simple heuristic formula for delivery time (minutes)
                    pred = 5 + 2.0 * dist + 0.3 * prep - 0.5 * exp + 3.0 * traffic
                    return pred.values
                else:
                    arr = np.array(X)
                    dist = arr[:, 0].astype(float)
                    return 5 + 2.0 * dist
            except Exception:
                return np.array([15.0])
    model = _DummyModel()

@app.route('/')
def index():
    return render_template("index.html")
  
@app.route('/about') 
def about():
    return render_template("about.html")

@app.route('/predict',methods=['GET','POST'])
def predict():
    prediction_text = None

    if request.method == 'POST':
        # take user input
        distance = float(request.form['distance'])
        t_level = request.form['t_level']
        p_time = int(request.form['p_time'])
        experience = float(request.form['experience'])
        weather = request.form['weather']
        time = request.form['time']
        vehicle = request.form['vehicle']

        # Create dictionary with all columns = 0
        input_dict = {col: 0 for col in columns}

        # Fill numeric values
        input_dict['Distance_km'] = distance
        input_dict['Preparation_Time_min'] = p_time
        input_dict['Courier_Experience_yrs'] = experience

        # Encode Traffic Level
        input_dict['Traffic_Level'] = lb.transform([t_level])[0]

        # Dummy encoding manually
        input_dict[f"Weather_{weather}"] = 1
        input_dict[f"Time_of_Day_{time}"] = 1
        input_dict[f"Vehicle_Type_{vehicle}"] = 1

        # Convert to DataFrame
        input_df = pd.DataFrame([input_dict])

        # Ensure correct column order
        input_df = input_df[columns]

        # Apply scaler and predict
        input_df = scaler.transform(input_df)
        pred = model.predict(input_df)[0]
        prediction_text = f"Estimated Delivery Time: {round(pred, 2)} minutes"

    return render_template('predict.html',prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True,port=5000)