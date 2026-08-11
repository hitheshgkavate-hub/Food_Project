import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import joblib

# Generate synthetic dataset
np.random.seed(42)
N = 2000
distance = np.round(np.random.uniform(0.5, 20.0, size=N), 2)
prep_time = np.random.randint(1, 31, size=N)
experience = np.round(np.random.uniform(0, 10, size=N), 2)
traffic = np.random.choice(['Low', 'Medium', 'High'], size=N, p=[0.5, 0.35, 0.15])
weather = np.random.choice(['Clear', 'Foggy', 'Rainy', 'Snowy', 'Windy'], size=N, p=[0.6,0.05,0.2,0.03,0.12])
time_of_day = np.random.choice(['Morning','Afternoon','Evening','Night'], size=N, p=[0.25,0.4,0.25,0.1])
vehicle = np.random.choice(['Bike','Car','Scooter'], size=N, p=[0.5,0.3,0.2])

# True delivery time formula + noise
weather_effect = {'Clear': 0, 'Foggy': 2, 'Rainy': 3, 'Snowy': 6, 'Windy': 1}
time_effect = {'Morning': 0, 'Afternoon': 0.5, 'Evening': 1.0, 'Night': 2.0}
vehicle_effect = {'Bike': 2.0, 'Car': -1.0, 'Scooter': 1.0}
traffic_effect = {'Low': 0, 'Medium': 2.5, 'High': 5.0}

base = 5.0
noise = np.random.normal(0, 3.0, size=N)

delivery_time = (
    base
    + 2.0 * distance
    + 0.25 * prep_time
    - 0.5 * experience
    + np.array([traffic_effect[t] for t in traffic])
    + np.array([weather_effect[w] for w in weather])
    + np.array([time_effect[t] for t in time_of_day])
    + np.array([vehicle_effect[v] for v in vehicle])
    + noise
)

# Build DataFrame
df = pd.DataFrame({
    'Distance_km': distance,
    'Preparation_Time_min': prep_time,
    'Courier_Experience_yrs': experience,
    'Traffic_Level': traffic,
    'Weather': weather,
    'Time_of_Day': time_of_day,
    'Vehicle_Type': vehicle,
    'Delivery_Time_min': delivery_time
})

# Encode traffic
traffic_encoder = LabelEncoder()
df['Traffic_Level_num'] = traffic_encoder.fit_transform(df['Traffic_Level'])

# One-hot encode Weather, Time_of_Day, Vehicle_Type
dummies = pd.get_dummies(df[['Weather','Time_of_Day','Vehicle_Type']], prefix=['Weather','Time_of_Day','Vehicle_Type'])

# Feature matrix
X = pd.concat([
    df[['Distance_km','Preparation_Time_min','Courier_Experience_yrs']],
    pd.Series(df['Traffic_Level_num'], name='Traffic_Level'),
    dummies
], axis=1)

y = df['Delivery_Time_min']

# Save column order
columns = X.columns.tolist()

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train a model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_scaled, y)

# Save artifacts
joblib.dump(model, 'delivery_time_model.pkl')
joblib.dump(traffic_encoder, 'traffic_encoder.pkl')
joblib.dump(columns, 'model_columns.pkl')
joblib.dump(scaler, 'delivery_scaler.pkl')

print('Saved delivery_time_model.pkl, traffic_encoder.pkl, model_columns.pkl, delivery_scaler.pkl')
