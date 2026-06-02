"""
Example Prediction Script
Demonstrates how to use the trained model to make predictions on new data
"""

import pandas as pd
import numpy as np
import joblib

print("="*80)
print("CAR PRICE PREDICTION EXAMPLE")
print("="*80)

# Load trained model and preprocessing artifacts
print("\nLoading model and artifacts...")
model = joblib.load('artifacts/final_model.pkl')
scaler = joblib.load('artifacts/scaler.pkl')
label_encoders = joblib.load('artifacts/label_encoders.pkl')
feature_names = joblib.load('artifacts/feature_names.pkl')

print("Model and artifacts loaded successfully!")
print(f"Feature names: {feature_names}")

# Example 1: Create sample data and make predictions
print("\n" + "="*80)
print("EXAMPLE 1: Predict price for new cars")
print("="*80)

# Create sample data for 3 different cars
sample_data = {
    'seller_type': ['Individual', 'Dealer', 'Individual'],
    'km_driven': [50000, 30000, 100000],
    'fuel_type': ['Diesel', 'Petrol', 'Petrol'],
    'transmission_type': ['Manual', 'Automatic', 'Manual'],
    'mileage': [22.5, 18.0, 15.5],
    'engine': [1596, 1197, 998],
    'max_power': [126.2, 85.0, 67.1],
    'seats': [5, 5, 5],
    'brand': ['Hyundai', 'Maruti', 'Hyundai'],
    'car_age': [3, 7, 10]
}

df_sample = pd.DataFrame(sample_data)

print("\nInput Data:")
print(df_sample.to_string(index=False))

# Preprocess the data
print("\nPreprocessing data...")

# Encode categorical variables
X_sample = df_sample.copy()
for col in ['seller_type', 'fuel_type', 'transmission_type', 'brand']:
    X_sample[col] = label_encoders[col].transform(X_sample[col])

# Ensure columns are in the same order as training
X_sample = X_sample[feature_names]

# Scale features
X_sample_scaled = scaler.transform(X_sample)

# Make predictions
print("Making predictions...")
predictions = model.predict(X_sample_scaled)

print("\nPredictions:")
print("-" * 80)
for idx, (sample, prediction) in enumerate(zip(df_sample.to_dict('records'), predictions)):
    print(f"\nCar {idx + 1}:")
    print(f"  Brand: {sample['brand']}")
    print(f"  Car Age: {sample['car_age']} years")
    print(f"  Engine: {sample['engine']} cc")
    print(f"  Max Power: {sample['max_power']} bhp")
    print(f"  Fuel Type: {sample['fuel_type']}")
    print(f"  Transmission: {sample['transmission_type']}")
    print(f"  KM Driven: {sample['km_driven']:,} km")
    print(f"  Mileage: {sample['mileage']} km/l")
    print(f"  Predicted Price: ₹{prediction:.2f} Lakhs (~${prediction*125000:,.0f})")

# Example 2: Load actual test data and make predictions
print("\n" + "="*80)
print("EXAMPLE 2: Predict on actual dataset samples")
print("="*80)

# Load original data
df_original = pd.read_csv('data/cars24-car-price.csv')

# Preprocess same as training
df_processed = df_original.copy()

# Feature engineering
df_processed['brand'] = df_processed['full_name'].str.split().str[0]
df_processed['car_age'] = 2024 - df_processed['year']

# Prepare features
X_actual = df_processed.drop(['selling_price', 'full_name', 'year'], axis=1)
y_actual = df_processed['selling_price']

# Encode categorical
for col in ['seller_type', 'fuel_type', 'transmission_type', 'brand']:
    X_actual[col] = label_encoders[col].transform(X_actual[col])

# Remove outliers (same as training)
numerical_features = X_actual.select_dtypes(include=[np.number]).columns
for col in numerical_features:
    Q1 = X_actual[col].quantile(0.25)
    Q3 = X_actual[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    mask = (X_actual[col] >= lower_bound) & (X_actual[col] <= upper_bound)
    X_actual = X_actual[mask]
    y_actual = y_actual[mask]

# Order columns and scale
X_actual = X_actual[feature_names]
X_actual_scaled = scaler.transform(X_actual)

# Make predictions
predictions_actual = model.predict(X_actual_scaled)

# Calculate accuracy metrics
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

mae = mean_absolute_error(y_actual, predictions_actual)
rmse = np.sqrt(mean_squared_error(y_actual, predictions_actual))
r2 = r2_score(y_actual, predictions_actual)

print(f"\nModel Performance on Full Dataset:")
print(f"  R² Score: {r2:.4f}")
print(f"  RMSE: ₹{rmse:.2f} Lakhs")
print(f"  MAE: ₹{mae:.2f} Lakhs")

# Show some example predictions vs actual
print(f"\nSample Predictions vs Actual (Random {min(5, len(y_actual))} samples):")
print("-" * 80)
sample_indices = np.random.choice(len(y_actual), min(5, len(y_actual)), replace=False)
for idx in sample_indices:
    actual = y_actual.iloc[idx]
    predicted = predictions_actual[idx]
    error_pct = abs(actual - predicted) / actual * 100
    print(f"  Actual: ₹{actual:.2f}L | Predicted: ₹{predicted:.2f}L | Error: {error_pct:.1f}%")

print("\n" + "="*80)
print("PREDICTION EXAMPLES COMPLETED")
print("="*80)

# Example 3: Get feature importance information
print("\n" + "="*80)
print("EXAMPLE 3: Feature Importance")
print("="*80)

feature_importance = pd.read_csv('artifacts/feature_importance.csv')
print("\nTop 5 Most Important Features:")
for idx, row in feature_importance.head(5).iterrows():
    print(f"  {idx+1}. {row['feature']:20s}: {row['importance']*100:6.2f}%")

print("\n" + "="*80)
print("All examples completed successfully!")
print("="*80)
