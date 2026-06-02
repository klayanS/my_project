"""
Quick test script to verify the pipeline works
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import joblib
import json
from datetime import datetime
import os

print("="*80)
print("QUICK PIPELINE TEST")
print("="*80)

# Create artifacts directory if it doesn't exist
os.makedirs('artifacts', exist_ok=True)

# Load data
print("\n1. Loading data...")
df = pd.read_csv('data/cars24-car-price.csv')
print(f"   Dataset shape: {df.shape}")

# Preprocessing
print("\n2. Preprocessing...")
df_processed = df.copy()

# Handle missing values
numerical_cols = df_processed.select_dtypes(include=[np.number]).columns
for col in numerical_cols:
    if df_processed[col].isnull().sum() > 0:
        df_processed[col].fillna(df_processed[col].median(), inplace=True)

categorical_cols = df_processed.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if df_processed[col].isnull().sum() > 0:
        df_processed[col].fillna(df_processed[col].mode()[0], inplace=True)

# Feature engineering
df_processed['brand'] = df_processed['full_name'].str.split().str[0]
df_processed['car_age'] = 2024 - df_processed['year']

# Separate features and target
X = df_processed.drop(['selling_price', 'full_name', 'year'], axis=1)
y = df_processed['selling_price']

# Encode categorical
categorical_features = X.select_dtypes(include=['object']).columns
label_encoders = {}
for col in categorical_features:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Remove outliers
numerical_features = X.select_dtypes(include=[np.number]).columns
for col in numerical_features:
    Q1 = X[col].quantile(0.25)
    Q3 = X[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    mask = (X[col] >= lower_bound) & (X[col] <= upper_bound)
    X = X[mask]
    y = y[mask]

print(f"   After preprocessing: {X.shape}")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
print(f"   Train: {X_train.shape}, Test: {X_test.shape}")

# Train model
print("\n3. Training Gradient Boosting model...")
model = GradientBoostingRegressor(n_estimators=100, random_state=42, verbose=0)
model.fit(X_train, y_train)
print("   Model trained successfully")

# Evaluate
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print(f"\n4. Model Evaluation:")
print(f"   Test R² Score: {r2:.4f}")
print(f"   Test RMSE: {rmse:.4f}")
print(f"   Test MAE: {mae:.4f}")

# Save artifacts
print("\n5. Saving artifacts...")
joblib.dump(model, 'artifacts/final_model.pkl')
joblib.dump(scaler, 'artifacts/scaler.pkl')
joblib.dump(label_encoders, 'artifacts/label_encoders.pkl')
joblib.dump(X.columns.tolist(), 'artifacts/feature_names.pkl')

# Save metadata
metadata = {
    'model_type': 'GradientBoosting',
    'training_date': datetime.now().isoformat(),
    'test_r2': float(r2),
    'test_rmse': float(rmse),
    'test_mae': float(mae),
    'n_features': X_scaled.shape[1]
}
with open('artifacts/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=4)

print("   Artifacts saved to: artifacts/")

# List artifacts
print("\n6. Artifacts created:")
for file in os.listdir('artifacts'):
    file_path = os.path.join('artifacts', file)
    file_size = os.path.getsize(file_path)
    print(f"   - {file} ({file_size:,} bytes)")

print("\n" + "="*80)
print("PIPELINE TEST COMPLETED SUCCESSFULLY!")
print("="*80)
