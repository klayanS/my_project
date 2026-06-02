"""
Final Model Training Script
Trains the best model on the entire preprocessed dataset and saves artifacts
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingRegressor
import joblib
import json
from datetime import datetime

# ============================================================================
# 1. CONFIGURATION
# ============================================================================

# Best model determined from algorithm comparison
BEST_MODEL_TYPE = 'GradientBoosting'
MODEL_PARAMS = {
    'n_estimators': 100,
    'learning_rate': 0.1,
    'max_depth': 5,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'random_state': 42
}

print("="*80)
print("FINAL MODEL TRAINING")
print("="*80)
print(f"Model Type: {BEST_MODEL_TYPE}")
print(f"Model Parameters: {MODEL_PARAMS}")

# ============================================================================
# 2. LOAD DATA
# ============================================================================

print("\n" + "="*80)
print("LOADING DATA...")
print("="*80)

df = pd.read_csv('data/cars24-car-price.csv')
print(f"Dataset shape: {df.shape}")

# ============================================================================
# 3. DATA PREPROCESSING (SAME AS IN COMPARISON SCRIPT)
# ============================================================================

print("\n" + "="*80)
print("DATA PREPROCESSING...")
print("="*80)

df_processed = df.copy()

# Handle missing values
print("Handling missing values...")
numerical_cols = df_processed.select_dtypes(include=[np.number]).columns
for col in numerical_cols:
    if df_processed[col].isnull().sum() > 0:
        df_processed[col].fillna(df_processed[col].median(), inplace=True)

categorical_cols = df_processed.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if df_processed[col].isnull().sum() > 0:
        df_processed[col].fillna(df_processed[col].mode()[0], inplace=True)

# Feature engineering
print("Feature engineering...")
df_processed['brand'] = df_processed['full_name'].str.split().str[0]
current_year = 2024
df_processed['car_age'] = current_year - df_processed['year']

# Separate features and target
X = df_processed.drop(['selling_price', 'full_name', 'year'], axis=1)
y = df_processed['selling_price']

# Encode categorical variables
print("Encoding categorical variables...")
categorical_features = X.select_dtypes(include=['object']).columns
label_encoders = {}

for col in categorical_features:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

# Handle outliers
print("Handling outliers...")
initial_size = len(X)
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

outliers_removed = initial_size - len(X)
print(f"Outliers removed: {outliers_removed}")

# Feature scaling
print("Feature scaling...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ============================================================================
# 4. TRAIN MODEL ON ENTIRE DATASET
# ============================================================================

print("\n" + "="*80)
print("TRAINING FINAL MODEL ON ENTIRE DATASET...")
print("="*80)

# Create and train the model
final_model = GradientBoostingRegressor(**MODEL_PARAMS)
final_model.fit(X_scaled, y)

print(f"Model trained successfully on {len(y)} samples")
print(f"Number of features: {X_scaled.shape[1]}")

# ============================================================================
# 5. MODEL EVALUATION ON TRAINING DATA
# ============================================================================

print("\n" + "="*80)
print("MODEL EVALUATION...")
print("="*80)

from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

y_pred = final_model.predict(X_scaled)
train_r2 = r2_score(y, y_pred)
train_rmse = np.sqrt(mean_squared_error(y, y_pred))
train_mae = mean_absolute_error(y, y_pred)

print(f"Training R² Score: {train_r2:.4f}")
print(f"Training RMSE: {train_rmse:.4f}")
print(f"Training MAE: {train_mae:.4f}")

# ============================================================================
# 6. FEATURE IMPORTANCE
# ============================================================================

print("\n" + "="*80)
print("FEATURE IMPORTANCE (Top 10)")
print("="*80)

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': final_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n", feature_importance.head(10).to_string(index=False))

# ============================================================================
# 7. SAVE MODEL AND ARTIFACTS
# ============================================================================

print("\n" + "="*80)
print("SAVING MODEL AND ARTIFACTS...")
print("="*80)

# Save the trained model
model_path = 'artifacts/final_model.pkl'
joblib.dump(final_model, model_path)
print(f"Model saved to: {model_path}")

# Save scaler
scaler_path = 'artifacts/scaler.pkl'
joblib.dump(scaler, scaler_path)
print(f"Scaler saved to: {scaler_path}")

# Save label encoders
encoder_path = 'artifacts/label_encoders.pkl'
joblib.dump(label_encoders, encoder_path)
print(f"Label encoders saved to: {encoder_path}")

# Save feature names
feature_names_path = 'artifacts/feature_names.pkl'
joblib.dump(X.columns.tolist(), feature_names_path)
print(f"Feature names saved to: {feature_names_path}")

# Save metadata
metadata = {
    'model_type': BEST_MODEL_TYPE,
    'model_parameters': MODEL_PARAMS,
    'training_date': datetime.now().isoformat(),
    'training_samples': len(y),
    'train_r2': float(train_r2),
    'train_rmse': float(train_rmse),
    'train_mae': float(train_mae),
    'n_features': X_scaled.shape[1],
    'feature_names': X.columns.tolist(),
    'outliers_removed': outliers_removed,
    'categorical_features': categorical_features.tolist()
}

metadata_path = 'artifacts/model_metadata.json'
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=4)
print(f"Metadata saved to: {metadata_path}")

# Save feature importance
feature_importance_path = 'artifacts/feature_importance.csv'
feature_importance.to_csv(feature_importance_path, index=False)
print(f"Feature importance saved to: {feature_importance_path}")

# ============================================================================
# 8. SAMPLE PREDICTIONS
# ============================================================================

print("\n" + "="*80)
print("SAMPLE PREDICTIONS")
print("="*80)

# Make predictions on a few samples
sample_indices = np.random.choice(len(y), min(5, len(y)), replace=False)
for idx in sample_indices:
    actual_price = y.iloc[idx]
    predicted_price = y_pred[idx]
    error_pct = abs(actual_price - predicted_price) / actual_price * 100
    print(f"Actual: {actual_price:.2f}, Predicted: {predicted_price:.2f}, Error: {error_pct:.2f}%")

# ============================================================================
# 9. COMPLETION
# ============================================================================

print("\n" + "="*80)
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("="*80)
print("\nArtifacts saved to: artifacts/")
print("Files created:")
print("  - final_model.pkl (trained model)")
print("  - scaler.pkl (feature scaler)")
print("  - label_encoders.pkl (categorical encoders)")
print("  - feature_names.pkl (feature column names)")
print("  - model_metadata.json (model information)")
print("  - feature_importance.csv (feature importance scores)")
