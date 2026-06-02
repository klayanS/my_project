"""
Preprocessing and Algorithm Comparison Script
This script handles data preprocessing and tests different algorithms for comparison
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import joblib

# ============================================================================
# 1. LOAD DATA
# ============================================================================

print("="*80)
print("LOADING DATA...")
print("="*80)

df = pd.read_csv('data/cars24-car-price.csv')
print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================

print("\n" + "="*80)
print("DATA PREPROCESSING...")
print("="*80)

# Create a copy for preprocessing
df_processed = df.copy()

# 2.1 Handle missing values
print("\nChecking for missing values...")
missing_values = df_processed.isnull().sum()
print(missing_values[missing_values > 0] if missing_values.sum() > 0 else "No missing values")

# Fill missing values with median for numerical columns
numerical_cols = df_processed.select_dtypes(include=[np.number]).columns
for col in numerical_cols:
    if df_processed[col].isnull().sum() > 0:
        df_processed[col].fillna(df_processed[col].median(), inplace=True)

# Fill missing values with mode for categorical columns
categorical_cols = df_processed.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if df_processed[col].isnull().sum() > 0:
        df_processed[col].fillna(df_processed[col].mode()[0], inplace=True)

# 2.2 Feature Engineering
print("\nFeature Engineering...")
# Extract brand from full_name
df_processed['brand'] = df_processed['full_name'].str.split().str[0]

# Calculate car age
current_year = 2024
df_processed['car_age'] = current_year - df_processed['year']

# 2.3 Separate features and target
X = df_processed.drop(['selling_price', 'full_name', 'year'], axis=1)
y = df_processed['selling_price']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# 2.4 Identify and encode categorical variables
categorical_features = X.select_dtypes(include=['object']).columns
print(f"\nCategorical features: {categorical_features.tolist()}")

# Label encode categorical variables
label_encoders = {}
for col in categorical_features:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    label_encoders[col] = le

print("\nCategorical features encoded")

# 2.5 Handle outliers (using IQR method for numerical features)
print("\nHandling outliers...")
numerical_features = X.select_dtypes(include=[np.number]).columns

outliers_removed = 0
initial_size = len(X)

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

# 2.6 Feature scaling
print("\nFeature scaling...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

# ============================================================================
# 3. TRAIN-TEST SPLIT
# ============================================================================

print("\n" + "="*80)
print("TRAIN-TEST SPLIT...")
print("="*80)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print(f"Training set size: {X_train.shape}")
print(f"Testing set size: {X_test.shape}")

# ============================================================================
# 4. MODEL TRAINING AND COMPARISON
# ============================================================================

print("\n" + "="*80)
print("TRAINING AND COMPARING MODELS...")
print("="*80)

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, verbosity=0),
    'Support Vector Regression': SVR(kernel='rbf', C=100, epsilon=0.1)
}

results = {}

for model_name, model in models.items():
    print(f"\n{model_name}...")
    
    # Train model
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Calculate metrics
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    
    # Cross-validation score
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    
    results[model_name] = {
        'model': model,
        'train_r2': train_r2,
        'test_r2': test_r2,
        'train_rmse': train_rmse,
        'test_rmse': test_rmse,
        'train_mae': train_mae,
        'test_mae': test_mae,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }
    
    print(f"  Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f}")
    print(f"  Train RMSE: {train_rmse:.4f}, Test RMSE: {test_rmse:.4f}")
    print(f"  Train MAE: {train_mae:.4f}, Test MAE: {test_mae:.4f}")
    print(f"  CV R² (mean ± std): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ============================================================================
# 5. MODEL COMPARISON AND BEST MODEL SELECTION
# ============================================================================

print("\n" + "="*80)
print("MODEL COMPARISON SUMMARY")
print("="*80)

# Create comparison dataframe
comparison_df = pd.DataFrame({
    model_name: {
        'Train R²': results[model_name]['train_r2'],
        'Test R²': results[model_name]['test_r2'],
        'Train RMSE': results[model_name]['train_rmse'],
        'Test RMSE': results[model_name]['test_rmse'],
        'Train MAE': results[model_name]['train_mae'],
        'Test MAE': results[model_name]['test_mae'],
        'CV R² Mean': results[model_name]['cv_mean'],
        'CV R² Std': results[model_name]['cv_std']
    }
    for model_name in results.keys()
}).T

print("\n", comparison_df.to_string())

# Find best model based on test R²
best_model_name = max(results, key=lambda x: results[x]['test_r2'])
best_model = results[best_model_name]['model']

print("\n" + "="*80)
print(f"BEST MODEL: {best_model_name}")
print(f"Test R² Score: {results[best_model_name]['test_r2']:.4f}")
print(f"Test RMSE: {results[best_model_name]['test_rmse']:.4f}")
print("="*80)

# ============================================================================
# 6. SAVE PREPROCESSING ARTIFACTS
# ============================================================================

print("\nSaving preprocessing artifacts...")

# Save scaler and label encoders
joblib.dump(scaler, 'artifacts/scaler.pkl')
joblib.dump(label_encoders, 'artifacts/label_encoders.pkl')

print("Preprocessing artifacts saved to artifacts/")
print("\nScript completed successfully!")
