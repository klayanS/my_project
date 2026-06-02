# Car Price Prediction Project

This project implements an end-to-end machine learning pipeline for predicting car selling prices using the Cars24 dataset.

## Project Structure

```
my_project/
├── data/
│   └── cars24-car-price.csv          # Raw dataset
├── artifacts/
│   ├── final_model.pkl               # Trained Gradient Boosting model
│   ├── scaler.pkl                    # Feature scaling transformer
│   ├── label_encoders.pkl            # Categorical feature encoders
│   ├── feature_names.pkl             # List of feature names used in model
│   ├── model_metadata.json           # Model metadata and performance metrics
│   └── feature_importance.csv        # Feature importance scores
├── 01_eda_notebook.ipynb             # Exploratory Data Analysis notebook
├── 02_preprocessing_and_comparison.py # Algorithm comparison script
├── 03_final_model_training.py        # Final model training script
├── predict_sample.py                 # Example prediction script
├── requirements.txt                  # Project dependencies
└── README.md                         # This file
```

## Overview

The project follows a complete ML pipeline:

1. **Exploratory Data Analysis** (`01_eda_notebook.ipynb`)
   - Data loading and inspection
   - Missing value analysis
   - Statistical summaries and distributions
   - Correlation analysis
   - Feature relationships visualization

2. **Algorithm Comparison** (`02_preprocessing_and_comparison.py`)
   - Data preprocessing (outlier removal, encoding, scaling)
   - Feature engineering (brand extraction, car age calculation)
   - Train-test split (80-20)
   - Tests 5 different algorithms:
     - Linear Regression
     - Random Forest
     - Gradient Boosting
     - XGBoost
     - Support Vector Regression
   - Compares performance metrics (R², RMSE, MAE, CV scores)

3. **Final Model Training** (`03_final_model_training.py`)
   - Trains Gradient Boosting model on entire dataset (after outlier removal)
   - Saves model and all preprocessing artifacts
   - Generates feature importance analysis

4. **Model Artifacts**
   - Trained model in `final_model.pkl`
   - Preprocessing transformers
   - Feature metadata and importance scores

## Dataset Information

- **Dataset**: Cars24 car price prediction dataset
- **Samples**: 19,980 (11,592 after outlier removal)
- **Features**: 11 (10 after preprocessing)
- **Target**: selling_price (regression)

### Features:
- `full_name`: Vehicle model name
- `year`: Year of manufacture
- `seller_type`: Individual or Dealer
- `km_driven`: Kilometers driven
- `fuel_type`: Petrol, Diesel, etc.
- `transmission_type`: Manual or Automatic
- `mileage`: Mileage (km/l or km/kg)
- `engine`: Engine displacement (cc)
- `max_power`: Maximum power (bhp)
- `seats`: Number of seats

### Engineered Features:
- `brand`: Extracted from vehicle name
- `car_age`: Years since manufacture

## Model Performance

**Gradient Boosting Regressor (Final Model)**
- Training R² Score: 0.8994
- Training RMSE: 0.6717
- Training MAE: 0.5142

### Top 5 Most Important Features:
1. car_age (52.74%)
2. max_power (32.01%)
3. engine (6.55%)
4. mileage (3.19%)
5. brand (2.83%)

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Run Exploratory Data Analysis
```bash
jupyter notebook 01_eda_notebook.ipynb
```

### Compare Algorithms
```bash
python 02_preprocessing_and_comparison.py
```

### Train Final Model
```bash
python 03_final_model_training.py
```

### Make Predictions
```bash
python predict_sample.py
```

## Making Predictions

### Using the Prediction Script
```bash
python predict_sample.py
```

### Programmatically
```python
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Load model and preprocessing artifacts
model = joblib.load('artifacts/final_model.pkl')
scaler = joblib.load('artifacts/scaler.pkl')
feature_names = joblib.load('artifacts/feature_names.pkl')

# Prepare your data
# ... (preprocess similarly to training script)

# Make prediction
prediction = model.predict(X_scaled)
print(f"Predicted Price: {prediction[0]:.2f} Lakhs")
```

## Preprocessing Steps Applied

1. **Missing Values**: Imputed with median (numerical) or mode (categorical)
2. **Feature Engineering**: Extracted brand and calculated car age
3. **Outlier Removal**: Used IQR method (8,388 outliers removed)
4. **Categorical Encoding**: Label Encoding for categorical features
5. **Feature Scaling**: StandardScaler for numerical features

## Algorithm Comparison Results

| Model | Test R² | Test RMSE | Test MAE |
|-------|---------|-----------|----------|
| Linear Regression | 0.7083 | 1.1781 | 0.8880 |
| Random Forest | 0.8603 | 0.8153 | 0.5959 |
| **Gradient Boosting** | **0.8759** | **0.7893** | **0.5789** |
| XGBoost | 0.8741 | 0.7954 | 0.5845 |
| Support Vector Regression | 0.8224 | 0.9234 | 0.6754 |

*Gradient Boosting was selected as the final model based on the best test R² score*

## Files Description

- **01_eda_notebook.ipynb**: Jupyter notebook with visualizations and statistical analysis
- **02_preprocessing_and_comparison.py**: Trains and compares 5 different ML algorithms
- **03_final_model_training.py**: Trains the final model on the complete preprocessed dataset
- **predict_sample.py**: Example script showing how to use the trained model for predictions
- **requirements.txt**: All Python package dependencies with specific versions
- **artifacts/**: Directory containing all trained model artifacts

## Dependencies

- pandas: Data manipulation and analysis
- numpy: Numerical computations
- scikit-learn: Machine learning algorithms and preprocessing
- xgboost: Gradient boosting implementation
- matplotlib: Data visualization
- seaborn: Statistical data visualization
- scipy: Scientific computing
- joblib: Model serialization

## Key Insights from EDA

1. **Price Distribution**: Wide range of prices indicating diverse vehicle types
2. **Car Age**: Strong negative correlation with selling price (-0.82)
3. **Max Power**: Strong positive correlation with selling price (0.75)
4. **Fuel Type**: Diesel vehicles tend to have higher prices
5. **Outliers**: Premium vehicles with significantly higher prices identified and handled

## Future Improvements

- Test more advanced models (Neural Networks, Ensemble stacking)
- Implement hyperparameter tuning with Bayesian Optimization
- Add cross-validation for more robust evaluation
- Develop API for serving predictions
- Implement model monitoring and retraining pipeline

## Author

Machine Learning Pipeline Generator

## License

MIT License
