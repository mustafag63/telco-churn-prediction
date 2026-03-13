# Telco Customer Churn Prediction

A machine learning project that predicts whether a telecom customer will churn (leave the service) based on their account and usage information.

## Dataset

- **Source:** IBM Telco Customer Churn dataset
- **Rows:** 7,043 customers | **Columns:** 21 features
- **Target:** `Churn` (Yes / No)
- **Class distribution:** 73.5% No Churn — 26.5% Churn (imbalanced)

### Key Features

| Category | Features |
|----------|----------|
| Demographics | gender, SeniorCitizen, Partner, Dependents |
| Account | tenure, Contract, PaperlessBilling, PaymentMethod |
| Services | PhoneService, InternetService, StreamingTV, ... |
| Charges | MonthlyCharges, TotalCharges |

## Project Structure

```
telco/
├── model.ipynb   # Full analysis and modeling notebook
└── Telco.csv     # Raw dataset
```

## Workflow

### 1. Exploratory Data Analysis
- Class distribution check
- Descriptive statistics

### 2. Data Preprocessing
- `TotalCharges` converted to numeric; 11 missing values filled with median
- `customerID` dropped (not informative)
- Binary columns → Label Encoding
- Multi-class columns → One-Hot Encoding
- Features scaled with `StandardScaler`

### 3. Model Training

Four classifiers were trained and compared:

| Model | Accuracy | Churn F1 |
|-------|----------|----------|
| Logistic Regression | 0.81 | 0.61 |
| Decision Tree | 0.72 | 0.48 |
| Random Forest | 0.78 | 0.55 |
| XGBoost | 0.78 | 0.57 |

### 4. Handling Class Imbalance — SMOTE

`SMOTE` (Synthetic Minority Oversampling Technique) was applied to balance the training set from **4139 / 1495** to **4139 / 4139**.

### 5. Threshold Tuning

Since missing a churning customer is more costly than a false alarm, the classification threshold was lowered from 0.50 to **0.30** to improve recall.

### 6. Final Results

| Model | Accuracy | Churn Precision | Churn Recall | Churn F1 |
|-------|----------|-----------------|--------------|----------|
| RF + SMOTE + Threshold 0.30 | 0.72 | 0.49 | 0.79 | 0.60 |
| **XGBoost + SMOTE + Threshold 0.30** | **0.75** | **0.52** | **0.74** | **0.61** |

> **Best model:** XGBoost + SMOTE + Threshold 0.30

### 7. Hyperparameter Tuning

`GridSearchCV` (5-fold CV, scoring=F1) was used on Random Forest:
- Best params: `n_estimators=200, max_depth=None, min_samples_split=2`
- Best CV F1: **0.855**

## Visualizations

- Churn distribution bar chart
- Model comparison (Accuracy vs Churn F1)
- ROC curves with AUC scores
- Confusion matrix (best model)
- Top 10 feature importances (XGBoost)

## Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn
```

## Usage

Open and run `model.ipynb` top to bottom in Jupyter Notebook or JupyterLab.

```bash
jupyter notebook model.ipynb
```
