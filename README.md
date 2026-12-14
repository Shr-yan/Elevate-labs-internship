# Elevate Labs Internship - Data Analytics Assessment

This repository contains my submission for the 2-day internship data task from Elevate Labs. The project focuses on cleaning, analyzing, and exploring the classic Titanic passenger dataset to discover key survival insights.

## Project Structure
* `ML_Intern.ipynb` - The primary Jupyter Notebook containing all data cleaning steps, summary statistics, and visual charts.
* `Titanic_Dataset.csv` - The raw passenger dataset used for analysis.

## Key Milestones Achieved

### 🛠️ Task 1: Data Cleaning & Preprocessing
* Handled missing numerical data by filling `Age` values with the dataset **median**.
* Cleaned up structural columns by dropping the heavily missing `Cabin` feature (77% null).
* Encoded categorical indicators: Mapped `Sex` ('male': 0, 'female': 1) and filled/encoded `Embarked` ports.
* Removed high-cardinality, non-predictive identifiers (`PassengerId`, `Name`, `Ticket`).

### 📊 Task 2: Exploratory Data Analysis (EDA)
* Generated complete descriptive summary statistics using pandas.
* Formatted data distributions using side-by-side **Histograms** and **Boxplots** to trap extreme financial outliers (`Fare`).
* Rendered an annotated **Correlation Matrix Heatmap** and **Pairplot** mapped by survival class to surface features heavily tied to passenger safety.

# Task 3: House Price Prediction Using Linear Regression

## Overview
This project implements a Multiple Linear Regression model using Python and `scikit-learn` to predict house prices based on property features from the **Housing dataset (`Housing.csv`)**. The workflow covers data inspection, categorical encoding, train-test splitting, feature scaling, model training, evaluation, and coefficient interpretation.

---

## Dataset
- **Source:** `Housing.csv`
- **Dimensions:** 545 rows × 13 columns
- **Missing Values:** None (`0` null values across all columns)
- **Target Variable:** `price`
- **Features:**
  - **Numerical:** `area`, `bedrooms`, `bathrooms`, `stories`, `parking`
  - **Binary Categorical (`yes`/`no`):** `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`
  - **Multi-Class Categorical:** `furnishingstatus` (`furnished`, `semi-furnished`, `unfurnished`)

---

## Workflow & Steps Performed

### 1. Data Loading & Inspection
- Loaded `Housing.csv` using `pandas`.
- Verified dataset shape (`545 × 13`) and confirmed zero missing values across all features.

### 2. Data Preprocessing
- **Binary Encoding:** Mapped `'yes'` → `1` and `'no'` → `0` for all six binary columns (`mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`).
- **One-Hot Encoding:** Applied `pd.get_dummies(..., drop_first=True)` on `furnishingstatus` to create `furnishingstatus_semi-furnished` and `furnishingstatus_unfurnished`, avoiding multicollinearity (the dummy variable trap).
- **Feature & Target Separation:** Separated input features (`X`) from the target variable (`y = df['price']`).
- **Train-Test Split:** Split the dataset into **80% training (436 rows)** and **20% testing (109 rows)** with `random_state=42`.
- **Feature Scaling:** Applied `StandardScaler` on numerical columns (`area`, `bedrooms`, `bathrooms`, `stories`, `parking`), fitting strictly on `X_train` and transforming `X_test` to prevent data leakage.

### 3. Model Training & Execution Time
- Trained a `LinearRegression` model from `sklearn.linear_model` on the preprocessed training set.
- Benchmarked exact training time using `time.perf_counter()` (completing in a few milliseconds via Ordinary Least Squares).

### 4. Model Evaluation & Visualization
- Evaluated predictions on `X_test` using **R² Score**, **Mean Absolute Error (MAE)**, and **Root Mean Squared Error (RMSE)**.
- Visualized model performance using:
  - **Actual vs. Predicted Scatter Plot** with an ideal `y = x` reference line.
  - **Regression Trend Plot** (`seaborn.regplot`) comparing standardized `area` against house `price`.

### 5. Coefficient Interpretation
- Extracted and ranked model coefficients (`model.coef_`) alongside the intercept (`model.intercept_`):
  - **Binary & One-Hot Features:** Represent the direct change in predicted price when switching from `0` to `1` (e.g., having `airconditioning` adds significant positive value, while `furnishingstatus_unfurnished` reduces predicted price relative to the `furnished` baseline).
  - **Standardized Numerical Features:** Represent the change in predicted price per 1-standard-deviation increase, showing `bathrooms` and `area` as the strongest numerical drivers of house price.

---

## Tech Stack
- **Python 3**
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

---

## How to Run
1. Place `Housing.csv` in the same directory as `Linear_regression.ipynb`.
2. Install required dependencies:
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
