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


# Task 4: Binary Classification with Logistic Regression

## Overview
This project implements a binary classification pipeline using **Logistic Regression** on the Breast Cancer Wisconsin dataset (`data.csv`) to classify tumors as **Benign (`0`)** or **Malignant (`1`)**. The workflow covers data cleaning, stratified train-test splitting, feature standardization, model training, performance evaluation, and decision threshold tuning using the sigmoid probability curve.

---

## Dataset Summary
* **Source File:** `data.csv`
* **Dimensions:** 569 samples × 33 original columns (30 predictive features after cleaning)
* **Target Distribution:**
  * **Benign (`0`):** 357 samples (~62.7%)
  * **Malignant (`1`):** 212 samples (~37.3%)

---

## Workflow & Methodology

1. **Data Preprocessing**
   * Dropped `Unnamed: 32` (all 569 values `NaN`) and `id` (non-predictive identifier).
   * Encoded the categorical `diagnosis` target column into binary integers (`M` → `1`, `B` → `0`).

2. **Train-Test Split & Feature Scaling**
   * Split the dataset into **80% training (455 samples)** and **20% testing (114 samples)** using `stratify=y` and `random_state=42` to preserve class proportions.
   * Applied `StandardScaler` fit strictly on `X_train` and transformed both `X_train` and `X_test` to prevent data leakage.

3. **Model Training**
   * Trained a `LogisticRegression(random_state=42)` classifier from `scikit-learn` on the standardized feature set.

4. **Model Evaluation (Default Threshold = 0.5)**
   * Evaluated predictions using a Confusion Matrix, Classification Report (Precision, Recall, F1-Score), and ROC-AUC score.

5. **Sigmoid Function & Threshold Tuning**
   * Analyzed how the sigmoid function $\sigma(z) = \frac{1}{1 + e^{-z}}$ maps raw linear scores $z = w \cdot x + b$ into probabilities between $0$ and $1$.
   * Tested thresholds across `[0.2, 0.3, 0.4, 0.5, 0.6, 0.7]` to minimize False Negatives (missed malignant diagnoses).

---

## Results & Metrics

### Default Threshold (`0.5`) Performance
| Metric | Benign (`0`) | Malignant (`1`) | Overall / Macro |
| :--- | :---: | :---: | :---: |
| **Precision** | 0.96 | 0.9750 | 0.97 |
| **Recall** | 0.99 | 0.9286 | 0.96 |
| **F1-Score** | 0.97 | 0.9512 | 0.96 |
| **Accuracy** | — | — | **96.49%** (110/114) |
| **ROC-AUC** | — | — | **0.9960** |

### Threshold Tuning Comparison (Malignant Class)
| Threshold | Precision | Recall | F1-Score | False Negatives |
| :---: | :---: | :---: | :---: | :---: |
| `0.2` | 0.9111 | 0.9762 | 0.9425 | 1 |
| **`0.3` (Optimal)** | **0.9762** | **0.9762** | **0.9762** | **1** |
| `0.4` | 0.9756 | 0.9524 | 0.9639 | 2 |
| `0.5` (Default) | 0.9750 | 0.9286 | 0.9512 | 3 |
| `0.6` | 1.0000 | 0.9048 | 0.9500 | 4 |
| `0.7` | 1.0000 | 0.9048 | 0.9500 | 4 |

**Key Takeaway:** Lowering the classification threshold from `0.5` to **`0.3`** reduced False Negatives from **3 down to 1**, boosting Malignant Recall from **92.86% to 97.62%** while maintaining **97.62% Precision** (Confusion Matrix: `[[71, 1], [1, 41]]`).

---

## Tech Stack
* **Language:** Python 3
* **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`

##




# Task 5: Decision Tree & Random Forest Classification

This project applies **Decision Tree** and **Random Forest** classifiers to the Heart Disease dataset (`heart.csv`) to predict the presence of heart disease, analyze overfitting, interpret feature importances, and evaluate generalization using cross-validation.

---

## Files in This Folder
* `heart.csv` — Heart Disease dataset (13 clinical features + `target`).
* `Decision_tree.ipynb` — Data preprocessing, duplicate removal, Decision Tree training, visualization, and depth/overfitting analysis.
* `Random_forest.ipynb` — Random Forest training, feature importance analysis, and 5-fold Stratified Cross-Validation.

---

## Data Preprocessing
* **Missing Values:** None (`0` across all 14 columns).
* **Encoding:** All features are already numerically encoded; no columns were dropped.
* **Duplicate Removal:** Found and removed **723 duplicate rows** out of 1,025, leaving **302 unique records**. Removing duplicates before splitting prevents data leakage between training and test sets.
* **Train/Test Split:** 80% training / 20% testing (`stratify=y`, `random_state=42`).
* **Scaling:** Not required for tree-based models, since splits are based on feature thresholds rather than distances.

---

## Model Results

### 1. Decision Tree Classifier
* Unconstrained trees quickly memorize the training data (**100% train accuracy** vs. **~80.33% test accuracy**), showing clear overfitting.
* Controlling `max_depth` helps balance bias and variance, making the tree simpler and better at generalizing.

### 2. Random Forest Classifier (`n_estimators=100`, `random_state=42`)
* **Train Accuracy:** `1.0000` (100.00%)
* **Single-Split Test Accuracy:** `0.7541` (75.41%)
* **5-Fold Stratified Cross-Validation:**
  * Fold Accuracies: `[0.7869, 0.8033, 0.8333, 0.8833, 0.8167]`
  * **Mean CV Accuracy:** **`0.8247` (82.47%)**
  * **Standard Deviation:** `0.0331`

---

## Top Feature Importances (Random Forest)
| Rank | Feature | Importance |
| :--- | :--- | :--- |
| 1 | `cp` (Chest Pain Type) | `0.1740` |
| 2 | `thalach` (Max Heart Rate) | `0.1316` |
| 3 | `ca` (Major Vessels) | `0.1057` |
| 4 | `oldpeak` (ST Depression) | `0.0966` |
| 5 | `thal` (Thalassemia) | `0.0904` |
| 6 | `age` | `0.0830` |

*(Lowest contributing features: `slope` `0.0298`, `restecg` `0.0243`, `fbs` `0.0112`.)*

---

## Which Model Is Better for This Dataset and Why?

**Random Forest is the better model overall for this dataset.**

* **Higher reliable accuracy:** While the single test split happened to score lower for Random Forest (`75.41%` vs. `80.33%`), that is due to having only **61 samples** in the test set after removing duplicates. Using **5-fold Stratified Cross-Validation** gives a much more trustworthy picture—Random Forest achieved an average accuracy of **82.47% ± 3.31%**.
* **Reduced overfitting & lower variance:** A single Decision Tree is sensitive to small changes in the training data and easily memorizes noise. Random Forest averages predictions across 100 trees built on random subsets of data and features, making it more stable and better at generalizing to unseen patients.
* **When to still use a Decision Tree:** If you need a fully interpretable, step-by-step flowchart that a doctor or stakeholder can read easily, a pruned Decision Tree (`max_depth` tuned) is simpler to explain.
