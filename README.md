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
