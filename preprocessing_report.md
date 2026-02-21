Customer Churn Prediction - Preprocessing Report

Project Overview
This report details the preprocessing steps applied to the customer churn dataset. The main goal is to clean, transform, and prepare the data for machine learning model training. Proper preprocessing ensures better model performance, reduces errors, and handles inconsistencies in the dataset.

Dataset: Custom churn dataset (500 records)  
Target variable: `churn` (binary)  
Key features: `tenure`, `monthlycharges`, `totalcharges`, `contract`, `paymentmethod`, `paperlessbilling`, etc.

## Data Loading
import pandas as pd

df = pd.read_csv("customer_churn.csv")
df.columns = df.columns.str.lower()  # convert all column names to lowercase
Dataset Shape: (500, n_features)
All column names converted to lowercase for consistency.

Initial Cleaning
•	Dropped customerid as it is a unique identifier and not useful for modeling.
•	Verified churn distribution to understand class balance.





Categorical Encoding
1. Label Encoding
•	Column: paperlessbilling
•	Converts binary categories (Yes/No) to numeric (0/1):
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df["paperlessbilling"] = le.fit_transform(df["paperlessbilling"])
2. One-Hot Encoding
•	Columns: contract, paymentmethod
•	Converts nominal categorical variables into dummy variables:
df = pd.get_dummies(df, columns=["contract", "paymentmethod"], drop_first=True)
•	drop_first=True avoids multicollinearity in models.

Feature Scaling
Min-Max Scaling
•	Scales values to range [0, 1] for monthlycharges:
from sklearn.preprocessing import MinMaxScaler
df["monthlycharges_minmax"] = MinMaxScaler().fit_transform(df[["monthlycharges"]])
Standard Scaling
•	Standardizes monthlycharges to zero mean and unit variance:
from sklearn.preprocessing import StandardScaler
df["monthlycharges_standard"] = StandardScaler().fit_transform(df[["monthlycharges"]])

Outlier Detection
1. IQR Method (for monthlycharges)
Q1 = df["monthlycharges"].quantile(0.25)
Q3 = df["monthlycharges"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
df = df[(df["monthlycharges"] >= lower) & (df["monthlycharges"] <= upper)]
2. Z-score Method (for tenure)
from scipy import stats
import numpy as np

z_scores = np.abs(stats.zscore(df["tenure"]))
df = df[z_scores < 3]
•	Ensures that extreme values do not bias the model.

Missing Values
•	Checked for missing values after preprocessing.
•	Dataset is clean; no further imputation required.

Visual Documentation
Churn Distribution:
Correlation Heatmap:
 
Summary
The preprocessing steps applied ensure:
1.	Column names are lowercase and consistent.
2.	Categorical features are converted to numeric values suitable for modeling.
3.	Numerical features are scaled using Min-Max and Standard Scaling.
4.	Outliers are detected and removed using IQR and Z-score methods.
5.	The dataset is ready for feature engineering and model training.


