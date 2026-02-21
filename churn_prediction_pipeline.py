"""
CUSTOMER CHURN PREDICTION PIPELINE
Author: Vinay
Dataset: Custom churn dataset (500 records)
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from scipy import stats

# LOAD DATA
df = pd.read_csv("customer_churn.csv")

# convert all column names to lowercase
df.columns = df.columns.str.lower()

print("Dataset Shape:", df.shape)
print(df.head())

# INITIAL CLEANING
# Drop customerid (not useful)
df.drop("customerid", axis=1, inplace=True)

# CHURN DISTRIBUTION
plt.figure(figsize=(5,4))
sns.countplot(x="churn", data=df)
plt.title("Churn Distribution")
plt.savefig("churn_distribution.png")
plt.show()

# CATEGORICAL ENCODING
# Label Encoding (Binary column)
le = LabelEncoder()
df["paperlessbilling"] = le.fit_transform(df["paperlessbilling"])

# One-Hot Encoding (Nominal columns)
df = pd.get_dummies(df, columns=["contract", "paymentmethod"], drop_first=True)

# FEATURE SCALING
# MinMax Scaling
minmax = MinMaxScaler()
df["monthlycharges_minmax"] = minmax.fit_transform(df[["monthlycharges"]])

# Standard Scaling
scaler = StandardScaler()
df["monthlycharges_standard"] = scaler.fit_transform(df[["monthlycharges"]])

# OUTLIER DETECTION
# IQR Method (monthlycharges)
Q1 = df["monthlycharges"].quantile(0.25)
Q3 = df["monthlycharges"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df["monthlycharges"] >= lower) &
        (df["monthlycharges"] <= upper)]

# Z-score Method (tenure)
z_scores = np.abs(stats.zscore(df["tenure"]))
df = df[z_scores < 3]

# FEATURE ENGINEERING (5+ FEATURES)
# Customer Lifetime Value
df["clv"] = df["monthlycharges"] * df["tenure"]

# Avg Monthly Spend
df["avgspend"] = df["totalcharges"] / (df["tenure"] + 1)

# Payment Ratio
df["paymentratio"] = df["totalcharges"] / (df["monthlycharges"] + 1)

# Tenure Group
df["tenuregroup"] = pd.cut(
    df["tenure"],
    bins=[0,12,24,48,100],
    labels=["new","short","mid","long"]
)

df = pd.get_dummies(df, columns=["tenuregroup"], drop_first=True)

# High Value Customer Flag
df["highvaluecustomer"] = np.where(df["clv"] > df["clv"].median(), 1, 0)

# FEATURE SELECTION
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm")
plt.title("Correlation Matrix")
plt.savefig("correlation_heatmap.png")
plt.show()

# MODEL TRAINING
X = df.drop("churn", axis=1)
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# COMPLETE PIPELINE
numeric_features = ["tenure", "monthlycharges", "totalcharges"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop="first"),
         [col for col in X.columns if col.startswith("contract") or col.startswith("paymentmethod")])
    ],
    remainder="passthrough"
)

pipeline = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

# TRAIN AND EVALUATE PIPELINE
pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)
probabilities = pipeline.predict_proba(X_test)[:,1]

print("\nPipeline MODEL PERFORMANCE")
print("Accuracy:", accuracy_score(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, probabilities))
print("\nClassification Report:\n")
print(classification_report(y_test, predictions))

# Confusion Matrix
cm = confusion_matrix(y_test, predictions)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, probabilities)
plt.plot(fpr, tpr, label="ROC Curve")
plt.plot([0,1], [0,1], linestyle="--")
plt.legend()
plt.title("ROC Curve")
plt.savefig("roc_curve.png")
plt.show()

print("\nProject Completed Successfully.")
