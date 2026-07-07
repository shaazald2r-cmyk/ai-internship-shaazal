"""
PKCERT AI & Software Development Internship
Task 04 - NumPy & Pandas for Data Analysis
Part C: Data Analysis Mini Project (30 Marks)

Dataset: Titanic passenger dataset (titanic.csv)
"""

import pandas as pd
import numpy as np

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 15)

print("=" * 70)
print("PART C: MINI PROJECT - TITANIC DATA ANALYSIS")
print("=" * 70)

# -----------------------------------------------------------------------
# 1. Load the dataset
# -----------------------------------------------------------------------
df = pd.read_csv("titanic.csv")

print("\n--- 1. Initial Data Overview ---\n")
print("Shape of dataset (rows, columns):", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nColumn data types:\n", df.dtypes)
print("\nMissing values per column:\n", df.isnull().sum())

# -----------------------------------------------------------------------
# 2. Data cleaning
# -----------------------------------------------------------------------
print("\n--- 2. Data Cleaning ---\n")

df_clean = df.copy()

# Age: fill missing values with the median age (robust to outliers)
median_age = df_clean["Age"].median()
df_clean["Age"] = df_clean["Age"].fillna(median_age)
print(f"Filled {df['Age'].isnull().sum()} missing 'Age' values with median: {median_age}")

# Embarked: fill missing values with the most frequent port (mode)
mode_embarked = df_clean["Embarked"].mode()[0]
df_clean["Embarked"] = df_clean["Embarked"].fillna(mode_embarked)
print(f"Filled {df['Embarked'].isnull().sum()} missing 'Embarked' values with mode: '{mode_embarked}'")

# Cabin: too many missing values (>75%) to impute meaningfully;
# create a binary indicator instead of dropping the column outright
df_clean["Has_Cabin"] = df_clean["Cabin"].notnull().astype(int)
df_clean = df_clean.drop(columns=["Cabin"])
print("Dropped 'Cabin' column (77% missing); replaced with binary 'Has_Cabin' indicator")

# Drop columns that carry no analytical value for this project
df_clean = df_clean.drop(columns=["Ticket", "Name", "PassengerId"])
print("Dropped 'Ticket', 'Name', 'PassengerId' (identifiers, not useful for aggregate analysis)")

# Check for duplicate rows
duplicates = df_clean.duplicated().sum()
df_clean = df_clean.drop_duplicates()
print(f"Removed {duplicates} duplicate row(s)")

print("\nMissing values after cleaning:\n", df_clean.isnull().sum())
print("\nShape after cleaning:", df_clean.shape)

# -----------------------------------------------------------------------
# 3. Summary statistics
# -----------------------------------------------------------------------
print("\n--- 3. Summary Statistics ---\n")

print("Numerical summary:\n", df_clean.describe())
print("\nCategorical summary:\n", df_clean.describe(include=["object", "str"]))

overall_survival_rate = df_clean["Survived"].mean() * 100
print(f"\nOverall survival rate: {overall_survival_rate:.2f}%")

# -----------------------------------------------------------------------
# 4. Exploratory Data Analysis
# -----------------------------------------------------------------------
print("\n--- 4. Exploratory Data Analysis ---\n")

# Survival rate by sex
survival_by_sex = df_clean.groupby("Sex")["Survived"].mean() * 100
print("Survival rate by sex (%):\n", survival_by_sex.round(2))

# Survival rate by passenger class
survival_by_class = df_clean.groupby("Pclass")["Survived"].mean() * 100
print("\nSurvival rate by passenger class (%):\n", survival_by_class.round(2))

# Survival rate by sex AND class
survival_by_sex_class = df_clean.groupby(["Pclass", "Sex"])["Survived"].mean() * 100
print("\nSurvival rate by class and sex (%):\n", survival_by_sex_class.round(2))

# Age distribution by survival outcome
age_by_survival = df_clean.groupby("Survived")["Age"].mean()
print("\nAverage age by survival outcome:\n", age_by_survival.round(2))

# Fare distribution by class
fare_by_class = df_clean.groupby("Pclass")["Fare"].agg(["mean", "median", "max"])
print("\nFare statistics by class:\n", fare_by_class.round(2))

# Family size feature and its effect on survival
df_clean["Family_Size"] = df_clean["SibSp"] + df_clean["Parch"] + 1
df_clean["Is_Alone"] = (df_clean["Family_Size"] == 1).astype(int)
survival_alone_vs_family = df_clean.groupby("Is_Alone")["Survived"].mean() * 100
print("\nSurvival rate: alone (1) vs with family (0), in %:\n", survival_alone_vs_family.round(2))

# Cabin indicator vs survival
survival_by_cabin = df_clean.groupby("Has_Cabin")["Survived"].mean() * 100
print("\nSurvival rate by cabin recorded (1) vs not (0), in %:\n", survival_by_cabin.round(2))

# Embarkation port vs survival
survival_by_embarked = df_clean.groupby("Embarked")["Survived"].mean() * 100
print("\nSurvival rate by port of embarkation (%):\n", survival_by_embarked.round(2))

# Correlation matrix (numeric columns only)
numeric_df = df_clean.select_dtypes(include=[np.number])
print("\nCorrelation matrix (numeric features):\n", numeric_df.corr().round(2))

# Save cleaned dataset for reference
df_clean.to_csv("titanic_cleaned.csv", index=False)
print("\nCleaned dataset saved to 'titanic_cleaned.csv'")

print("\n" + "=" * 70)
print("END OF PART C")
print("=" * 70)
