# Assignment 2: Handle Missing Data
# Using Mean and Median Imputation

import pandas as pd

# Load Titanic dataset
data = pd.read_csv("Week 1/Assignment-1-Pandas/Titanic-Dataset.csv")

# Display missing values
print("MISSING VALUES BEFORE IMPUTATION:")
print(data.isnull().sum())

# Calculate mean and median of Age
mean_age = data["Age"].mean()
median_age = data["Age"].median()

print("\nMean Age:", mean_age)
print("Median Age:", median_age)

# Create a copy for mean imputation
mean_data = data.copy()
mean_data["Age"] = mean_data["Age"].fillna(mean_age)

# Create a copy for median imputation
median_data = data.copy()
median_data["Age"] = median_data["Age"].fillna(median_age)

# Display missing values after imputation
print("\nMISSING VALUES AFTER MEAN IMPUTATION:")
print(mean_data["Age"].isnull().sum())

print("\nMISSING VALUES AFTER MEDIAN IMPUTATION:")
print(median_data["Age"].isnull().sum())

# Display final results
print("\nMEAN IMPUTATION - FIRST FIVE AGES:")
print(mean_data["Age"].head())

print("\nMEDIAN IMPUTATION - FIRST FIVE AGES:")
print(median_data["Age"].head())

print("\nMISSING DATA HANDLING COMPLETED!")