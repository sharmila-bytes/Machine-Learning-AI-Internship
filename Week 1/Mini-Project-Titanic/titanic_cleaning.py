# Mini Project 1: Titanic Survival Prediction
# Data Cleaning Project

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# Step 1: Load dataset
data = pd.read_csv("Week 1/Assignment-1-Pandas/Titanic-Dataset.csv")

print("ORIGINAL DATASET:")
print(data.head())

# Step 2: Display missing values
print("\nMISSING VALUES BEFORE CLEANING:")
print(data.isnull().sum())

# Step 3: Handle missing Age using median
data["Age"] = data["Age"].fillna(data["Age"].median())

# Step 4: Handle missing Embarked using mode
data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])

# Step 5: Drop Cabin column
data = data.drop("Cabin", axis=1)

# Step 6: Encode Sex using Label Encoding
label_encoder = LabelEncoder()
data["Sex"] = label_encoder.fit_transform(data["Sex"])

# Step 7: Encode Embarked using One-Hot Encoding
data = pd.get_dummies(data, columns=["Embarked"], dtype=int)

# Step 8: Display missing values after cleaning
print("\nMISSING VALUES AFTER CLEANING:")
print(data.isnull().sum())

# Step 9: Visualize Age distribution
plt.figure(figsize=(8, 5))
sns.histplot(data["Age"], bins=30, kde=True)

plt.title("Titanic Passenger Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")

plt.savefig("Week 1/Mini-Project-Titanic/age_distribution.png")
plt.show()

# Step 10: Save cleaned dataset
data.to_csv("Week 1/Mini-Project-Titanic/cleaned_titanic.csv", index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY!")
print("\nFINAL DATASET SHAPE:", data.shape)