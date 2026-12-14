# Assignment 3: Encoding Categorical Variables

import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

# Load Titanic dataset
data = pd.read_csv("Week 1/Assignment-1-Pandas/Titanic-Dataset.csv")

# Handle missing values in Embarked
data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])

# Display original columns
print("ORIGINAL SEX COLUMN:")
print(data["Sex"].head())

print("\nORIGINAL EMBARKED COLUMN:")
print(data["Embarked"].head())

# Label Encoding
label_encoder = LabelEncoder()
data["Sex_Encoded"] = label_encoder.fit_transform(data["Sex"])

print("\nAFTER LABEL ENCODING:")
print(data[["Sex", "Sex_Encoded"]].head())

# One-Hot Encoding
onehot_encoder = OneHotEncoder(sparse_output=False)

embarked_encoded = onehot_encoder.fit_transform(data[["Embarked"]])

# Convert into DataFrame
encoded_df = pd.DataFrame(
    embarked_encoded,
    columns=onehot_encoder.get_feature_names_out(["Embarked"])
)

print("\nAFTER ONE-HOT ENCODING:")
print(encoded_df.head())

print("\nENCODING COMPLETED SUCCESSFULLY!")