# WEEK 2 - ASSIGNMENT 1
# Linear Regression - House Price Prediction

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# STEP 1: Load the Kaggle Housing Dataset

data = pd.read_csv("Week 2/Assignment-1-Linear-Regression/train.csv")

print("FIRST FIVE ROWS:")
print(data.head())

print("\nDATASET INFORMATION:")
data.info()

print("\nDATASET SHAPE:")
print(data.shape)

# STEP 2: Select Input Features and Target Variable

features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "BedroomAbvGr"
]

X = data[features]
y = data["SalePrice"]

print("\nSELECTED INPUT FEATURES:")
print(X.head())

print("\nTARGET VARIABLE:")
print(y.head())

# STEP 3: Check Missing Values

print("\nMISSING VALUES:")
print(X.isnull().sum())

# STEP 4: Split Dataset into Training and Testing Data

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTRAINING AND TESTING DATA:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

print("\nLINEAR REGRESSION DATA PREPARATION COMPLETED!")
# STEP 5: Create Linear Regression Model

model = LinearRegression()

# STEP 6: Train the Model

model.fit(X_train, y_train)

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")

# STEP 7: Predict House Prices

y_pred = model.predict(X_test)

print("\nACTUAL HOUSE PRICES:")
print(y_test.head(10).values)

print("\nPREDICTED HOUSE PRICES:")
print(y_pred[:10])
# STEP 8: Evaluate the Model using R2 Score

r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION:")
print("R2 SCORE:", r2)
print("R2 SCORE (%):", r2 * 100)
# STEP 9: Visualize Actual vs Predicted House Prices

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.6)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")

plt.title("Actual vs Predicted House Prices")

plt.savefig("actual_vs_predicted.png")

plt.show()