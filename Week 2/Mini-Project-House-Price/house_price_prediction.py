# WEEK 2 - MINI PROJECT 2
# HOUSE PRICE PREDICTION USING LINEAR REGRESSION

# STEP 1: Import Required Libraries

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error


# STEP 2: Load House Prices Dataset

data = pd.read_csv(
    "Week 2/Assignment-1-Linear-Regression/train.csv"
)

print("FIRST FIVE ROWS:")
print(data.head())

print("\nDATASET SHAPE:")
print(data.shape)


# STEP 3: Select Input Features and Target Variable

features = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "BedroomAbvGr"
]

X = data[features]

y = data["SalePrice"]

print("\nINPUT FEATURES:")
print(X.head())

print("\nTARGET VARIABLE:")
print(y.head())


# STEP 4: Split Dataset into Training and Testing Data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAINING DATA SHAPE:", X_train.shape)
print("TESTING DATA SHAPE:", X_test.shape)


# STEP 5: Create Linear Regression Model

model = LinearRegression()


# STEP 6: Train the Model

model.fit(X_train, y_train)

print("\nLINEAR REGRESSION MODEL TRAINED SUCCESSFULLY!")


# STEP 7: Predict House Prices

y_pred = model.predict(X_test)

print("\nACTUAL HOUSE PRICES:")
print(y_test.head(10).values)

print("\nPREDICTED HOUSE PRICES:")
print(y_pred[:10])


# STEP 8: Evaluate Model using R2 Score

r2 = r2_score(y_test, y_pred)

print("\nMODEL EVALUATION:")
print("R2 SCORE:", r2)
print("R2 SCORE (%):", r2 * 100)


# STEP 9: Calculate Mean Absolute Error

mae = mean_absolute_error(y_test, y_pred)

print("\nMEAN ABSOLUTE ERROR:")
print(mae)


# STEP 10: Save Actual and Predicted Prices

results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

results.to_csv(
    "Week 2/Mini-Project-House-Price/house_price_predictions.csv",
    index=False
)

print("\nPREDICTIONS SAVED SUCCESSFULLY!")


# STEP 11: Plot Actual vs Predicted House Prices

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.6)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")

plt.title("House Price Prediction: Actual vs Predicted")

plt.savefig(
    "Week 2/Mini-Project-House-Price/actual_vs_predicted.png"
)

plt.show()


print("\nHOUSE PRICE PREDICTION MINI PROJECT COMPLETED!")