# WEEK 2 - ASSIGNMENT 2
# LOGISTIC REGRESSION - TITANIC SURVIVAL PREDICTION

# STEP 1: Import Required Libraries

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


# STEP 2: Load Titanic Dataset

data = pd.read_csv("Week 1/Assignment-1-Pandas/Titanic-Dataset.csv")

print("FIRST FIVE ROWS:")
print(data.head())


# STEP 3: Display Dataset Information

print("\nDATASET INFORMATION:")
print(data.info())

print("\nDATASET SHAPE:")
print(data.shape)


# STEP 4: Select Input Features and Target Variable

features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked"
]

X = data[features]
y = data["Survived"]

print("\nSELECTED INPUT FEATURES:")
print(X.head())

print("\nTARGET VARIABLE:")
print(y.head())


# STEP 5: Identify Numerical and Categorical Features

numerical_features = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "Fare"
]

categorical_features = [
    "Sex",
    "Embarked"
]


# STEP 6: Handle Missing Values and Encode Categorical Data

numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numerical_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])


# STEP 7: Split Dataset into Training and Testing Data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTRAINING AND TESTING DATA:")
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)


# STEP 8: Create Logistic Regression Model

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])


# STEP 9: Train the Model

model.fit(X_train, y_train)

print("\nLOGISTIC REGRESSION MODEL TRAINED SUCCESSFULLY!")


# STEP 10: Predict Passenger Survival

y_pred = model.predict(X_test)

print("\nACTUAL SURVIVAL VALUES:")
print(y_test.head(10).values)

print("\nPREDICTED SURVIVAL VALUES:")
print(y_pred[:10])


# STEP 11: Evaluate Model Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION:")
print("ACCURACY SCORE:", accuracy)
print("ACCURACY PERCENTAGE:", accuracy * 100)


# STEP 12: Confusion Matrix

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))


# STEP 13: Classification Report

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))


print("\nTITANIC SURVIVAL PREDICTION COMPLETED SUCCESSFULLY!")