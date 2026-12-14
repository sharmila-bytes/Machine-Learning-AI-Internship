# Assignment 1: Load Dataset Using Pandas

# Import Pandas library
import pandas as pd

# Load the Titanic dataset
data = pd.read_csv("Week 1/Assignment-1-Pandas/Titanic-Dataset.csv")

# Display the first five rows
print("FIRST FIVE ROWS OF THE DATASET:")
print(data.head())

# Display dataset information
print("\nDATASET INFORMATION:")
print(data.info())

# Display basic statistical summary
print("\nBASIC STATISTICS:")
print(data.describe())

# Display number of rows and columns
print("\nDATASET SHAPE:")
print(data.shape)