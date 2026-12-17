# WEEK 3 - ASSIGNMENT 2
# PRINCIPAL COMPONENT ANALYSIS (PCA)

# STEP 1: Import Required Libraries

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# STEP 2: Load Iris Dataset

iris = load_iris()

data = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

print("FIRST FIVE ROWS:")
print(data.head())

print("\nORIGINAL DATASET SHAPE:")
print(data.shape)


# STEP 3: Standardize the Dataset

scaler = StandardScaler()

X_scaled = scaler.fit_transform(data)

print("\nDATA STANDARDIZATION COMPLETED!")


# STEP 4: Apply PCA

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

print("\nPCA APPLIED SUCCESSFULLY!")


# STEP 5: Display Reduced Dataset

pca_data = pd.DataFrame(
    X_pca,
    columns=["Principal Component 1", "Principal Component 2"]
)

print("\nREDUCED DATASET:")
print(pca_data.head())

print("\nREDUCED DATASET SHAPE:")
print(pca_data.shape)


# STEP 6: Display Explained Variance

print("\nEXPLAINED VARIANCE RATIO:")
print(pca.explained_variance_ratio_)

print("\nTOTAL EXPLAINED VARIANCE:")
print(sum(pca.explained_variance_ratio_) * 100, "%")


# STEP 7: Visualize PCA Results

plt.figure(figsize=(8, 6))

plt.scatter(
    pca_data["Principal Component 1"],
    pca_data["Principal Component 2"],
    c=iris.target,
    cmap="viridis",
    s=50
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title("PCA on Iris Dataset")

plt.savefig(
    "Week 3/Assignment-2-PCA/pca_visualization.png"
)

plt.show()


# STEP 8: Save Reduced Dataset

pca_data.to_csv(
    "Week 3/Assignment-2-PCA/iris_pca.csv",
    index=False
)

print("\nREDUCED DATASET SAVED SUCCESSFULLY!")

print("\nPCA COMPLETED SUCCESSFULLY!")