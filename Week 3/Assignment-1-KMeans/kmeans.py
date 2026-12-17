# WEEK 3 - ASSIGNMENT 1
# K-MEANS CLUSTERING ON IRIS DATASET

# STEP 1: Import Required Libraries

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# STEP 2: Load Iris Dataset

iris = load_iris()

data = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

print("FIRST FIVE ROWS:")
print(data.head())

print("\nDATASET SHAPE:")
print(data.shape)


# STEP 3: Standardize the Dataset

scaler = StandardScaler()

X_scaled = scaler.fit_transform(data)

print("\nDATA STANDARDIZATION COMPLETED!")


# STEP 4: Apply K-Means Clustering

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)


# STEP 5: Add Cluster Labels

data["Cluster"] = clusters

print("\nCLUSTER ASSIGNMENTS:")
print(data.head(10))


# STEP 6: Display Number of Flowers in Each Cluster

print("\nNUMBER OF FLOWERS IN EACH CLUSTER:")
print(data["Cluster"].value_counts().sort_index())


# STEP 7: Visualize the Clusters

plt.figure(figsize=(8, 6))

plt.scatter(
    data["petal length (cm)"],
    data["petal width (cm)"],
    c=clusters,
    cmap="viridis",
    s=50
)

plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")

plt.title("K-Means Clustering on Iris Dataset")

plt.savefig(
    "Week 3/Assignment-1-KMeans/kmeans_clusters.png"
)

plt.show()


# STEP 8: Save Clustered Dataset

data.to_csv(
    "Week 3/Assignment-1-KMeans/iris_clusters.csv",
    index=False
)

print("\nCLUSTERED DATASET SAVED SUCCESSFULLY!")

print("\nK-MEANS CLUSTERING COMPLETED SUCCESSFULLY!")