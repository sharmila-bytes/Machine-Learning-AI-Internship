# WEEK 3 - MINI PROJECT 3
# IRIS FLOWER CLUSTERING USING K-MEANS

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

data["True Species"] = [
    iris.target_names[i] for i in iris.target
]

print("FIRST FIVE ROWS:")
print(data.head())

print("\nDATASET SHAPE:")
print(data.shape)


# STEP 3: Select Input Features

X = data[iris.feature_names]

print("\nINPUT FEATURES:")
print(X.head())


# STEP 4: Standardize the Dataset

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nDATA STANDARDIZATION COMPLETED!")


# STEP 5: Apply K-Means Clustering (K=3)

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

predicted_clusters = kmeans.fit_predict(X_scaled)

print("\nK-MEANS CLUSTERING COMPLETED!")


# STEP 6: Compare Predicted Clusters with True Labels

data["Predicted Cluster"] = predicted_clusters

print("\nTRUE SPECIES AND PREDICTED CLUSTERS:")
print(
    data[["True Species", "Predicted Cluster"]].head(15)
)


# STEP 7: Display Cluster Comparison Table

comparison = pd.crosstab(
    data["True Species"],
    data["Predicted Cluster"]
)

print("\nCLUSTER COMPARISON TABLE:")
print(comparison)


# STEP 8: Display Number of Flowers in Each Cluster

print("\nNUMBER OF FLOWERS IN EACH CLUSTER:")
print(data["Predicted Cluster"].value_counts().sort_index())


# STEP 9: Visualize True Labels and Predicted Clusters

plt.figure(figsize=(14, 6))


# Actual Flower Species

plt.subplot(1, 2, 1)

plt.scatter(
    data["petal length (cm)"],
    data["petal width (cm)"],
    c=iris.target,
    cmap="viridis",
    s=50
)

plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.title("Actual Iris Flower Species")


# Predicted K-Means Clusters

plt.subplot(1, 2, 2)

plt.scatter(
    data["petal length (cm)"],
    data["petal width (cm)"],
    c=predicted_clusters,
    cmap="viridis",
    s=50
)

plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.title("Predicted K-Means Clusters")

plt.tight_layout()

plt.savefig(
    "Week 3/Mini-Project-Iris-Clustering/iris_clusters_comparison.png"
)

plt.show()


# STEP 10: Save Clustering Results

data.to_csv(
    "Week 3/Mini-Project-Iris-Clustering/iris_clustering_results.csv",
    index=False
)

print("\nCLUSTERING RESULTS SAVED SUCCESSFULLY!")

print("\nIRIS FLOWER CLUSTERING MINI PROJECT COMPLETED!")