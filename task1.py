import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.cluster import KMeans

dataset = pd.read_csv("social-media.csv")
feature_data=dataset[["visit_score", "spending_rank"]]

model = KMeans(n_clusters=5, random_state=42, n_init=10)

model.fit(feature_data)

cluster_labels = model.predict(feature_data)

print("K-Means clustering completed successfully")
print("-----------------------------------------------")
print("Sample\t Predicted Cluster")
print("-----------------------------------------------")

for i in range(20):
    print(i, "\t", cluster_labels[i])

plt.figure(figsize=(10, 6))
plt.scatter(
    feature_data["visit_score"],
    feature_data["spending_rank"],
    c=cluster_labels,
    cmap="viridis",
    edgecolors="k",
    s=60,
)

centers = model.cluster_centers_
plt.scatter(
    centers[:, 0],
    centers[:, 1],
    c="red",
    marker="X",
    s=200,
    label="Centroids",
)

plt.title("K-Means Clustering (Iris Dataset)")
plt.xlabel("visit_score")
plt.ylabel("spending_rank")
print("\nCluster Centers:")
print(model.cluster_centers_)
plt.legend()
plt.tight_layout()
plt.show()