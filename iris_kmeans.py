
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans

# Load Iris dataset
iris = load_iris()

# Select petal length and width
X = iris.data[:, 2:4]

# Apply K-Means clustering
model = KMeans(n_clusters=3, random_state=42, n_init=10)
model.fit(X)

# Get cluster labels
labels = model.labels_

# Display results
print("Iris Flower Classification")
print("Total flowers:", len(X))
print("Number of clusters:", len(set(labels)))

print("\nCluster counts:")
for i in range(3):
    print("Cluster", i + 1, ":", sum(labels == i))

# Visualize clusters
plt.scatter(X[:, 0], X[:, 1], c=labels)
plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("Iris Flower Clustering using K-Means")
plt.show()

