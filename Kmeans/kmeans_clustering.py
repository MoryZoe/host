import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler


# Load dataset
data = pd.read_csv("D:\\Devops project\\ML\\Kmeans\\customer_kmeans_40.csv")
print(data.head())


# Input data and original labels
x = data[["age", "annual_income", "spending_score"]]
y = data["customer_type"]


# Scaling
x_scaled = StandardScaler().fit_transform(x)


# Plot explanation:
# The elbow plot helps us choose the best number of clusters K.
# X-axis shows different K values.
# Y-axis shows WCSS, which means within-cluster sum of squares.
# Lower WCSS means points are closer to their cluster centers.
# The best K is often near the bend or elbow of the graph.
wcss = []
k_values = [1, 2, 3, 4, 5, 6]

for k in k_values:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(x_scaled)
    wcss.append(model.inertia_)

plt.plot(k_values, wcss, marker="o")
plt.xlabel("Number of Clusters K")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.grid(True)
plt.savefig("kmeans_elbow_plot.png")
plt.pause(2)
plt.close()


# K-Means with K = 2
model = KMeans(n_clusters=2, random_state=42, n_init=10)
clusters = model.fit_predict(x_scaled)


# Match cluster numbers with original labels
if accuracy_score(y, clusters) < 0.5:
    clusters = 1 - clusters


# Evaluation
print("\nAccuracy:", accuracy_score(y, clusters) * 100)
print("\nConfusion Matrix:")
print(confusion_matrix(y, clusters))
print("\nPrecision:", precision_score(y, clusters) * 100)
print("Recall:", recall_score(y, clusters) * 100)
print("F1 Score:", f1_score(y, clusters) * 100)


# Plot explanation:
# This scatter plot shows the clusters created by K-Means.
# X-axis is Age and Y-axis is Spending Score.
# Each color represents one cluster assigned by the algorithm.
# This helps us visually check whether customers are grouped properly.
plt.scatter(data["age"], data["spending_score"], c=clusters, cmap="bwr")
plt.xlabel("Age")
plt.ylabel("Spending Score")
plt.title("K-Means Clustering")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.savefig("kmeans_scatter_plot.png")
plt.pause(2)
plt.close()


# Theory
print("\nTheory:")
print("K-Means is an unsupervised clustering algorithm.")
print("It groups similar data points into K clusters.")
print("K must be selected before training.")
print("The elbow method helps choose a good K value.")
print("Random centroids can give different results, so random_state is used.")
print("Accuracy and confusion matrix are calculated here only because true labels are present in our dataset.")
