import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


# Load dataset
data = pd.read_csv("D:\\Devops project\\ML\\EM\\em_customer_40.csv")
print(data.head())


# Input and original labels
x = data[["age", "spending_score"]]
y = data["customer_type"]


# Scaling
x_scaled = StandardScaler().fit_transform(x)


# EM model using Gaussian Mixture
model = GaussianMixture(n_components=2, random_state=42)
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
# This scatter plot shows clusters created by the EM algorithm using GMM.
# X-axis is Age and Y-axis is Spending Score.
# Each color represents one cluster.
# EM assigns data points to probabilistic groups instead of only hard distance groups.
# This plot helps us see how the two hidden customer groups are separated.
plt.scatter(data["age"], data["spending_score"], c=clusters, cmap="bwr")
plt.xlabel("Age")
plt.ylabel("Spending Score")
plt.title("EM Algorithm using Gaussian Mixture Model")
plt.colorbar(label="Cluster")
plt.grid(True)
plt.savefig("em_scatter_plot.png")
plt.pause(2)
plt.close()


# Theory
print("\nTheory:")
print("EM means Expectation-Maximization.")
print("It is used when data has hidden or missing information.")
print("E-step calculates expected hidden values.")
print("M-step updates model parameters to improve the result.")
print("These two steps repeat until the model becomes stable.")
print("Gaussian Mixture Model uses EM for clustering.")
print("Accuracy and confusion matrix are used here because true labels are given in our dataset.")
