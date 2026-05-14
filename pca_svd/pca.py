import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# Load dataset
data = pd.read_csv("student_scores_40.csv")
print(data.head())


# Input data
x = data[["math", "science", "english", "computer", "study_hours"]]
y = data["group"]


# Scaling
x_scaled = StandardScaler().fit_transform(x)


# Covariance matrix
cov_matrix = np.cov(x_scaled.T)
print("\nCovariance Matrix:")
print(cov_matrix)


# PCA
pca = PCA(n_components=2)
x_pca = pca.fit_transform(x_scaled)

print("\nPCA Components:")
print(pca.components_)

print("\nExplained Variance:")
print(pca.explained_variance_)

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)


# Plot explanation:
# This scatter plot shows the dataset after PCA reduces features to 2 components.
# X-axis is Principal Component 1.
# Y-axis is Principal Component 2.
# The color shows the student group.
# If groups are separated, PCA has kept useful information from the original features.
plt.scatter(x_pca[:, 0], x_pca[:, 1], c=y, cmap="bwr")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Visualization")
plt.colorbar(label="Group")
plt.grid(True)
plt.savefig("pca_scatter_plot.png")
plt.pause(2)
plt.close()


# Plot explanation:
# This bar plot shows how much information each principal component contains.
# X-axis shows PC1 and PC2.
# Y-axis shows explained variance ratio.
# A taller bar means that component keeps more information from the original data.
plt.bar(["PC1", "PC2"], pca.explained_variance_ratio_)
plt.xlabel("Principal Components")
plt.ylabel("Explained Variance Ratio")
plt.title("PCA Explained Variance")
plt.grid(True)
plt.savefig("pca_variance_plot.png")
plt.pause(2)
plt.close()


# Theory
print("\nTheory:")
print("PCA means Principal Component Analysis.")
print("PCA reduces many features into fewer important components.")
print("It keeps maximum information using variance.")
print("Covariance matrix shows relation between features.")
