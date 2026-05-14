import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# Load dataset
data = pd.read_csv("student_scores_40.csv")
print(data.head())


# Input data
x = data[["math", "science", "english", "computer", "study_hours"]]


# Scaling
x_scaled = StandardScaler().fit_transform(x)


# SVD
u, s, vt = np.linalg.svd(x_scaled)

print("\nSVD U Matrix Shape:")
print(u.shape)

print("\nSVD Singular Values:")
print(s)

print("\nSVD VT Matrix:")
print(vt)


# Plot explanation:
# This plot shows the singular values produced by SVD.
# X-axis is the index number of each singular value.
# Y-axis is the singular value size.
# Larger singular values represent more important directions in the data.
# Quickly decreasing values mean most information is present in the first few directions.
plt.plot(s, marker="o")
plt.xlabel("Index")
plt.ylabel("Singular Value")
plt.title("SVD Singular Values")
plt.grid(True)
plt.savefig("svd_singular_values_plot.png")
plt.pause(2)
plt.close()


# Theory
print("\nTheory:")
print("SVD means Singular Value Decomposition.")
print("SVD breaks a matrix into U, S, and VT matrices.")
print("Singular values show the importance of each direction in the data.")
print("SVD is also used internally for PCA.")
