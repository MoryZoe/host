import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# Load dataset
data = pd.read_csv("D:\\Devops project\\ML\\SVM\\customer_svm_40.csv")
print(data.head())


# Input and output
x = data[["age", "spending_score"]]
y = data["purchase"].map({"No": 0, "Yes": 1})


# Scaling
scaler = StandardScaler()
x = scaler.fit_transform(x)


# Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, random_state=42
)


# Linear SVM model
model = SVC(kernel="linear")
model.fit(x_train, y_train)


# Prediction
y_pred = model.predict(x_test)


# Performance
print("\nAccuracy:", accuracy_score(y_test, y_pred) * 100)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nPrecision:", precision_score(y_test, y_pred) * 100)
print("Recall:", recall_score(y_test, y_pred) * 100)
print("F1 Score:", f1_score(y_test, y_pred) * 100)


# Plot explanation:
# This scatter plot shows the Linear SVM decision boundary.
# Red points are customers who will not purchase.
# Green points are customers who will purchase.
# The blue line is the hyperplane, which separates the two classes.
# The black dashed lines are margins.
# SVM tries to keep these margins as wide as possible.
plt.figure(figsize=(8, 6))

plt.scatter(x_train[y_train == 0, 0], x_train[y_train == 0, 1], color="red", label="No")
plt.scatter(x_train[y_train == 1, 0], x_train[y_train == 1, 1], color="green", label="Yes")

w = model.coef_[0]
b = model.intercept_[0]

x_points = np.linspace(x[:, 0].min() - 1, x[:, 0].max() + 1, 100)
hyperplane = -(w[0] * x_points + b) / w[1]
margin1 = -(w[0] * x_points + b - 1) / w[1]
margin2 = -(w[0] * x_points + b + 1) / w[1]

plt.plot(x_points, hyperplane, color="blue", label="Hyperplane")
plt.plot(x_points, margin1, "k--", label="Margin")
plt.plot(x_points, margin2, "k--")

plt.xlabel("Age scaled")
plt.ylabel("Spending Score scaled")
plt.title("Linear SVM Hyperplane and Margin")
plt.legend()
plt.grid(True)
plt.savefig("svm_hyperplane_plot.png")
plt.show()


# Theory
print("\nTheory:")
print("SVM means Support Vector Machine.")
print("Linear SVM separates two classes using a straight line called hyperplane.")
print("Margins are parallel lines around the hyperplane.")
print("SVM tries to keep the margin as large as possible.")
print("Here SVM predicts whether a customer will purchase or not.")
