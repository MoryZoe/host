import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


# Load dataset
data = pd.read_csv("customer_purchase_40.csv")
print(data.head())


# Missing values
print("\nMissing values:")
print(data.isnull().sum())
data["age"] = data["age"].fillna(data["age"].mean())
data["annual_income"] = data["annual_income"].fillna(data["annual_income"].mean())
data["spending_score"] = data["spending_score"].fillna(data["spending_score"].mean())


# Plot explanation:
# This scatter plot shows the original customer data before applying KNN.
# X-axis is Age and Y-axis is Spending Score.
# Green points are customers who purchased the product.
# Red points are customers who did not purchase the product.
# This helps us visually see whether both classes form separate groups.
yes = data[data["purchase"] == "Yes"]
no = data[data["purchase"] == "No"]

plt.scatter(yes["age"], yes["spending_score"], color="green", label="Yes")
plt.scatter(no["age"], no["spending_score"], color="red", label="No")
plt.xlabel("Age")
plt.ylabel("Spending Score")
plt.title("Customer Purchase Scatter Plot")
plt.legend()
plt.savefig("knn_scatter_plot.png")
plt.show()


# Input and output
x = data[["age", "annual_income", "spending_score"]]
y = data["purchase"].map({"No": 0, "Yes": 1})


# Scaling
x = StandardScaler().fit_transform(x)


# Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, random_state=10, stratify=y
)


# Try different K values
k_values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
train_accuracy = []
test_accuracy = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    model.fit(x_train, y_train)

    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)

    train_accuracy.append(accuracy_score(y_train, train_pred))
    test_accuracy.append(accuracy_score(y_test, test_pred))

    print("K =", k, " Training Accuracy =", train_accuracy[-1] * 100,
          " Testing Accuracy =", test_accuracy[-1] * 100)


# Best K
best_k = k_values[test_accuracy.index(max(test_accuracy))]
print("\nBest K:", best_k)


# Final model using best K
model = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

print("\nFinal Accuracy:", accuracy_score(y_test, y_pred) * 100)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nPrecision:", precision_score(y_test, y_pred) * 100)
print("Recall:", recall_score(y_test, y_pred) * 100)
print("F1 Score:", f1_score(y_test, y_pred) * 100)


# Plot explanation:
# This graph shows how K value affects KNN performance.
# X-axis contains different K values.
# Y-axis shows accuracy.
# Training accuracy shows how well the model works on training data.
# Testing accuracy shows how well the model works on unseen test data.
# The best K is usually the one with high testing accuracy.
plt.plot(k_values, train_accuracy, marker="o", label="Training Accuracy")
plt.plot(k_values, test_accuracy, marker="o", label="Testing Accuracy")
plt.xlabel("K Value")
plt.ylabel("Accuracy")
plt.title("KNN Accuracy for Different K Values")
plt.legend()
plt.grid(True)
plt.savefig("knn_accuracy_plot.png")
plt.show()


# Theory
print("\nTheory:")
print("KNN means K-Nearest Neighbors.")
print("It predicts the class by checking nearby data points.")
print("Euclidean distance is used to measure nearness.")
print("Scaling is important because KNN depends on distance.")
print("Small K can change quickly with noise.")
print("Large K is smoother but may reduce accuracy.")
print("Best K is selected from the highest testing accuracy.")
