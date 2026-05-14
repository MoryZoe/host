import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


# Read dataset
data = pd.read_csv("customer_buy_product_40.csv")
print(data.head())


# Separate input and output
x = data[["age", "income", "student", "credit_rating"]]
y = data["buy_product"]


# Convert text columns into numbers
x = pd.get_dummies(x)
y = y.map({"No": 0, "Yes": 1})


# Train-test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)


# Create and train model
model = DecisionTreeClassifier(random_state=42)
model.fit(x_train, y_train)


# Prediction
train_pred = model.predict(x_train)
test_pred = model.predict(x_test)


# Accuracy
print("\nTraining Accuracy:", accuracy_score(y_train, train_pred) * 100)
print("Testing Accuracy:", accuracy_score(y_test, test_pred) * 100)


# Confusion matrix and scores
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_pred))

print("\nPrecision:", precision_score(y_test, test_pred) * 100)
print("Recall:", recall_score(y_test, test_pred) * 100)
print("F1 Score:", f1_score(y_test, test_pred) * 100)


# Plot explanation:
# This plot shows the full decision tree created by the model.
# Each box is a decision or final answer.
# The tree checks feature values like age, income, student, and credit rating.
# At the bottom leaf nodes, the model gives the final class: No or Yes.
plt.figure(figsize=(14, 8))
plot_tree(model, feature_names=x.columns, class_names=["No", "Yes"], filled=True)
plt.savefig("decision_tree_plot.png")
plt.show()


# Theory
print("\nTheory:")
print("Decision Tree is a classification algorithm.")
print("It predicts Yes or No by making decisions from the given features.")
print("Here the features are age, income, student status, and credit rating.")
print("Accuracy shows correct predictions.")
print("Confusion matrix shows actual vs predicted values.")
print("Precision, Recall, and F1 Score are classification performance measures.")
