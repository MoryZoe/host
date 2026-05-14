import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree


# Load custom Titanic-like dataset
data = pd.read_csv("D:\\Devops project\\ML\\randomforest\\titanic_custom_40.csv")
print(data.head())


# Convert sex to numbers
data["sex"] = data["sex"].map({"male": 0, "female": 1})


# Input and output
x = data[["passenger_class", "sex", "age", "fare", "siblings_spouses", "parents_children"]]
y = data["survived"]


# Train-test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)


# Random Forest Classification
model = RandomForestClassifier(n_estimators=10, random_state=42)
model.fit(x_train, y_train)


# Prediction
y_pred = model.predict(x_test)


# Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred) * 100)
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nPrecision:", precision_score(y_test, y_pred) * 100)
print("Recall:", recall_score(y_test, y_pred) * 100)
print("F1 Score:", f1_score(y_test, y_pred) * 100)


# Sample prediction
sample = pd.DataFrame([[3, 0, 25, 8.05, 0, 0]], columns=x.columns)
result = model.predict(sample)
print("\nSample Prediction:", "Survived" if result[0] == 1 else "Not Survived")


# Plot explanation:
# Random Forest contains many decision trees.
# This plot shows only one tree from the forest to keep the graph simple.
# Each box shows a condition used by that tree.
# Leaf nodes show the final prediction: Not Survived or Survived.
# The complete Random Forest makes prediction by combining many such trees.
plt.figure(figsize=(16, 9))
plot_tree(
    model.estimators_[0],
    feature_names=x.columns,
    class_names=["Not Survived", "Survived"],
    filled=True,
)
plt.title("One Decision Tree from Random Forest")
plt.savefig("random_forest_classification_tree.png")
plt.show()


print("\nTheory:")
print("Random Forest uses many decision trees together.")
print("For classification, it predicts the class selected by most trees.")
print("Here it predicts whether a passenger survived or not.")
