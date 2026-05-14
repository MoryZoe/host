import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("adaboost_customer_40.csv")
print(data.head())


# Input and output
x = data[["age", "income", "visits", "cart_items"]]
y = data["buy_product"].map({"No": 0, "Yes": 1})


# Split data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)


# AdaBoost model
model = AdaBoostClassifier(n_estimators=20, random_state=42)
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


# Plot explanation:
# This scatter plot shows customer data used for AdaBoost classification.
# X-axis is Age and Y-axis is Website Visits.
# The color represents the target class.
# Color 0 means the customer did not buy the product.
# Color 1 means the customer bought the product.
# This helps us see how buying behavior changes with age and visits.
plt.scatter(data["age"], data["visits"], c=y, cmap="bwr")
plt.xlabel("Age")
plt.ylabel("Website Visits")
plt.title("AdaBoost Customer Data")
plt.colorbar(label="0 = No, 1 = Yes")
plt.grid(True)
plt.savefig("adaboost_scatter_plot.png")
plt.pause(2)
plt.close()


# Sample prediction
sample = pd.DataFrame([[28, 35000, 5, 3]], columns=x.columns)
result = model.predict(sample)
print("\nSample Prediction:", "Buy Product" if result[0] == 1 else "Will Not Buy")


# Theory
print("\nTheory:")
print("AdaBoost means Adaptive Boosting.")
print("It combines many weak learners to make one strong model.")
print("Wrongly classified points get more importance in the next step.")
print("Here AdaBoost predicts whether a customer will buy a product or not.")
