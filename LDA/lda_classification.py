import matplotlib.pyplot as plt
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Load dataset
data = pd.read_csv("D:\\Devops project\\ML\\LDA\\student_lda_40.csv")
print(data.head())


# Input and output
x = data[["math", "science", "english", "computer", "study_hours"]]
y = data["result"].map({"Fail": 0, "Pass": 1})


# Scaling
x = StandardScaler().fit_transform(x)


# Train-test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)


# LDA model
model = LinearDiscriminantAnalysis()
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
# This plot shows data after LDA transforms it into one main component.
# X-axis is the LDA component, which is chosen to separate classes.
# Red points are Fail students and green points are Pass students.
# Better separation between red and green points means LDA is working well.
x_lda = model.transform(x)

plt.scatter(x_lda[y == 0], [0] * len(x_lda[y == 0]), color="red", label="Fail")
plt.scatter(x_lda[y == 1], [1] * len(x_lda[y == 1]), color="green", label="Pass")
plt.xlabel("LDA Component 1")
plt.ylabel("Class")
plt.title("LDA Visualization")
plt.legend()
plt.grid(True)
plt.savefig("lda_plot.png")
plt.pause(2)
plt.close()


# Theory
print("\nTheory:")
print("LDA means Linear Discriminant Analysis.")
print("It is used for classification and dimensionality reduction.")
print("LDA tries to separate classes as much as possible.")
print("Here LDA predicts whether a student will Pass or Fail.")
