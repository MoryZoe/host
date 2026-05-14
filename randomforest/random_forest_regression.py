import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree


# Load custom house price dataset
data = pd.read_csv("house_price_custom_40.csv")
print(data.head())


# Input and output
x = data[["area_sqft", "bedrooms", "bathrooms", "house_age", "distance_city_km"]]
y = data["price_lakhs"]


# Train-test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20, random_state=42)


# Random Forest Regression
model = RandomForestRegressor(n_estimators=10, random_state=42)
model.fit(x_train, y_train)


# Prediction
y_pred = model.predict(x_test)


# Evaluation
print("\nMSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred) * 100)


# Sample prediction
print("\nSample Actual Price:", y_test.iloc[0])
print("Sample Predicted Price:", y_pred[0])


# Plot explanation:
# This scatter plot compares actual house price and predicted house price.
# X-axis shows the real price from the test dataset.
# Y-axis shows the price predicted by Random Forest.
# Points close to a straight diagonal pattern mean predictions are good.
plt.scatter(y_test, y_pred, color="blue")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Random Forest Regression: Actual vs Predicted")
plt.grid(True)
plt.savefig("random_forest_regression_plot.png")
plt.close()


# Plot explanation:
# Random Forest Regressor is made from many regression trees.
# This plot shows one tree from the forest.
# Each box shows how the tree splits the data.
# Leaf values show the predicted house price for that path.
plt.figure(figsize=(16, 9))
plot_tree(model.estimators_[0], feature_names=x.columns, filled=True)
plt.title("One Regression Tree from Random Forest")
plt.savefig("random_forest_regression_tree.png")
plt.close()


print("\nTheory:")
print("Random Forest Regressor uses many decision trees together.")
print("For regression, it averages predictions from all trees.")
print("Here it predicts house price in lakhs.")
