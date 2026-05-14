import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# Load dataset
data = pd.read_csv("D:\\Devops project\\ML\\boosting\\gbm_house_40.csv")
print(data.head())


# Input and output
x = data[["area_sqft", "bedrooms", "bathrooms", "house_age", "distance_city_km"]]
y = data["price_lakhs"]


# Split data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20, random_state=42)


# Gradient Boosting model
model = GradientBoostingRegressor(n_estimators=30, random_state=42)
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
# This line plot compares actual house price and predicted house price.
# X-axis is the test data number.
# Y-axis is price in lakhs.
# The actual price line shows real values.
# The predicted price line shows values predicted by Gradient Boosting.
# If both lines are close, the model is performing well.
plt.plot(list(y_test), marker="o", label="Actual Price")
plt.plot(list(y_pred), marker="o", label="Predicted Price")
plt.xlabel("Test Data Number")
plt.ylabel("Price in Lakhs")
plt.title("GBM Actual Price vs Predicted Price")
plt.legend()
plt.grid(True)
plt.savefig("gbm_actual_vs_predicted.png")
plt.pause(2)
plt.close()


# Theory
print("\nTheory:")
print("Gradient Boosting Machine is also called GBM.")
print("It builds models one after another.")
print("Each new model tries to correct the errors of the previous model.")
print("Here GBM predicts house price in lakhs.")
