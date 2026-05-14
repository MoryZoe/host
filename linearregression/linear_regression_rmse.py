import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

def evaluate_regression(name, y_test, y_pred):
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print("\n" + name)
    print("-" * len(name))
    print("RMSE:", round(rmse, 2), "lakhs")
    print("R2 score / regression accuracy:", round(r2 * 100, 2), "%")
    return rmse, r2


def plot_simple_regression(model, data):
    x = data[["area_sqft"]]
    y = data["price_lakhs"]

    x_line = pd.DataFrame(
        {"area_sqft": np.linspace(x["area_sqft"].min(), x["area_sqft"].max(), 100)}
    )
    y_line = model.predict(x_line)

    # Plot explanation:
    # This graph shows the relation between house area and house price.
    # Blue dots are the real values from the dataset.
    # The red line is the simple linear regression line learned by the model.
    # If the dots are close to the red line, the model is predicting well.
    plt.figure(figsize=(8, 5))
    plt.scatter(x, y, color="steelblue", label="Actual data")
    plt.plot(x_line, y_line, color="crimson", linewidth=2, label="Regression line")
    plt.title("Simple Linear Regression: Area vs Price")
    plt.xlabel("Area (sqft)")
    plt.ylabel("Price (lakhs)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("simple_linear_regression_plot.png", dpi=160)
    plt.show()


def plot_multiple_regression(y_test, y_pred):
    # Plot explanation:
    # This graph compares actual house prices with predicted house prices.
    # Each green dot is one test data point.
    # The red diagonal line means perfect prediction.
    # Points closer to the red line mean better prediction.
    plt.figure(figsize=(8, 5))
    plt.scatter(y_test, y_pred, color="seagreen")

    min_value = min(y_test.min(), y_pred.min())
    max_value = max(y_test.max(), y_pred.max())
    plt.plot([min_value, max_value], [min_value, max_value], color="crimson", linewidth=2)

    plt.title("Multiple Linear Regression: Actual vs Predicted Price")
    plt.xlabel("Actual Price (lakhs)")
    plt.ylabel("Predicted Price (lakhs)")
    plt.tight_layout()
    plt.savefig("multiple_linear_regression_plot.png", dpi=160)
    plt.show()


def print_theory_summary():
    print("\nTheory and What This Program Did")
    print("--------------------------------")
    print("1. Imported a 40-row housing dataset from housing_data_40.csv.")
    print("2. Built a Simple Linear Regression model using only area_sqft to predict price_lakhs.")
    print("3. Built a Multiple Linear Regression model using area_sqft, bedrooms, house_age,")
    print("   and dist_city_km to predict price_lakhs.")
    print("4. Split the data into training and testing data so the model is evaluated on unseen data.")
    print("5. Calculated RMSE to measure average prediction error in lakhs.")
    print("6. Calculated R2 score, which shows how well the model explains price variation.")
    print("7. Created plots for both models and saved them as PNG files.")

    print("\nSimple Linear Regression Theory")
    print("-------------------------------")
    print("Simple Linear Regression predicts a continuous value using one input feature.")
    print("Formula: y = mX + c")
    print("Here, y is price_lakhs, X is area_sqft, m is the slope, and c is the intercept.")

    print("\nMultiple Linear Regression Theory")
    print("---------------------------------")
    print("Multiple Linear Regression predicts a continuous value using two or more input features.")
    print("Formula: y = b0 + b1X1 + b2X2 + b3X3 + ... + bnXn")
    print("Here, the model uses area, bedrooms, house age, and distance from city to predict price.")

    print("\nEvaluation Metrics")
    print("------------------")
    print("RMSE means Root Mean Squared Error. Lower RMSE means better predictions.")
    print("R2 score is used as a regression accuracy-style metric. Higher R2 means better fit.")
    print("Confusion matrix is not used here because it is only for classification problems.")


def main():
    data = pd.read_csv("housing_data_40.csv")
    print("Dataset imported from CSV:")
    print(data.head())
    print("\nTotal rows:", len(data))

    # Simple Linear Regression: one independent variable.
    x_simple = data[["area_sqft"]]
    y = data["price_lakhs"]
    x_train, x_test, y_train, y_test = train_test_split(
        x_simple, y, test_size=0.25, random_state=42
    )

    simple_model = LinearRegression()
    simple_model.fit(x_train, y_train)
    simple_predictions = simple_model.predict(x_test)
    evaluate_regression("Simple Linear Regression", y_test, simple_predictions)
    print("Equation: price =", round(simple_model.coef_[0], 4), "* area_sqft +", round(simple_model.intercept_, 2))

    # Multiple Linear Regression: multiple independent variables.
    x_multiple = data[["area_sqft", "bedrooms", "house_age", "dist_city_km"]]
    x_train, x_test, y_train, y_test = train_test_split(
        x_multiple, y, test_size=0.25, random_state=42
    )

    multiple_model = LinearRegression()
    multiple_model.fit(x_train, y_train)
    multiple_predictions = multiple_model.predict(x_test)
    evaluate_regression("Multiple Linear Regression", y_test, multiple_predictions)
    print("Coefficients:")
    for feature, coefficient in zip(x_multiple.columns, multiple_model.coef_):
        print(" ", feature, ":", round(coefficient, 4))
    print("Intercept:", round(multiple_model.intercept_, 2))

    print("\nConfusion Matrix:")
    print("Not relevant for linear regression because the target is continuous, not categorical.")

    plot_simple_regression(simple_model, data)
    plot_multiple_regression(y_test, multiple_predictions)
    print_theory_summary()


if __name__ == "__main__":
    main()
