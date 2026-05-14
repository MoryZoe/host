# Linear Regression RMSE

This folder contains a 40-row CSV dataset and a Python program for:

- Simple Linear Regression using `area_sqft` to predict `price_lakhs`
- Multiple Linear Regression using `area_sqft`, `bedrooms`, `house_age`, and `dist_city_km`
- RMSE and R2 score reporting
- Two plots saved as PNG files

Run:

```bash
python linear_regression_rmse.py
```

Output plot files:

- `simple_linear_regression_plot.png`
- `multiple_linear_regression_plot.png`

Note: confusion matrix and classification accuracy are not relevant for regression because regression predicts continuous values. The script prints R2 score as the regression accuracy-style metric.
