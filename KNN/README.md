# KNN Classification

This folder contains a 40-row customer dataset and a simple KNN classifier.

Features:

- `age`
- `annual_income`
- `spending_score`

Target:

- `purchase` (`Yes` or `No`)

Run:

```bash
python knn_classifier.py
```

The script:

- checks missing values
- handles missing values
- scales features
- splits train/test data
- tests K values `1, 3, 5, 7, 9`
- prints accuracy, confusion matrix, precision, recall, and F1 score
- prints the best K
- saves `knn_accuracy_plot.png`
