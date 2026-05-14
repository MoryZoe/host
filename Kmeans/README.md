# K-Means Clustering

This folder contains a simple K-Means clustering example with a custom dataset.

Files:

- `customer_kmeans_40.csv`
- `kmeans_clustering.py`

Run:

```bash
python kmeans_clustering.py
```

The script:

- loads custom data
- scales features
- uses the elbow method
- performs K-Means with `K = 2`
- prints accuracy, confusion matrix, precision, recall, and F1 score
- creates `kmeans_elbow_plot.png`
- creates `kmeans_scatter_plot.png`

Note: K-Means is unsupervised. Metrics like accuracy and confusion matrix are used here only because the dataset includes true labels for checking.
