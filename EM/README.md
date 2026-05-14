# EM Algorithm

This folder contains a simple EM algorithm example using Gaussian Mixture Model.

Files:

- `em_customer_40.csv`
- `em_algorithm.py`

Run:

```bash
python em_algorithm.py
```

The script:

- loads custom data
- scales features
- applies Gaussian Mixture Model
- prints accuracy, confusion matrix, precision, recall, and F1 score
- creates `em_scatter_plot.png`

Note: EM is usually unsupervised. Metrics like accuracy and confusion matrix are calculated here only because the dataset includes true labels.
