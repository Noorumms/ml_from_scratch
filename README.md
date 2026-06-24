# ML Algorithms from Scratch

Implementations of core machine learning algorithms built from first principles using **NumPy only** — no Scikit-learn, no shortcuts.

Each algorithm is implemented end-to-end: data preprocessing, manual train/test split, training loop, evaluation metrics, and visualisation.

---

## Algorithms

| Algorithm | Dataset | Key Concepts |
|-----------|---------|-------------|
| [Linear Regression](./linear-regression/) | Housing Prices | Gradient descent, MSE loss, weight updates |
| [Logistic Regression](./logistic-regression/) | Housing Prices (binary) | Sigmoid, binary cross-entropy, decision boundary |
| [Decision Tree — ID3](./decision-tree-id3/) | UCI Mushroom Dataset | Entropy, information gain, recursive tree building |
| [K-Means Clustering](./kmeans-clustering/) | Mall Customer Segmentation | Centroid initialisation, inertia, convergence |

---

## What "from scratch" means here

- No `sklearn.linear_model`, `sklearn.tree`, or `sklearn.cluster`
- Manual gradient descent — weight updates computed step by step
- Entropy and information gain calculated by hand, not by library
- Centroid updates written explicitly per iteration
- Train/test splits done with NumPy random shuffling
- All evaluation metrics (MSE, accuracy, precision, recall, F1, confusion matrix) computed manually

---

## Stack

```
Python 3.x · NumPy · Pandas · Matplotlib · Seaborn · Jupyter Notebook
```

---

## Why I built this

Using `sklearn.fit()` and moving on tells you that something works.  
Building it yourself tells you *why* it works — and why it sometimes doesn't.

After implementing these from scratch, concepts like overfitting, centroid initialisation, and information gain stopped being abstract terms and became decisions I could reason about.

---

## Structure

```
ml-from-scratch/
├── linear-regression/
│   ├── linear_regression.ipynb
│   └── README.md
├── logistic-regression/
│   ├── logistic_regression.ipynb
│   └── README.md
├── decision-tree-id3/
│   ├── decision_tree_id3.ipynb
│   └── README.md
└── kmeans-clustering/
    ├── kmeans_clustering.ipynb
    └── README.md
```

---

## Author

**Noor Fatima** — BS Software Engineering, PUCIT Lahore (Class of 2027)  
[GitHub](https://github.com/Noorumms) · [LinkedIn](https://linkedin.com/in/noor-fatimah-8b86322a7) · [Portfolio](https://noorumms.vercel.app)
