# Linear Regression from Scratch

Multivariate linear regression implemented using gradient descent in pure NumPy — no Scikit-learn.

**Dataset:** Housing Prices (Housing.csv)  
**Target:** Predict house price from features

---

## What's implemented

- Missing value handling (mean imputation, row dropping)
- Categorical encoding (label encoding without sklearn)
- Manual standardisation (z-score normalisation)
- Manual train/test split (80/20, NumPy shuffle)
- Bias term addition (column of ones)
- Gradient descent training loop
- MSE loss tracking per iteration
- Test set evaluation

---

## Key functions

| Function | What it does |
|----------|-------------|
| `fix_missing(df)` | Drops rows with >70% missing, fills numeric cols with mean |
| `scale_data(X)` | Standardises features using mean and std |
| `split_data(X, y)` | Manual 80/20 train/test split with NumPy shuffle |
| `train_model(X, y, lr, iters)` | Full gradient descent loop, returns weights and loss history |
| `mse_loss(X, y, w)` | Computes mean squared error |
| `make_pred(X, w)` | Dot product prediction |

---

## Gradient descent — the core update rule

```python
grad = (1/m) * (X.T @ (X @ w - y))
w    = w - lr * grad
```

Each iteration: compute predictions, find error, update weights in the direction that reduces loss.

---

## Results

- Training loss converges across 1000 iterations
- Loss curve plotted to verify convergence
- Final test MSE printed after evaluation

---

## How to run

```bash
pip install numpy pandas matplotlib seaborn
jupyter notebook linear_regression.ipynb
```

Make sure `Housing.csv` is in the same directory or update the path in the notebook.
