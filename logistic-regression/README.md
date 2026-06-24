# Logistic Regression from Scratch

Binary logistic regression implemented using gradient descent in pure NumPy.

**Dataset:** Housing Prices (converted to binary classification)  
**Target:** Predict whether house price is above or below median (1 / 0)

---

## What's implemented

- Binary target creation from continuous price column (median split)
- Sigmoid activation function
- Binary cross-entropy loss
- Gradient descent with learning rate comparison
- Manual accuracy calculation
- Manual confusion matrix (TP, TN, FP, FN)

---

## Key functions

| Function | What it does |
|----------|-------------|
| `sig(z)` | Sigmoid: 1 / (1 + e^-z) |
| `log_loss(X, y, w)` | Binary cross-entropy loss with epsilon for numerical stability |
| `train_logistic(X, y, lr, iters)` | Gradient descent loop for logistic regression |
| `get_class(X, w)` | Converts sigmoid probabilities to class labels at 0.5 threshold |
| `make_cm(y_true, y_pred)` | Manual confusion matrix — no sklearn |

---

## The sigmoid and why it matters

```python
def sig(z):
    return 1 / (1 + np.exp(-z))
```

Squashes any real number to (0, 1) — turning the linear output into a probability. The gradient update becomes:

```python
grad = (1/m) * (X.T @ (sig(X @ w) - y))
w    = w - lr * grad
```

---

## Learning rate comparison

Two models trained with `lr=0.01` and `lr=0.1` — loss curves plotted side by side to show how learning rate affects convergence speed and stability.

---

## How to run

```bash
pip install numpy pandas matplotlib seaborn
jupyter notebook logistic_regression.ipynb
```

Uses the same `Housing.csv` dataset as the linear regression notebook.
