# Decision Tree — ID3 Algorithm from Scratch

Full implementation of the ID3 (Iterative Dichotomiser 3) decision tree algorithm in pure NumPy — entropy, information gain, and recursive tree building all implemented manually.

**Dataset:** UCI Mushroom Dataset (8,124 samples, 22 features)  
**Target:** Classify mushrooms as edible (e) or poisonous (p)

---

## What's implemented

- Dataset download from UCI repository
- Missing value handling (mode imputation)
- Manual label encoding without sklearn
- Manual train/test split (80/20)
- Shannon entropy calculation from scratch
- Information gain calculation for any feature
- Recursive tree building with max depth control
- Prediction traversal on unseen data
- Full evaluation: accuracy, confusion matrix, TP/TN/FP/FN

---

## Key functions

| Function | What it does |
|----------|-------------|
| `compute_entropy(y)` | Shannon entropy: -Σ p·log₂(p) |
| `compute_information_gain(X, y, feature_index)` | IG = H(S) - weighted conditional entropy |
| `best_feature(X, y)` | Loops all features, returns index with highest IG |
| `build_tree(X, y, feature_names, depth, max_depth)` | Recursive ID3 tree builder |
| `predict_single(tree, x, feature_names)` | Traverses tree for one sample |
| `predict(tree, X_test, feature_names)` | Batch prediction across test set |

---

## The math behind ID3

**Entropy** measures impurity of a set:
```
H(S) = -Σ p_i · log₂(p_i)
```

**Information Gain** measures how much a feature reduces entropy:
```
IG(S, A) = H(S) - Σ (|S_v| / |S|) · H(S_v)
```

ID3 selects the feature with highest IG as the split point at each node.

---

## Manual calculation verified in notebook

The notebook includes a full manual walkthrough:

- Root entropy H(S) ≈ 0.9993 (nearly balanced classes)
- IG(S, odor) ≈ 0.9076 — extremely high, selected as root
- IG(S, gill-size) ≈ 0.2304 — much lower, not selected
- Explanation of why odor dominates (most subsets are pure)

---

## Results

The ID3 tree achieves high accuracy on the mushroom test set. The confusion matrix highlights FN (poisonous predicted as edible) as the critical error type for this domain.

---

## How to run

```bash
pip install numpy pandas matplotlib seaborn
jupyter notebook decision_tree_id3.ipynb
```

Dataset is downloaded automatically from the UCI repository inside the notebook.
