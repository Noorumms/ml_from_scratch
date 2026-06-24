# K-Means Clustering from Scratch

K-Means clustering implemented in pure NumPy — centroid initialisation, distance computation, cluster assignment, and convergence all written manually.

**Dataset:** Mall Customer Segmentation (Mall_Customers.csv)  
**Features:** Annual Income, Spending Score

---

## What's implemented

- Manual centroid initialisation (random selection from data points)
- Euclidean distance computation without scipy
- Cluster assignment per iteration
- Centroid recomputation as cluster means
- Convergence check (no centroid movement)
- Inertia tracking across iterations
- Visualisation of final clusters and centroids

---

## Key concepts implemented

**Assignment step** — each point assigned to nearest centroid:
```python
distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
labels = np.argmin(distances, axis=1)
```

**Update step** — centroids moved to mean of assigned points:
```python
new_centroids = np.array([X[labels == k].mean(axis=0) for k in range(K)])
```

**Convergence** — loop stops when centroids stop moving:
```python
if np.allclose(centroids, new_centroids):
    break
```

---

## Why results change every run

K-Means finds a **local optimum**, not a global one. Because centroids are initialised randomly, different runs can converge to different cluster assignments. Production libraries solve this with k-means++ initialisation — building this from scratch makes that limitation visible and concrete.

---

## How to run

```bash
pip install numpy pandas matplotlib seaborn
jupyter notebook kmeans_clustering.ipynb
```

Dataset downloaded automatically inside the notebook. If the URL fails, upload `Mall_Customers.csv` manually to the notebook directory.
