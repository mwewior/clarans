import pandas as pd
from clarans_ import CLARANS
from sklearn.datasets import make_blobs


X, y_true = make_blobs(n_samples=500, centers=4, cluster_std=5.0, random_state=15)

clarans = CLARANS(n_clusters=4, num_local=2, max_neighbor=125, verbose=True)
labels = clarans.fit_predict(X)

print(f"Ostateczny koszt: {clarans.score(X)}")
print(f"Znalezione medoidy (indeksy): {clarans.medoids}")
