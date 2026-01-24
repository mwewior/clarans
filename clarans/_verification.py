import pandas as pd
from clarans_ import CLARANS
from sklearn.datasets import make_blobs
import matplotlib
matplotlib.use('qtAgg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def visualize_clarans(X, model, title="Wynik klasteryzacji CLARANS"):

    if not hasattr(model, 'labels_') or model.medoids is None:
        print("Model nie został jeszcze wytrenowany!")
        return

    if X.shape[1] > 2:
        pca = PCA(n_components=2)
        X_plot = pca.fit_transform(X)
        print("Dane zredukowano do 2D za pomocą PCA dla potrzeb wizualizacji.")
    else:
        X_plot = X

    medoids_plot = X_plot[model.medoids]

    plt.figure(figsize=(10, 7))

    plt.scatter(X_plot[:, 0], X_plot[:, 1], c=model.labels_, cmap='viridis', s=50, alpha=0.6, label='Punkty danych')
    plt.scatter(medoids_plot[:, 0], medoids_plot[:, 1], c='red', marker='X', s=200, linewidths=3, label='Medoidy')

    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

# file_path = "path/to/the/data/file"
# data: pd.DataFrame = pd.read_csv(filepath_or_buffer=file_path)

X, y_true = make_blobs(n_samples=2500, centers=6, cluster_std=3.0, random_state=42)

clarans = CLARANS(n_clusters=4, num_local=2, max_neighbor=125, verbose=True)
labels = clarans.fit_predict(X)

print(f"Ostateczny koszt: {clarans.score(X)}")
print(f"Znalezione medoidy (indeksy): {clarans.medoids}")

visualize_clarans(X, clarans)