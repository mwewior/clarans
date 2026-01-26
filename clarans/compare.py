from .clarans_ import CLARANS
from aeon.clustering._clarans import TimeSeriesCLARANS
from sklearn.cluster import KMeans

from sklearn.metrics import silhouette_score, pairwise_distances_argmin_min
from sklearn.metrics import homogeneity_score, completeness_score, v_measure_score, adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.preprocessing import StandardScaler
import time
import tracemalloc
import numpy as np
import pandas as pd


def compare_implementations(
        X,
        y,
        clarans_own: CLARANS,
        clarans_aeon: TimeSeriesCLARANS | None =None,
        kmeans_model: KMeans | None = None,
        reduced: bool = False
    ) -> pd.DataFrame:
    """
    Modele do porównania:
        1. mój CLARANS
        2. CLARANS z AEON
        3. KMEANS z sklearn

    Do porównania:
        - czasy wykonania
        - zużycie pamięci
        - metryki

    Na wyjściu tabela/dataframe:
      kolumny:
        CLARANS, clarans, KMeans
      indeksy:
        czas, pamiec, metryki...

    """
    results = {}

    # 1. Own CLARANS implementation
    print(f"BENCHMARK: CLARANS (Own implementation)")

    tracemalloc.start()
    start_time = time.perf_counter()
    try:
        clarans_own.fit(X)
        labels1 = clarans_own.labels_
        medoids1 = clarans_own.medoids_

    except Exception as e:
        print(f"Own CLARANS error:\n{e}")
        labels1, medoids1 = None, None
        # raise ValueError

    end_time = time.perf_counter()
    _, peak_mem1 = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if not reduced:
        results['own'] = {
            'Time_s': end_time - start_time,
            'PeakMemory_kB': peak_mem1 / 1024,
            'TotalCost': calculate_total_cost(X, medoids_indices=medoids1) if medoids1 is not None else np.nan,
            'Inertia': calculate_inertia(X, medoids_indices=medoids1) if medoids1 is not None else np.nan,
            'Silhouette': silhouette_score(X, labels1) if labels1 is not None else np.nan,
            'Homogeneity': homogeneity_score(y, labels1) if labels1 is not None else np.nan,
            'Completeness': completeness_score(y, labels1) if labels1 is not None else np.nan,
            'VMeasure': v_measure_score(y, labels1) if labels1 is not None else np.nan,
            'ARI': adjusted_rand_score(y, labels1) if labels1 is not None else np.nan,
            'Purity': calculate_purity(y, labels1) if labels1 is not None else np.nan
        }
    else:
        results['own'] = {
            'Time_s': end_time - start_time,
            'PeakMemory_kB': peak_mem1 / 1024,
            'TotalCost': calculate_total_cost(X, medoids_indices=medoids1)
        }


    # 2. AEON CLARANS implementation
    if clarans_aeon is not None:
        print(f"BENCHMARK: CLARANS (aeon-toolkit implementation)")

        tracemalloc.start()
        start_time = time.perf_counter()
        try:
            clarans_aeon.fit(X)
            labels2 = clarans_aeon.labels_
            medoids2 = clarans_aeon.cluster_centers_

        except Exception as e:
            print(f"AEON CLARANS error:\n{e}")
            labels2, medoids2 = None, None
            # raise ValueError

        end_time = time.perf_counter()
        _, peak_mem2 = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        if medoids2 is not None and medoids2.ndim > 2:
            medoids2_coords = medoids2.reshape(medoids2.shape[0], -1)
        else:
            medoids2_coords = medoids2


        if not reduced:
            results['aeon'] = {
                'Time_s': end_time - start_time,
                'PeakMemory_kB': peak_mem2 / 1024,
                'TotalCost': calculate_total_cost(X, centroids_coords=medoids2_coords) if medoids2 is not None else np.nan,
                'Inertia': calculate_inertia(X, centroids_coords=medoids2_coords) if medoids2 is not None else np.nan,
                'Silhouette': silhouette_score(X, labels2) if labels2 is not None else np.nan,
                'Homogeneity': homogeneity_score(y, labels2) if labels2 is not None else np.nan,
                'Completeness': completeness_score(y, labels2) if labels2 is not None else np.nan,
                'VMeasure': v_measure_score(y, labels2) if labels2 is not None else np.nan,
                'ARI': adjusted_rand_score(y, labels2) if labels2 is not None else np.nan,
                'Purity': calculate_purity(y, labels2) if labels2 is not None else np.nan
            }
        else:
            results['aeon'] = {
                'Time_s': end_time - start_time,
                'PeakMemory_kB': peak_mem2 / 1024,
                'TotalCost': calculate_total_cost(X, centroids_coords=medoids2_coords)
            }



    # 3.SciKitLearn KMeans implementation for comparision with CLARANS
    if kmeans_model is not None:
        print(f"BENCHMARK: KMeans (sklearn implementation)")

        tracemalloc.start()
        start_time = time.perf_counter()
        try:
            kmeans_model.fit(X)
            labels3 = kmeans_model.labels_
            centroids3 = kmeans_model.cluster_centers_
        except Exception as e:
            print(f"Sklearn KMeans error:\n{e}")
            labels3, centroids3 = None, None
            # raise ValueError

        end_time = time.perf_counter()
        _, peak_mem3 = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        if not reduced:
            results['KMeans'] = {
                'Time_s': end_time - start_time,
                'PeakMemory_kB': peak_mem3 / 1024,
                'TotalCost': calculate_total_cost(X, centroids_coords=centroids3) if centroids3 is not None else np.nan,
                'Inertia': calculate_inertia(X, centroids_coords=centroids3) if centroids3 is not None else np.nan,
                'Silhouette': silhouette_score(X, labels3) if labels3 is not None else np.nan,
                'Homogeneity': homogeneity_score(y, labels3) if labels3 is not None else np.nan,
                'Completeness': completeness_score(y, labels3) if labels3 is not None else np.nan,
                'VMeasure': v_measure_score(y, labels3) if labels3 is not None else np.nan,
                'ARI': adjusted_rand_score(y, labels3) if labels3 is not None else np.nan,
                'Purity': calculate_purity(y, labels3) if labels3 is not None else np.nan
            }
        else:
            results['KMeans'] = {
                'Time_s': end_time - start_time,
                'PeakMemory_kB': peak_mem3 / 1024,
                'TotalCost': calculate_total_cost(X, centroids_coords=centroids3)
            }

    return pd.DataFrame(results)


def calculate_total_cost(X, medoids_indices=None, centroids_coords=None):
    """
    Total Cost defined in CLARANS article.
    """
    if medoids_indices is not None: # CLARANS
        centers = X[medoids_indices]
    elif centroids_coords is not None: # KMeans
        centers = centroids_coords
    else:
        return np.inf

    _, dists = pairwise_distances_argmin_min(X, centers, metric='euclidean')
    return np.sum(dists)


def calculate_inertia(X, medoids_indices=None, centroids_coords=None):
    """
    Inertia
    """
    if medoids_indices is not None: # CLARANS
        centers = X[medoids_indices]
    elif centroids_coords is not None: # KMeans
        centers = centroids_coords
    else:
        return np.inf

    _, dists = pairwise_distances_argmin_min(X, centers, metric='euclidean')
    return np.sum(np.power(dists, 2))


def calculate_purity(y, labels):
    """
    Purity Score (czystość klastrów).
    """
    cm = contingency_matrix(y, labels)
    return np.sum(np.amax(cm, axis=0)) / np.sum(cm)
