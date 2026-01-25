from clarans_ import CLARANS
from pyclustering.cluster import clarans
from sklearn.cluster import KMeans

from sklearn.metrics import silhouette_score, pairwise_distances_argmin_min
from sklearn.metrics import homogeneity_score, completeness_score, v_measure_score, adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.preprocessing import StandardScaler
import time
import tracemalloc
import numpy as np
import pandas as pd


def compare_implemetations(X, y, model1, model2=None, model3=None):
    """
    Modele do porównania:
        1. mój CLARANS
        2. CLARANS z pyclustering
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
    pass
