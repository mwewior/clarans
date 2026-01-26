import numpy as np
from abc import ABC, abstractmethod
from sklearn.base import BaseEstimator, ClassNamePrefixFeaturesOutMixin, ClusterMixin
from sklearn.utils.validation import check_array, check_is_fitted
from sklearn.metrics import pairwise_distances_argmin_min
from typing import Literal, Self


class base_clarans(BaseEstimator, ClassNamePrefixFeaturesOutMixin, ClusterMixin, ABC):
    @abstractmethod
    def __init__(self):
        super().__init__()

    @abstractmethod
    def fit(self, X, y=None, **kwargs):
        return self

    @abstractmethod
    def fit_predict(self, X, y=None) -> np.ndarray:
        pass

    @abstractmethod
    def score(self, X: np.ndarray) -> float:
        pass


class CLARANS(base_clarans):
    """
    CLARANS (Clustering Large Applications based on RANdomized Search)

    Parameters
    ----------
    n_clusters : int
        The number of clusters to form as well as the number of medoids to generate.

    num_local : int, default=2
        The number of local minima to search for. This corresponds to the number
        of times the algorithm restarts from a random state. Higher values increase
        the chance of finding the global minimum but increase runtime.

    max_neighbor : int, default=250
        The maximum number of neighbors (random medoid swaps) to examine
        without finding a better solution before terminating a local search.
        Higher values allow for more thorough local exploration.

    distance_metric : {'euclidean', 'manhattan'}, default='euclidean'
        The metric to use when calculating distance between instances in a feature array.

    taboo : bool, default=True
        If True, maintains a set of visited states (sets of medoids) to prevent
        the algorithm from re-evaluating the same solution or entering cycles.

    verbose : bool, default=False
        If True, prints progress information during fit.

    random_state : int, default=40134
        Determines random number generation for medoid initialization and neighbor
        selection. Use an int to make the randomness deterministic.

    Attributes
    ----------
    medoids_ : ndarray of shape (n_clusters,)
        Indices of the medoids in the training set X.

    labels : ndarray of shape (n_samples,)
        Labels of each point.

    N : int
        Length of the clustered dataset

    """

    def __init__(
        self,
        n_clusters: int,
        num_local: int = 2,
        max_neighbor: int = 250,
        distance_metric: Literal["euclidean", "manhattan"] = "euclidean",
        taboo: bool = True,
        verbose: bool = False,
        random_state: int = 40134,
    ) -> None:
        self.n_clusters = n_clusters
        self.num_local = num_local
        self.max_neighbor = max_neighbor
        self.distance_metric = distance_metric
        self.taboo = taboo
        self.verbose = verbose
        self.random_state = random_state

    def fit(self, X, y=None, **kwargs) -> Self:
        X = check_array(X)
        self.N: int = X.shape[0]

        if self.n_clusters > self.N:
            raise ValueError("Number of clusters cannot exceed samples number.")

        self.rng = np.random.default_rng(self.random_state)

        if self.verbose:
            print("CLARANS Clustering in progress...")
            _point = "  - "
            print(
                f"Parameters:\n{_point}n_clusters={self.n_clusters},\n{_point}num_local={self.num_local},\n{_point}max_neighbor={self.max_neighbor}\n"
            )

        self._fit(X)
        self._tag(X)

        if self.verbose:
            print("Fitted.")
        return self

    def fit_predict(self, X, y=None) -> np.ndarray:
        self.fit(X, y)
        return self.labels_

    def score(self, X: np.ndarray) -> float:
        check_is_fitted(self)
        X = check_array(X)
        return -1 * self._calculate_cost(X, self.medoids_) if self.medoids_ is not None else np.inf

    def _fit(self, X) -> None:
        min_cost = np.inf
        best_medoids = None

        if self.verbose:
            print(f"Processing fitting...")

        I = 1
        while I <= self.num_local:

            if self.taboo:
                self._visited_nodes = set()

            current_medoids = self._get_medoids()
            current_cost = self._calculate_cost(X, current_medoids)

            J = 1
            while J <= self.max_neighbor:
                neighbor_medoids = self._find_neighbor(current_medoids)
                if neighbor_medoids is None:
                    break
                neighbor_cost = self._calculate_cost(X, neighbor_medoids)

                if neighbor_cost < current_cost:
                    current_medoids = neighbor_medoids
                    current_cost = neighbor_cost
                    J = 1
                else:
                    J += 1

            if current_cost < min_cost:
                min_cost = current_cost
                best_medoids = current_medoids

            if self.verbose:
                print(f"| Local run {I}/{self.num_local} | Min cost: {min_cost:.4f} |")

            I += 1

        if self.verbose:
            print(f"| Final cost: {min_cost} |")
        self.medoids_ = best_medoids

    def _get_medoids(self) -> np.ndarray:
        medoids = self.rng.choice(self.N, self.n_clusters, replace=False)
        if self.taboo:
            self._visited_nodes.add(tuple(sorted(medoids)))
        return medoids

    def _find_neighbor(self, medoids: np.ndarray) -> np.ndarray | None:
        attempts = 0
        while attempts < self.N:
            out_idx = self.rng.integers(0, self.n_clusters)
            new_val = self.rng.integers(0, self.N)

            if new_val in medoids:
                continue

            neighbor = medoids.copy()
            neighbor[out_idx] = new_val

            if self.taboo:
                neighbor_key = tuple(sorted(neighbor))

                if neighbor_key not in self._visited_nodes:
                    self._visited_nodes.add(neighbor_key)
                    return neighbor
                else:
                    attempts += 1
            else:
                return neighbor

        return None

    def _calculate_cost(self, X, medoids: np.ndarray) -> float:
        if medoids is None:
            raise TypeError
        MedoidsCoordinates = X[medoids]
        _, min_distances = pairwise_distances_argmin_min(
            X, MedoidsCoordinates, metric=self.distance_metric
        )
        return np.sum(min_distances)

    def _tag(self, X: np.ndarray) -> None:
        if self.medoids_ is None:
            self.labels_ = np.full(self.N, -1)
            return

        if self.verbose:
            print(f"Assigning labels...")
        MedoidsCoordinates = X[self.medoids_]
        self.labels_, _ = pairwise_distances_argmin_min(
            X, MedoidsCoordinates, metric=self.distance_metric
        )
