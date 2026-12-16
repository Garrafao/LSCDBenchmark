from typing import Any
from itertools import combinations

import networkx as nx

from src.utils import utils
from correlation_clustering.correlation import cluster_correlation_search
from src.lemma import Lemma
from src.use import UseID, Use
from src.wsi.model import WSIModel


class ClusterCorrelation(WSIModel):
    max_senses: int
    max_attempts: int
    max_iters: int
    initial: list[Any]
    split_flag: bool

    def predict(self, uses: list[Use]) -> list[int]:
        use_pairs = list(combinations(uses, r=2))
        similarity_matrix = self.similarity_matrix(use_pairs)
        #graph = nx.Graph()
        graph=nx.from_numpy_matrix(similarity_matrix)
        # for i in similarity_matrix:
        #     for j in similarity_matrix:
        #         graph.add_edge(i, j, weight=similarity_matrix[i, j])

        if utils._check_nan_weights_exits(graph):
            raise ValueError(
                "NaN weights are not supported by the correlation clustering method."
            )

            clusters, cluster_stats = cluster_correlation_search(
            graph=graph,
            s=self.max_senses,
            max_iter=self.max_iters,
        )

        return [i for i, cluster in enumerate(clusters)]
