from typing import Any, Iterable
from itertools import combinations

import networkx as nx
from pydantic import Field

from src.utils import utils
from correlation_clustering.correlation import cluster_correlation_search
from src.lemma import Lemma, UsePairOptions
from src.use import UseID, Use
from src.wsi.model import WSIModel


class ClusterCorrelation(WSIModel):
    max_senses: int
    max_iter: int
    reps: int
    threshold: float
    use_pair_options: UsePairOptions = Field(alias="use_pairs")

    def predict(self, uses: list[Use], use_pairs: Iterable[tuple[Use, Use]] | None = None) -> list[int]:
        if use_pairs is None:
            use_pairs = list(combinations(uses, r=2))
        # similarity_matrix() orders rows by sorted(uses); keep that order explicit
        sorted_uses = sorted(uses)
        
        similarity_matrix = self.similarity_matrix(use_pairs)

        # correlation clustering needs negative edges for "different sense"
        graph = nx.Graph()
        graph.add_nodes_from(range(len(sorted_uses)))
        for i, j in combinations(range(len(sorted_uses)), r=2):
            weight = similarity_matrix[i, j] - self.threshold
            #print(similarity_matrix[i, j], self.threshold, weight)
            graph.add_edge(i, j, weight=weight)
        if utils._check_nan_weights_exits(graph):
            raise ValueError(
                "NaN weights are not supported by the correlation clustering method."
            )       

        clusters = []
        for i in range(self.reps):
            clusters, cluster_stats = cluster_correlation_search(
                graph,
                s=self.max_senses,
                max_iter=self.max_iter,
                initial=clusters
            )
            loss = cluster_stats['loss']
            print('  Intermediate loss:', loss)

        print('loss', loss)
        #print(clusters)

        node_to_cluster = {
            node: c for c, cluster in enumerate(clusters) for node in cluster
        }
        use_to_cluster = {
            use: node_to_cluster[i] for i, use in enumerate(sorted_uses)
        }
        # return labels in the order of the input uses
        
        return [use_to_cluster[use] for use in uses]
