from abc import (
    ABC,
    abstractmethod,
)
from collections import Counter
import functools
import hashlib
import json
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel, PrivateAttr

from src.use import UseID, Use
from src import wic
from src.utils import utils


def _to_stable(obj: Any) -> Any:
    """Turn values json cannot serialize into a form that is the same in every run.

    functools.partial (e.g. an instantiated similarity metric) would otherwise be
    written with its memory address, which changes between runs.
    """
    if isinstance(obj, functools.partial):
        return {
            "func": f"{obj.func.__module__}.{obj.func.__qualname__}",
            "args": list(obj.args),
            "keywords": obj.keywords,
        }
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    return str(obj)


def _to_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=_to_stable)


def _hash(obj: Any) -> str:
    return hashlib.sha256(_to_json(obj).encode("utf8")).hexdigest()


_CACHE_COLUMNS = ["metadata_key", "uses_key", "metadata", "target", "use_id", "cluster"]


class WSIPredictionCache(BaseModel):
    """Stores the clustering of a set of uses, so that it is not recomputed.

    A clustering depends on all uses clustered together, so an entry is only reused
    for exactly the same set of uses, with the same WSI model, WiC model and dataset
    settings. Cluster labels from different runs are never mixed.
    """

    is_active: bool
    path_prefix: str
    metadata: dict[Any, Any]
    _cache: pd.DataFrame = PrivateAttr(default=None)
    _cache_path: Path = PrivateAttr(default=None)

    def __init__(self, **data: Any) -> None:
        super().__init__(**data)
        self._cache_path = utils.path(".wsi/" + self.path_prefix) / "predictions.parquet"

        if self.is_active:
            try:
                self._cache = pd.read_parquet(self._cache_path)
            except FileNotFoundError:
                self._initialize_empty_cache()
        else:
            self._initialize_empty_cache()

    def _initialize_empty_cache(self) -> None:
        self._cache = pd.DataFrame(columns=_CACHE_COLUMNS)

    def _keys(self, metadata: dict[Any, Any], use_ids: list[UseID]) -> tuple[str, str]:
        return _hash(metadata), _hash(sorted(use_ids))

    def retrieve(
        self, metadata: dict[Any, Any], use_ids: list[UseID]
    ) -> dict[UseID, int] | None:
        """Return the cached clustering of exactly these uses, or None."""
        metadata_key, uses_key = self._keys(metadata, use_ids)
        rows = self._cache[
            (self._cache["metadata_key"] == metadata_key)
            & (self._cache["uses_key"] == uses_key)
        ]
        if len(rows) == 0 or set(rows["use_id"]) != set(use_ids):
            return None
        return dict(zip(rows["use_id"], (int(c) for c in rows["cluster"])))

    def update(
        self,
        metadata: dict[Any, Any],
        uses: list[Use],
        labels: list[int],
    ) -> None:
        """Store a clustering, replacing any older entry for the same key."""
        use_ids = [use.identifier for use in uses]
        metadata_key, uses_key = self._keys(metadata, use_ids)
        is_same_entry = (self._cache["metadata_key"] == metadata_key) & (
            self._cache["uses_key"] == uses_key
        )
        new_rows = pd.DataFrame(
            {
                "metadata_key": metadata_key,
                "uses_key": uses_key,
                "metadata": _to_json(metadata),
                "target": [use.target for use in uses],
                "use_id": use_ids,
                "cluster": [int(label) for label in labels],
            }
        )
        self._cache = pd.concat(
            [self._cache[~is_same_entry], new_rows], ignore_index=True
        )
        assert not self._cache.duplicated(subset=["metadata_key", "uses_key", "use_id"]).any()

    def save(self) -> None:
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache.astype({"cluster": "int64"}).to_parquet(self._cache_path, index=False)


class WSIModel(BaseModel, ABC):
    wic: wic.WICModel
    prediction_cache: WSIPredictionCache | None = None

    def similarity_matrix(
        self, use_pairs: list[tuple[Use, Use]]
    ) -> npt.NDArray[np.float64]:
        predictions = self.wic.predict(use_pairs)
        if len(predictions) != len(use_pairs):
            raise ValueError(
                f"Number of predictions ({len(predictions)}) does not match "
                f"the number of use pairs ({len(use_pairs)})."
            )
        
        pairs_to_similarities = dict(zip(use_pairs, predictions))

        # get a sorted list of unique uses
        uses = sorted(
            {use for use_pair in list(pairs_to_similarities.keys()) for use in use_pair}
        )
        ids = [use.identifier for use in uses]
        n_ids = len(ids)

        similarity_matrix = np.zeros((n_ids, n_ids))
      
        for i, use_1 in enumerate(uses):
            for j, use_2 in enumerate(uses):
                if i==j:
                    similarity_matrix[i, j] = 0
                    continue
                try:
                    similarity_matrix[i, j] = pairs_to_similarities[(use_1, use_2)]
                except KeyError:
                    similarity_matrix[i, j] = pairs_to_similarities[(use_2, use_1)]
        #print(similarity_matrix).blah            

        return similarity_matrix

    @abstractmethod
    def predict(
        self, uses: list[Use], use_pairs: Iterable[tuple[Use, Use]] | None = None
    ) -> list[int]:
        ...

    def cache_metadata(self) -> dict[Any, Any]:
        """Everything a clustering depends on: model, its parameters, WiC model, dataset."""
        wic_cache = getattr(self.wic, "prediction_cache", None)
        return {
            "wsi": {
                "model": type(self).__name__,
                **self.dict(exclude={"wic", "prediction_cache"}),
            },
            "wic": {
                "model": type(self.wic).__name__,
                **(wic_cache.metadata if wic_cache is not None else {}),
            },
            "cache": self.prediction_cache.metadata if self.prediction_cache else {},
        }

    def predict_all(
        self, uses: list[Use], use_pairs: Iterable[tuple[Use, Use]] | None = None
    ) -> list[int]:
        """Like predict(), but reuses a cached clustering when the cache is active."""
        if use_pairs is None:
            use_pairs = list(combinations(uses, r=2))

        # cache is initialized empty internally if not activated
        if self.prediction_cache is None or not self.prediction_cache.is_active:
            return [int(label) for label in self.predict(uses, use_pairs)]

        metadata = self.cache_metadata()
        use_ids = [use.identifier for use in uses]
        cached = self.prediction_cache.retrieve(metadata, use_ids)
        if cached is not None:
            return [cached[use_id] for use_id in use_ids]

        labels = [int(label) for label in self.predict(uses, use_pairs)]
        self.prediction_cache.update(metadata, uses, labels)
        self.prediction_cache.save()
        return labels

    def make_freq_dists(
        self,
        clusters: dict[UseID, int],
        use_to_grouping: dict[UseID, str],
        groupings: tuple[str, str],
    ) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
        cluster_to_freq1 = {}
        cluster_to_freq2 = {}
        for use, cluster in clusters.items():
            if cluster not in cluster_to_freq1:
                cluster_to_freq1[cluster] = 0
            if cluster not in cluster_to_freq2:
                cluster_to_freq2[cluster] = 0

            if use_to_grouping[use] == groupings[0]:
                cluster_to_freq1[cluster] += 1
            elif use_to_grouping[use] == groupings[1]:
                cluster_to_freq2[cluster] += 1
            else:
                raise ValueError

        return np.array(list(cluster_to_freq1.values())), np.array(
            list(cluster_to_freq2.values())
        )

    @staticmethod
    def normalize_cluster(cluster: list[int]) -> list[float]:
        normalized = []
        counts = Counter(cluster)
        n = len(cluster)
        for elem in cluster:
            normalized.append(counts[elem] / n)

        return normalized
