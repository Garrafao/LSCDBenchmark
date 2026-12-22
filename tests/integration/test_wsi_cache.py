import sys

sys.path.insert(0, ".")

import shutil
import unittest
import uuid
from unittest import mock

from hydra import compose
from tests.utils import overrides, initialize_tests_hydra
from src.utils.runner import instantiate, run
from src.utils import utils
from src.wsi import ClusterCorrelation


class TestWSICache(unittest.TestCase):
    """Checks the WSI prediction cache: a clustering is stored on the first run and
    reused on the second, and it is not reused when a setting it depends on changes.

    Correlation clustering is stochastic, so identical predictions across runs alone
    do not prove the cache was used; each test also counts calls to the clustering.
    """

    def __init__(self, *args, **kwargs):
        initialize_tests_hydra(
            version_base=None, config_path="../conf", working_dir="results"
        )
        super().__init__(*args, **kwargs)

    def setUp(self) -> None:
        # a fresh cache folder per test, so earlier runs cannot leak into it
        self.path_prefix = f"test_{uuid.uuid4().hex}"
        self.cache_dir = utils.path(".wsi/" + self.path_prefix)
        self.cache_file = self.cache_dir / "predictions.parquet"

    def tearDown(self) -> None:
        shutil.rmtree(self.cache_dir, ignore_errors=True)

    def _wsi_config(self, is_active: bool, threshold: float = 0.85):
        return compose(
            config_name="config",
            return_hydra_config=True,
            overrides=overrides(
                {
                    "task": "wsi",
                    "task/wic@task.model.wic": "contextual_embedder",
                    "task.model.wic.ckpt": "bert-base-cased",
                    "task/wic/metric@task.model.wic.similarity_metric": "cosine",
                    "task/wsi@task.model": "cluster_correlation",
                    "task.model.max_senses": 5,
                    "task.model.max_iter": 10,
                    "task.model.reps": 2,
                    "task.model.threshold": threshold,
                    "task.model.prediction_cache.is_active": str(is_active).lower(),
                    "task.model.prediction_cache.path_prefix": self.path_prefix,
                    "dataset": "testwug_en_111",
                    "dataset/split": "full",
                    "dataset/spelling_normalization": "none",
                    "dataset/preprocessing": "raw",
                    # has very few usages
                    "dataset.test_on": ["arm"],
                    "evaluation": "wsi",
                    "evaluation/plotter": "none",
                }
            ),
        )

    def _run_counting_clusterings(self, config):
        """Run the config and count how often the clustering itself was computed."""
        original_predict = ClusterCorrelation.predict
        with mock.patch.object(
            ClusterCorrelation, "predict", autospec=True, side_effect=original_predict
        ) as spy:
            score, predictions = run(*instantiate(config))
        return score, predictions, spy.call_count

    def test_corr_wsi_cache_reuses_clustering_eng_simple_arm(self) -> None:
        config = self._wsi_config(is_active=True)

        # 1st run: computes the clustering and writes the cache
        score1, predictions1, calls1 = self._run_counting_clusterings(config)
        assert calls1 == 1  # one lemma
        assert self.cache_file.exists()

        # 2nd run: new model instance, reads the cache from disk
        score2, predictions2, calls2 = self._run_counting_clusterings(config)
        assert calls2 == 0
        assert predictions1 == predictions2
        assert score1 == score2

    def test_corr_wsi_cache_miss_on_changed_parameter_eng_simple_arm(self) -> None:
        _, _, calls1 = self._run_counting_clusterings(
            self._wsi_config(is_active=True, threshold=0.85)
        )
        # a different threshold gives a different clustering, so it must not be reused
        _, _, calls2 = self._run_counting_clusterings(
            self._wsi_config(is_active=True, threshold=0.5)
        )
        assert calls1 == 1
        assert calls2 == 1

        # and the first setting is still cached next to the second one
        _, _, calls3 = self._run_counting_clusterings(
            self._wsi_config(is_active=True, threshold=0.85)
        )
        assert calls3 == 0

    def test_corr_wsi_cache_inactive_eng_simple_arm(self) -> None:
        config = self._wsi_config(is_active=False)

        _, _, calls1 = self._run_counting_clusterings(config)
        _, _, calls2 = self._run_counting_clusterings(config)

        # nothing is reused and nothing is written when the cache is off
        assert calls1 == 1
        assert calls2 == 1
        assert not self.cache_file.exists()

    def test_corr_jsd_cache_reuses_clustering_eng_simple_plane_afternoon(self) -> None:
        # the LSCD model ClusterJSD goes through the same cache
        config = compose(
            config_name="config",
            return_hydra_config=True,
            overrides=overrides(
                {
                    "task": "lscd_graded",
                    "task/lscd_graded@task.model": "cluster_jsd_all_all",
                    "task/wsi@task.model.wsi": "cluster_correlation",
                    "task.model.wsi.max_senses": 3,
                    "task.model.wsi.max_iter": 10,
                    "task.model.wsi.reps": 1,
                    "task.model.wsi.threshold": 0.84,
                    "task.model.wsi.prediction_cache.is_active": "true",
                    "task.model.wsi.prediction_cache.path_prefix": self.path_prefix,
                    "task/wic@task.model.wsi.wic": "contextual_embedder",
                    "task.model.wsi.wic.ckpt": "bert-base-cased",
                    "task/wic/metric@task.model.wsi.wic.similarity_metric": "cosine",
                    "dataset": "testwug_en_111",
                    "dataset/split": "full",
                    "dataset/spelling_normalization": "none",
                    "dataset/preprocessing": "lemmatization",
                    "dataset.test_on": ["afternoon_nn", "plane_nn"],
                    "evaluation": "change_graded",
                    "evaluation/plotter": "none",
                }
            ),
        )

        score1, predictions1, calls1 = self._run_counting_clusterings(config)
        score2, predictions2, calls2 = self._run_counting_clusterings(config)

        assert calls1 == 2  # two lemmas
        assert calls2 == 0
        assert predictions1 == predictions2


if __name__ == "__main__":
    unittest.main()
