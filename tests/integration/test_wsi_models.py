import sys

sys.path.insert(0, ".")

from hydra import initialize, compose, utils
from tests.utils import overrides, initialize_tests_hydra
from src.utils.runner import instantiate, run
from scipy import stats
import numpy as np

import unittest
import pytest


class TestWSIModels(unittest.TestCase):

    def __init__(self, *args, **kwargs):
        initialize_tests_hydra(
            version_base=None, config_path="../conf", working_dir="results"
        )
        super().__init__(*args, **kwargs)

    # Minimal run of model on very small data set for frequent testing purposes
    def test_corr_cosine_wsi_eng_simple_arm(self) -> None:

        # Compose hydra config
        config = compose(
            config_name="config",
            return_hydra_config=True,
            overrides=overrides(
                {
                    "task": "wsi",
                    "task.model.wic.ckpt": "bert-base-cased",
                    "task/wic@task.model.wic": "contextual_embedder",
                    "task/wic/metric@task.model.wic.similarity_metric": "cosine",
                    "task/wsi@task.model": "cluster_correlation",
                    "task.model.max_senses": 5,
                    "task.model.max_iter": 10,
                    "task.model.reps": 2,
                    "task.model.threshold": 0.85,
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


        # Run
        score, predictions = run(*instantiate(config))
        print(score)

        # Assert that prediction corresponds to gold
        assert pytest.approx(0.3283582089552239) == score 

    def test_xldurel_corr_cosine_wsi_eng_simple_arm(self) -> None:

        # Compose hydra config
        config = compose(
            config_name="config",
            return_hydra_config=True,
            overrides=overrides(
                {
                    "task": "wsi",
                    "task.model.wic.ckpt": "sachinn1/xl-durel",
                    "task/wic@task.model.wic": "contextual_embedder",
                    "task/wic/metric@task.model.wic.similarity_metric": "cosine",
                    "task/wsi@task.model": "cluster_correlation",
                    "task.model.max_senses": 5,
                    "task.model.max_iter": 10,
                    "task.model.reps": 2,
                    "task.model.threshold": 0.5,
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

        # Run
        score, predictions = run(*instantiate(config))
        print(score)

        # Assert that prediction corresponds to gold
        assert pytest.approx(1.0) == score 
                 
    def test_xldurel_corr_cosine_cut_wsi_ger_dwugde_comedi_test(self) -> None:

        # Compose hydra config
        config = compose(
            config_name="config",
            return_hydra_config=True,
            overrides=overrides(
                {
                    "task": "wsi",
                    "task.model.wic.ckpt": "sachinn1/xl-durel",
                    "task/wic@task.model.wic": "contextual_embedder",
                    "task/wic/metric@task.model.wic.similarity_metric": "cosine_cut",
                    "task.model.wic.similarity_metric.thresholds": [0.32997490400345, 0.46455512615346295, 0.5999736878501423], # German thresholds
                    "task.model.wic.similarity_metric.labels": [1, 2, 3, 4], # Can be omitted as specified as default in config
                    "task/wsi@task.model": "cluster_correlation",
                    "task.model.max_senses": 5,
                    "task.model.max_iter": 10,
                    "task.model.reps": 2,
                    "task.model.threshold": 2.5,
                    "dataset": "dwug_de_300",
                    "dataset/split": "comedi_test",
                    "dataset/spelling_normalization": "none",
                    "dataset/preprocessing": "raw",
                    # has very few usages
                    "evaluation": "wsi",
                    "evaluation/plotter": "none",
                }
            ),
        )

        # Run
        score, predictions = run(*instantiate(config))
        print(score)

        # Assert that prediction corresponds to gold
        assert score > 0.6 # observed results: 0.661955967737056, 0.6760793914314148


if __name__ == "__main__":

    unittest.main()
