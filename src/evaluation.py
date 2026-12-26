import json
import numpy as np
from abc import ABC
from typing import Any, Callable, Literal, TypeAlias, TypedDict, TypeVar

import pandas as pd
from pandas import DataFrame
from pydantic import BaseModel, Field

from src.plots import Plotter

EvaluationTask: TypeAlias = Literal[
    "wic", "binary_wic", "change_graded", "change_binary", "compare", "wsi"
]
K = TypeVar("K", str, tuple[str, str])
V = TypeVar("V", int, float)

class DatasetMetadata(TypedDict):
    """_summary_

    :param TypedDict: _description_
    :type TypedDict: _type_
    """    
    name: str
    version: str

class Evaluation(BaseModel, ABC):
    """_summary_

    :param BaseModel: _description_
    :type BaseModel: _type_
    :param ABC: _description_
    :type ABC: _type_
    :return: _description_
    :rtype: _type_
    """    
    task: EvaluationTask
    metric: Callable[[list[float | int], list[float | int]], Any]
    plotter: Plotter | None = Field(...)

    def __call__(self, predictions: dict[K, V], labels: dict[K, V], groups: dict[K, str] | None = None) -> int | float:
        """With groups (instance -> group, e.g. use -> lemma), the metric is computed
        per group and averaged, instead of over all instances together."""
        if self.plotter is not None:
            self.plotter(predictions=predictions, labels=labels)

        results = self.combine_inputs(labels=labels, predictions=predictions)

        y_true = np.array(results.label.tolist())
        y_pred = np.array(results.prediction.tolist())
        #print(results)
        
        #assert not np.isnan(y_true).any() # there can be nan e.g. for 0-judgments in WiC evaluation
        assert not np.isnan(y_pred).any()
                
        results.to_csv("predictions.csv", sep="\t")

        mask = ~np.isnan(y_true) # mask and remove nan in the ground truth, needed for WSI evaluation for noise cluster
        y_true, y_pred = y_true[mask], y_pred[mask]

        if groups is None:
            result = {"score": self.metric(y_true, y_pred), "metric": self.metric.func.__name__}
        else:
            instance_groups = np.array([groups[i] for i in results.instance[mask]])
            per_group = {
                str(g): float(self.metric(y_true[instance_groups == g], y_pred[instance_groups == g]))
                for g in np.unique(instance_groups)
            }
            result = {
                "score": float(np.mean(list(per_group.values()))),
                "metric": f"mean per-group {self.metric.func.__name__}",
                "per_group": per_group,
            }

        with open(file="result.json", mode="w", encoding="utf8") as f:
            f.write(json.dumps(result, indent=4))
        return result["score"]

    @staticmethod
    def combine_inputs(labels: dict[K, V], predictions: dict[K, V]) -> DataFrame:
        """Take results as input, combine the instance column and merge all other data. 

        :param labels: the true value
        :type labels: dict[K, V]
        :param predictions: the value predicted by model
        :type predictions: dict[K, V]
        :return: a dataframe with three columns: instances, predictions, labels
        :rtype: DataFrame

        """        
        labels_df = DataFrame(
            {"instance": list(labels.keys()), "label": list(labels.values())}
        )
        predictions_df = DataFrame(
            {
                "instance": list(predictions.keys()),
                "prediction": list(predictions.values()),
            }
        )

        assert set(labels_df["instance"].tolist()) >= set(predictions_df["instance"].tolist()) # note that there can be more labels than predictions as labels are generated for the full dataset while use pairs are generated per lemma excluding those not in the split or not used for test_on
        
        merged = pd.merge(
            left=labels_df,
            right=predictions_df,
            how="right", # get all labels for existing predictions
            on="instance",
            validate="one_to_one",
        )
        
        assert len(predictions_df) == len(merged)

        merged = merged[["instance", "prediction", "label"]]
        
        assert predictions_df[["instance", "prediction"]].to_dict() == merged[["instance", "prediction"]].to_dict()

        return merged