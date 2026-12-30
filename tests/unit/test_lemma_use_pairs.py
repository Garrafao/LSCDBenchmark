import csv
import functools
import os
import tempfile
import unittest
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.dataset import Dataset
from src.evaluation import Evaluation
from src.lemma import Lemma
from src.preprocessing import Raw
from src.use import Use
from src.utils.runner import run
from src.wic.model import PredictionCache, WICModel
from src.wrappers import spearmanr


class _DummyWICModel(WICModel):
    """Minimal deterministic WiC model for offline pipeline tests."""

    def as_df(self) -> pd.DataFrame:
        return pd.DataFrame()

    def predict(self, use_pairs: Iterable[tuple[Use, Use]], **kwargs) -> list[float]:
        return [float(i + 1) for i, _ in enumerate(use_pairs)]


def _write_tsv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, sep="\t", index=False, quoting=csv.QUOTE_NONE)


class TestLemmaUsePairs(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.preprocessing = Raw(spelling_normalization=None)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _make_lemma_dir(
        self,
        lemma_name: str,
        uses_rows: list[dict],
        judgments_rows: list[dict] | None = None,
        use_pairs_rows: list[dict] | None = None,
    ) -> Path:
        lemma_dir = self.root / lemma_name
        lemma_dir.mkdir(parents=True, exist_ok=True)
        _write_tsv(lemma_dir / "uses.csv", pd.DataFrame(uses_rows))
        if judgments_rows is not None:
            _write_tsv(lemma_dir / "judgments.csv", pd.DataFrame(judgments_rows))
        if use_pairs_rows is not None:
            _write_tsv(lemma_dir / "use_pairs.csv", pd.DataFrame(use_pairs_rows))
        return lemma_dir

    def test_annotated_all_skips_pairs_missing_from_uses(self) -> None:
        lemma_dir = self._make_lemma_dir(
            "affido",
            uses_rows=[
                {
                    "lemma": "affido",
                    "grouping": "1",
                    "identifier": "affido::1",
                    "pos": "N",
                    "context": "primo esempio di affido",
                    "indexes_target_token": "17:23",
                },
                {
                    "lemma": "affido",
                    "grouping": "2",
                    "identifier": "affido::2",
                    "pos": "N",
                    "context": "secondo esempio di affido",
                    "indexes_target_token": "19:25",
                },
            ],
            judgments_rows=[
                # Identifier affido::0 does not exist in uses.csv (as in dwug_it_300)
                {
                    "identifier1": "affido::1",
                    "identifier2": "affido::0",
                    "annotator": "ann1",
                    "judgment": 1.0,
                    "lemma": "affido",
                },
                {
                    "identifier1": "affido::1",
                    "identifier2": "affido::2",
                    "annotator": "ann1",
                    "judgment": 4.0,
                    "lemma": "affido",
                },
                {
                    "identifier1": "affido::1",
                    "identifier2": "affido::1",
                    "annotator": "ann1",
                    "judgment": 4.0,
                    "lemma": "affido",
                },
            ],
        )
        lemma = Lemma(groupings=("1", "2"), path=lemma_dir, preprocessing=self.preprocessing)

        pairs = lemma.use_pairs(group="ALL", sample="annotated")
        pair_ids = {(u1.identifier, u2.identifier) for u1, u2 in pairs}
        self.assertEqual(
            pair_ids,
            {("affido::1", "affido::2"), ("affido::1", "affido::1")},
        )

    def test_predefined_all_skips_pairs_missing_from_uses(self) -> None:
        lemma_dir = self._make_lemma_dir(
            "affido",
            uses_rows=[
                {
                    "lemma": "affido",
                    "grouping": "1",
                    "identifier": "u1",
                    "pos": "N",
                    "context": "primo esempio di affido",
                    "indexes_target_token": "17:23",
                },
                {
                    "lemma": "affido",
                    "grouping": "2",
                    "identifier": "u2",
                    "pos": "N",
                    "context": "secondo esempio di affido",
                    "indexes_target_token": "19:25",
                },
            ],
            use_pairs_rows=[
                {"lemma": "affido", "identifier1": "u1", "identifier2": "missing", "annotator": "a"},
                {"lemma": "affido", "identifier1": "u1", "identifier2": "u2", "annotator": "a"},
            ],
        )
        lemma = Lemma(groupings=("1", "2"), path=lemma_dir, preprocessing=self.preprocessing)

        pairs = lemma.use_pairs(group="ALL", sample="predefined")
        self.assertEqual([(u1.identifier, u2.identifier) for u1, u2 in pairs], [("u1", "u2")])

    def test_annotated_all_skips_pairs_outside_selected_groupings(self) -> None:
        lemma_dir = self._make_lemma_dir(
            "word",
            uses_rows=[
                {
                    "lemma": "word",
                    "grouping": "1",
                    "identifier": "u1",
                    "pos": "N",
                    "context": "first word context",
                    "indexes_target_token": "6:10",
                },
                {
                    "lemma": "word",
                    "grouping": "2",
                    "identifier": "u2",
                    "pos": "N",
                    "context": "second word context",
                    "indexes_target_token": "7:11",
                },
                {
                    "lemma": "word",
                    "grouping": "3",
                    "identifier": "u3",
                    "pos": "N",
                    "context": "third word context",
                    "indexes_target_token": "6:10",
                },
            ],
            judgments_rows=[
                {"identifier1": "u1", "identifier2": "u3", "annotator": "a", "judgment": 2.0},
                {"identifier1": "u1", "identifier2": "u2", "annotator": "a", "judgment": 3.0},
            ],
        )
        lemma = Lemma(groupings=("1", "2"), path=lemma_dir, preprocessing=self.preprocessing)

        pairs = lemma.use_pairs(group="ALL", sample="annotated")
        self.assertEqual([(u1.identifier, u2.identifier) for u1, u2 in pairs], [("u1", "u2")])

    def test_annotated_splits_preserve_valid_pairs(self) -> None:
        lemma_dir = self._make_lemma_dir(
            "word",
            uses_rows=[
                {
                    "lemma": "word",
                    "grouping": "1",
                    "identifier": "u1",
                    "pos": "N",
                    "context": "first word context",
                    "indexes_target_token": "6:10",
                },
                {
                    "lemma": "word",
                    "grouping": "1",
                    "identifier": "u2",
                    "pos": "N",
                    "context": "second word context",
                    "indexes_target_token": "7:11",
                },
                {
                    "lemma": "word",
                    "grouping": "2",
                    "identifier": "u3",
                    "pos": "N",
                    "context": "third word context",
                    "indexes_target_token": "6:10",
                },
                {
                    "lemma": "word",
                    "grouping": "2",
                    "identifier": "u4",
                    "pos": "N",
                    "context": "fourth word context",
                    "indexes_target_token": "7:11",
                },
            ],
            judgments_rows=[
                {"identifier1": "u1", "identifier2": "u2", "annotator": "a", "judgment": 4.0},
                {"identifier1": "u3", "identifier2": "u4", "annotator": "a", "judgment": 3.0},
                {"identifier1": "u1", "identifier2": "u3", "annotator": "a", "judgment": 1.0},
            ],
        )
        lemma = Lemma(groupings=("1", "2"), path=lemma_dir, preprocessing=self.preprocessing)

        self.assertEqual(len(lemma.use_pairs(group="ALL", sample="annotated")), 3)
        self.assertEqual(len(lemma.use_pairs(group="COMPARE", sample="annotated")), 1)
        self.assertEqual(len(lemma.use_pairs(group="EARLIER", sample="annotated")), 1)
        self.assertEqual(len(lemma.use_pairs(group="LATER", sample="annotated")), 1)

    def test_dataset_wic_run_with_missing_use_identifier(self) -> None:
        dataset_dir = self.root / "mini_dwug_it"
        lemma_dir = dataset_dir / "data" / "affido"
        lemma_dir.mkdir(parents=True, exist_ok=True)
        _write_tsv(
            lemma_dir / "uses.csv",
            pd.DataFrame(
                [
                    {
                        "lemma": "affido",
                        "grouping": "1",
                        "identifier": "affido::1",
                        "pos": "N",
                        "context": "primo esempio di affido",
                        "indexes_target_token": "17:23",
                    },
                    {
                        "lemma": "affido",
                        "grouping": "2",
                        "identifier": "affido::2",
                        "pos": "N",
                        "context": "secondo esempio di affido",
                        "indexes_target_token": "19:25",
                    },
                    {
                        "lemma": "affido",
                        "grouping": "2",
                        "identifier": "affido::3",
                        "pos": "N",
                        "context": "terzo esempio di affido",
                        "indexes_target_token": "17:23",
                    },
                ]
            ),
        )
        _write_tsv(
            lemma_dir / "judgments.csv",
            pd.DataFrame(
                [
                    {"identifier1": "affido::1", "identifier2": "affido::0", "annotator": "a", "judgment": 1.0},
                    {"identifier1": "affido::1", "identifier2": "affido::2", "annotator": "a", "judgment": 2.0},
                    {"identifier1": "affido::2", "identifier2": "affido::3", "annotator": "a", "judgment": 4.0},
                ]
            ),
        )

        old_data_dir = os.environ.get("DATA_DIR")
        old_cwd = os.getcwd()
        try:
            os.environ["DATA_DIR"] = str(self.root)
            os.chdir(self.root)
            dataset = Dataset(
                groupings=("1", "2"),
                type="test",
                split="full",
                exclude_annotators=[],
                path=Path("mini_dwug_it"),
                name="mini_dwug_it",
                standard_split={
                    "dev": [],
                    "dev1": [],
                    "dev2": [],
                    "test": ["affido"],
                    "full": ["affido"],
                    "comedi_dev": [],
                    "comedi_test": [],
                },
                test_on=None,
                cleaning=None,
                preprocessing=self.preprocessing,
                wic_use_pairs={"group": "ALL", "sample": "annotated"},
            )
            model = _DummyWICModel(
                prediction_cache=PredictionCache(
                    is_active=False,
                    path_prefix="test_dummy",
                    metadata={},
                )
            )
            evaluation = Evaluation(
                task="wic",
                metric=functools.partial(spearmanr, nan_policy="omit"),
                plotter=None,
            )
            score, predictions = run(dataset, model, evaluation)
            self.assertEqual(len(predictions), 2)
            self.assertAlmostEqual(score, 1.0)
        finally:
            os.chdir(old_cwd)
            if old_data_dir is None:
                os.environ.pop("DATA_DIR", None)
            else:
                os.environ["DATA_DIR"] = old_data_dir


if __name__ == "__main__":
    unittest.main()
