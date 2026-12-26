"""Collect the results of the COMEDI experiment scripts and write a summary.

Used by experiments/comedi_apd_compare_all.sh and experiments/comedi_cluster_jsd.sh,
which store every run in

    <out-dir>/runs/<split>/<model>/<metric>/<cluster threshold>/<language>/<dataset>/<evaluation>/

with Hydra's result.json and predictions.csv in it.

Commands:
    summarize          write <out-dir>/summary.md, <out-dir>/summary.tsv and
                       <out-dir>/summary_pooled.tsv (Spearman over all lemmas pooled)
    select-thresholds  pick the clustering threshold per language and model from the
                       comedi_dev WSI runs (mean per-lemma ARI) and write it as a TSV;
                       also writes <out-dir>/dev_sweep.tsv (mean per threshold) and
                       <out-dir>/dev_per_lemma.tsv (ARI of every lemma in every dev run)

Both only read the run folders, so they can be re-run at any time, also while the
experiment is still running.

Per-lemma ARI: the WSI evaluation of main.py computes one ARI over the uses of all
lemmas together. Cluster ids restart at 0 for every lemma, both in the gold
clusters and in the predictions, so that score mixes up clusters of different
lemmas. Here ARI is computed per lemma (uses mapped to lemmas with the dataset's
clusters/opt/<lemma>.csv files, noise uses with gold cluster -1 left out) and
averaged over lemmas.
"""

import argparse
import csv
import datetime
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

MODEL_NAMES = {"xl-lexeme": "XL-Lexeme", "xl-durel": "XL-DURel"}
MODEL_ORDER = ["xl-lexeme", "xl-durel"]
METRIC_ORDER = ["cosine", "cosine_cut"]
LANGUAGE_ORDER = ["chinese", "english", "german", "norwegian", "spanish", "swedish"]


@dataclass
class Run:
    path: Path
    split: str
    model: str
    metric: str
    cluster_threshold: str
    language: str
    dataset: str
    evaluation: str
    score: float | None  # None: no result.json (failed, not run yet, or running)
    n_lemmas: int | None

    @property
    def status(self) -> str:
        if self.score is None:
            return "missing"
        if math.isnan(self.score):
            return "nan"
        return "ok"


def read_runs(out_dir: Path) -> list[Run]:
    runs = []
    runs_dir = out_dir / "runs"
    if not runs_dir.exists():
        return runs
    for run_dir in sorted(p for p in runs_dir.glob("*/*/*/*/*/*/*") if p.is_dir()):
        parts = run_dir.relative_to(runs_dir).parts
        score, n_rows = None, None
        result = run_dir / "result.json"
        if result.exists():
            with result.open(encoding="utf8") as f:
                value = json.load(f)["score"]
            score = float("nan") if value is None else float(value)
        predictions = run_dir / "predictions.csv"
        if predictions.exists():
            with predictions.open(encoding="utf8") as f:
                n_rows = max(sum(1 for _ in f) - 1, 0)  # minus the header
        runs.append(Run(run_dir, *parts, score=score, n_lemmas=n_rows))
    return runs


def ordered(values, order):
    values = set(values)
    return [v for v in order if v in values] + sorted(values - set(order))


def fmt(score: float | None, digits: int = 3) -> str:
    if score is None:
        return "—"
    if math.isnan(score):
        return "nan"
    return f"{score:.{digits}f}"


def mean(values) -> float | None:
    values = [v for v in values if v is not None and not math.isnan(v)]
    return sum(values) / len(values) if values else None


def weighted_mean(pairs) -> float | None:
    pairs = [(s, n) for s, n in pairs if s is not None and not math.isnan(s) and n]
    total = sum(n for _, n in pairs)
    return sum(s * n for s, n in pairs) / total if total else None


def write_tsv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


# ------------------------------------------------------------------ per-lemma ARI

def dataset_path(run: Run) -> Path:
    """The dataset folder of a run: $DATA_DIR (default wug) / dataset.path from its config."""
    name = run.dataset
    config = run.path / ".hydra" / "config.yaml"
    if config.exists():
        import yaml

        with config.open(encoding="utf8") as f:
            name = (yaml.safe_load(f).get("dataset") or {}).get("path") or name
    return Path(os.getenv("DATA_DIR") or "wug") / name


_use_to_lemma_cache: dict[Path, dict[str, str]] = {}


def use_to_lemma(path: Path) -> dict[str, str]:
    """Map use identifiers to lemmas with the dataset's clusters/opt/<lemma>.csv files."""
    if path not in _use_to_lemma_cache:
        mapping = {}
        cluster_dir = path / "clusters" / "opt"
        if not cluster_dir.is_dir():
            raise FileNotFoundError(f"No cluster files in {cluster_dir} (set DATA_DIR?)")
        for file in cluster_dir.glob("*.csv"):
            with file.open(encoding="utf8") as f:
                for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                    mapping[row["identifier"]] = file.stem
        _use_to_lemma_cache[path] = mapping
    return _use_to_lemma_cache[path]


def per_lemma_ari(run: Run) -> dict[str, tuple[float, int]] | None:
    """ARI per lemma of a WSI run, from its predictions.csv (instance, prediction, label).

    Returns lemma -> (ARI, number of uses scored), or None for a run without results.
    """
    from sklearn.metrics import adjusted_rand_score

    predictions = run.path / "predictions.csv"
    if run.score is None or not predictions.exists():
        return None
    lemma_of = use_to_lemma(dataset_path(run))

    by_lemma = defaultdict(lambda: ([], []))
    with predictions.open(encoding="utf8") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            label = row["label"]
            if label in ("", "nan", "NaN"):
                continue  # noise cluster (-1) in the gold data
            gold, pred = by_lemma[lemma_of[row["instance"]]]
            gold.append(float(label))
            pred.append(float(row["prediction"]))

    return {lemma: (adjusted_rand_score(gold, pred), len(gold))
            for lemma, (gold, pred) in sorted(by_lemma.items()) if len(gold) >= 2}


# ------------------------------------------------------------------ threshold selection

def select_thresholds(out_dir: Path, output: Path) -> None:
    runs = [r for r in read_runs(out_dir)
            if r.split == "comedi_dev" and r.metric == "cosine" and r.evaluation == "wsi"]
    if not runs:
        raise SystemExit(f"No comedi_dev WSI runs in {out_dir / 'runs'}")

    groups = defaultdict(list)
    for run in runs:
        groups[(run.language, run.model, run.cluster_threshold)].append(run)

    sweep_rows, selected_rows, lemma_rows = [], [], []
    for language in ordered({k[0] for k in groups}, LANGUAGE_ORDER):
        for model in ordered({k[1] for k in groups if k[0] == language}, MODEL_ORDER):
            candidates = []
            for threshold in sorted({k[2] for k in groups if k[:2] == (language, model)}, key=float):
                lemma_aris, pooled, n_datasets = [], [], 0
                for run in groups[(language, model, threshold)]:
                    aris = per_lemma_ari(run)
                    if aris is None:
                        continue  # failed or missing: leave out
                    n_datasets += 1
                    lemma_aris += [ari for ari, _ in aris.values()]
                    pooled.append(run.score)
                    lemma_rows += [[language, model, threshold, run.dataset, lemma, f"{ari:.4f}", n_uses]
                                   for lemma, (ari, n_uses) in aris.items()]
                objective = mean(lemma_aris)
                candidates.append((threshold, objective, n_datasets, len(lemma_aris)))
                sweep_rows.append([language, model, threshold, fmt(objective, 4),
                                   fmt(mean(pooled), 4), n_datasets, len(lemma_aris)])

            # only compare thresholds that cover the same lemmas (a failed run would
            # otherwise make a threshold look better or worse)
            full = max(c[3] for c in candidates)
            valid = [c for c in candidates if c[3] == full and c[1] is not None]
            if not valid:
                print(f"[select] {language} / {model}: no usable dev results")
                continue
            # highest mean per-lemma ARI; on a tie the lowest threshold
            best = max(valid, key=lambda c: (round(c[1], 10), -float(c[0])))
            selected_rows.append([language, model, best[0], fmt(best[1], 4), best[2], best[3]])
            print(f"[select] {language} / {model}: threshold {best[0]} (dev ARI {fmt(best[1], 4)})")

    write_tsv(output, ["language", "model", "threshold", "dev_ari", "n_datasets", "n_lemmas"],
              selected_rows)
    write_tsv(out_dir / "dev_sweep.tsv",
              ["language", "model", "threshold", "dev_ari", "pooled_ari", "n_datasets", "n_lemmas"],
              sweep_rows)
    write_tsv(out_dir / "dev_per_lemma.tsv",
              ["language", "model", "threshold", "dataset", "lemma", "ari", "n_uses"],
              lemma_rows)


# ------------------------------------------------------------------ summary

def results_table(runs: list[Run]) -> list[str]:
    """One row per dataset, one column per model and metric. Higher is better."""
    columns = [(m, s) for m in ordered({r.model for r in runs}, MODEL_ORDER)
               for s in ordered({r.metric for r in runs}, METRIC_ORDER)]
    cell = {(r.language, r.dataset, r.model, r.metric): r for r in runs}

    header = ["Language", "Dataset", "Lemmas"] + [f"{MODEL_NAMES.get(m, m)} {s}" for m, s in columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]

    per_column = defaultdict(list)
    for language in ordered({r.language for r in runs}, LANGUAGE_ORDER):
        for dataset in sorted({r.dataset for r in runs if r.language == language}):
            row_runs = [cell.get((language, dataset, m, s)) for m, s in columns]
            n = next((r.n_lemmas for r in row_runs if r and r.n_lemmas), None)
            scores = [r.score if r else None for r in row_runs]
            valid = [s for s in scores if s is not None and not math.isnan(s)]
            best = max(valid) if len(valid) > 1 else None
            cells = []
            for column, score in zip(columns, scores):
                cells.append(f"**{fmt(score)}**" if best is not None and score == best else fmt(score))
                per_column[column].append((score, n))
            lines.append("| " + " | ".join([language, dataset, str(n or "—")] + cells) + " |")

    lines.append("| **mean** | | | " + " | ".join(
        fmt(mean(s for s, _ in per_column[c])) for c in columns) + " |")
    lines.append("| **weighted mean** (by lemmas) | | | " + " | ".join(
        fmt(weighted_mean(per_column[c])) for c in columns) + " |")
    return lines


def read_predictions(run: Run) -> list[tuple[float, float]]:
    """(prediction, label) of every lemma in a test run, from its predictions.csv."""
    pairs = []
    path = run.path / "predictions.csv"
    if run.status != "ok" or not path.exists():
        return pairs
    with path.open(encoding="utf8") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            try:
                prediction, label = float(row["prediction"]), float(row["label"])
            except (KeyError, ValueError):
                continue
            if not (math.isnan(prediction) or math.isnan(label)):
                pairs.append((prediction, label))
    return pairs


def pooled_results(runs: list[Run]) -> list[dict]:
    """Spearman over the concatenated lemmas of all datasets and languages,
    one result per model and metric."""
    from scipy.stats import spearmanr

    all_datasets = {(r.language, r.dataset) for r in runs}
    results = []
    for model in ordered({r.model for r in runs}, MODEL_ORDER):
        for metric in ordered({r.metric for r in runs if r.model == model}, METRIC_ORDER):
            pairs, datasets = [], set()
            for run in runs:
                if (run.model, run.metric) != (model, metric):
                    continue
                run_pairs = read_predictions(run)
                if run_pairs:
                    pairs += run_pairs
                    datasets.add((run.language, run.dataset))
            rho, p = (float("nan"), float("nan"))
            if len(pairs) >= 3:
                rho, p = spearmanr([x for x, _ in pairs], [y for _, y in pairs])
            results.append({
                "model": model, "metric": metric, "spearman": float(rho), "p_value": float(p),
                "n_lemmas": len(pairs), "n_datasets": len(datasets),
                "n_languages": len({lang for lang, _ in datasets}),
                "missing_datasets": sorted(d for _, d in all_datasets - datasets),
            })
    return results


def pooled_table(results: list[dict]) -> list[str]:
    header = [""] + [f"{MODEL_NAMES.get(r['model'], r['model'])} {r['metric']}" for r in results]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    valid = [r["spearman"] for r in results if not math.isnan(r["spearman"])]
    best = max(valid) if len(valid) > 1 else None
    lines.append("| **Spearman** | " + " | ".join(
        f"**{fmt(r['spearman'])}**" if best is not None and r["spearman"] == best else fmt(r["spearman"])
        for r in results) + " |")
    lines.append("| p-value | " + " | ".join(
        "nan" if math.isnan(r["p_value"]) else f"{r['p_value']:.2g}" for r in results) + " |")
    lines.append("| Lemmas | " + " | ".join(str(r["n_lemmas"]) for r in results) + " |")
    lines.append("| Datasets | " + " | ".join(str(r["n_datasets"]) for r in results) + " |")
    lines.append("| Languages | " + " | ".join(str(r["n_languages"]) for r in results) + " |")
    return lines


def language_table(runs: list[Run]) -> list[str]:
    """Mean per language over its datasets."""
    columns = [(m, s) for m in ordered({r.model for r in runs}, MODEL_ORDER)
               for s in ordered({r.metric for r in runs}, METRIC_ORDER)]
    header = ["Language", "Datasets"] + [f"{MODEL_NAMES.get(m, m)} {s}" for m, s in columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for language in ordered({r.language for r in runs}, LANGUAGE_ORDER):
        lang_runs = [r for r in runs if r.language == language]
        cells = [fmt(mean(r.score for r in lang_runs if (r.model, r.metric) == c and r.score is not None))
                 for c in columns]
        lines.append("| " + " | ".join([language, str(len({r.dataset for r in lang_runs}))] + cells) + " |")
    return lines


def summarize(out_dir: Path, title: str, selected_thresholds: Path | None) -> None:
    all_runs = read_runs(out_dir)
    test_runs = [r for r in all_runs if r.split == "comedi_test" and r.evaluation == "change_graded"]

    write_tsv(
        out_dir / "summary.tsv",
        ["split", "model", "metric", "cluster_threshold", "language", "dataset",
         "evaluation", "score", "n_rows", "status"],
        [[r.split, r.model, r.metric, r.cluster_threshold, r.language, r.dataset,
          r.evaluation, "" if r.score is None else r.score, r.n_lemmas or "", r.status]
         for r in all_runs],
    )

    md = [f"# {title}", "",
          f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M} from `{out_dir}/runs/`.", "",
          "## Setup", "",
          "- **Split:** `comedi_test`, preprocessing `raw`, no spelling normalization.",
          "- **Datasets:** the COMEDI datasets with graded change labels "
          "(Russian, DURel and SURel have none and are not included).",
          "- **Models:** XL-Lexeme (`pierluigic/xl-lexeme`), XL-DURel (`sachinn1/xl-durel`).",
          "- **Similarity:** `cosine`, and `cosine_cut`, which maps cosine to the DURel scale 1–4 "
          "with the per-language thresholds from the XL-DURel paper's appendix (Table 5).",
          "- **Score:** Spearman correlation between predicted and gold graded change "
          "(`change_graded`), per dataset. **Bold** marks the best score in a row.",
          "- `—`: no result (run failed or missing); `nan`: Spearman undefined, e.g. constant predictions.",
          ""]

    if selected_thresholds is not None and selected_thresholds.exists():
        md += ["### Clustering thresholds", "",
               "Correlation clustering uses edge weight = similarity − threshold.", "",
               "- **cosine:** chosen per language and model on `comedi_dev` by WSI performance of "
               "`cluster_correlation`: 10 thresholds evenly spaced from the language's first to its "
               "third paper threshold, scored by ARI per lemma, averaged over the language's dev "
               "lemmas. On a tie the lower threshold wins.",
               "- **cosine_cut:** the similarities are DURel labels 1–4, so a fixed cut-off between "
               "the scale's halves is used instead (value below the table).", "",
               "| Language | Model | Threshold | Dev ARI (mean per lemma) | Dev datasets | Dev lemmas |",
               "|---|---|---|---|---|---|"]
        for row in read_tsv(selected_thresholds):
            md.append(f"| {row['language']} | {MODEL_NAMES.get(row['model'], row['model'])} | "
                      f"{row['threshold']} | {row['dev_ari']} | {row['n_datasets']} | {row['n_lemmas']} |")
        md.append("")
        cut = sorted({r.cluster_threshold for r in test_runs if r.metric == "cosine_cut"})
        if cut:
            md += [f"cosine_cut clustering threshold used: {', '.join(cut)}.", ""]

    md += ["## Results: change_graded", "", "### Per dataset", ""]
    md += results_table(test_runs)
    md += ["", "### Per language (mean over datasets)", ""]
    md += language_table(test_runs)
    md.append("")

    pooled = pooled_results(test_runs)
    if pooled:
        md += ["### All lemmas pooled (all datasets and languages)", "",
               "The lemma predictions of all test runs of a model and similarity, concatenated "
               "over all datasets and languages, with one Spearman correlation over them. Unlike "
               "the means above, every lemma counts once and large datasets count more. Datasets "
               "differ in how their gold change scores and the predictions are distributed, and "
               "pooling mixes these scales, so read it next to the per-dataset scores.", ""]
        md += pooled_table(pooled)
        incomplete = [r for r in pooled if r["missing_datasets"]]
        for r in incomplete:
            md.append(f"\n{MODEL_NAMES.get(r['model'], r['model'])} {r['metric']}: without "
                      f"{', '.join(r['missing_datasets'])} (no result).")
        md.append("")
        write_tsv(out_dir / "summary_pooled.tsv",
                  ["model", "metric", "spearman", "p_value", "n_lemmas", "n_datasets", "n_languages",
                   "missing_datasets"],
                  [[r["model"], r["metric"], r["spearman"], r["p_value"], r["n_lemmas"], r["n_datasets"],
                    r["n_languages"], ",".join(r["missing_datasets"])] for r in pooled])

    dev_sweep = out_dir / "dev_sweep.tsv"
    if dev_sweep.exists():
        rows = read_tsv(dev_sweep)
        selected = {}
        if selected_thresholds is not None and selected_thresholds.exists():
            selected = {(r["language"], r["model"]): r["threshold"] for r in read_tsv(selected_thresholds)}
        md += ["## Dev sweep: WSI with cluster_correlation and cosine", "",
               "Mean per-lemma ARI on `comedi_dev` for each threshold; **bold** = selected. "
               "In brackets: the pooled ARI that main.py reports (all lemmas together, "
               "see the note in summarize_comedi.py). The ARI of every lemma is in "
               "`dev_per_lemma.tsv`.", ""]
        n_cols = max(sum(1 for r in rows if (r["model"], r["language"]) == key)
                     for key in {(r["model"], r["language"]) for r in rows})
        for model in ordered({r["model"] for r in rows}, MODEL_ORDER):
            md += [f"### {MODEL_NAMES.get(model, model)}", "",
                   "| Language | " + " | ".join(f"t{i}" for i in range(1, n_cols + 1)) + " |",
                   "|---|" + "---|" * n_cols]
            for language in ordered({r["language"] for r in rows if r["model"] == model}, LANGUAGE_ORDER):
                lang_rows = sorted((r for r in rows if (r["model"], r["language"]) == (model, language)),
                                   key=lambda r: float(r["threshold"]))
                cells = []
                for r in lang_rows:
                    text = f"{r['threshold']}: {r['dev_ari']} ({r['pooled_ari']})"
                    cells.append(f"**{text}**" if selected.get((language, model)) == r["threshold"] else text)
                md.append(f"| {language} | " + " | ".join(cells) + " |")
            md.append("")

    problems = [r for r in all_runs if r.status != "ok"]
    md += ["## Runs without a valid score", ""]
    if problems:
        md += ["| Split | Model | Metric | Threshold | Dataset | Evaluation | Status |",
               "|---|---|---|---|---|---|---|"]
        for r in problems:
            md.append(f"| {r.split} | {r.model} | {r.metric} | {r.cluster_threshold} | "
                      f"{r.dataset} | {r.evaluation} | {r.status} |")
        failed = out_dir / "failed.txt"
        if failed.exists():
            md += ["", f"Failed runs are also listed in `{failed}`; their logs are in each run folder."]
    else:
        md.append("None.")
    md += ["", f"{sum(r.status == 'ok' for r in test_runs)} of {len(test_runs)} test runs have a score."]

    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf8")
    print(f"[summary] wrote {out_dir / 'summary.md'} and {out_dir / 'summary.tsv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("summarize", help="write summary.md and summary.tsv")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--title", default="COMEDI results")
    p.add_argument("--selected-thresholds", type=Path, default=None)

    p = sub.add_parser("select-thresholds", help="pick the clustering threshold per language and model on dev")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "summarize":
        summarize(args.out_dir, args.title, args.selected_thresholds)
    else:
        select_thresholds(args.out_dir, args.output)


if __name__ == "__main__":
    main()
