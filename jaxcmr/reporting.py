"""Notebook displays and numeric exports for behavioural analyses and model fits."""

from pathlib import Path


def show_files(paths):
    """Show portable filenames and download links in interactive notebooks."""
    import sys
    from importlib import import_module

    from IPython.display import FileLink, display

    if "google.colab" in sys.modules:
        # Both modules are provided by Colab and optional for local users.
        files = import_module("google.colab.files")
        widgets = import_module("ipywidgets")
        for path in map(Path, paths):
            button = widgets.Button(description="Download " + path.suffix[1:].upper())
            button.on_click(lambda _, file=path: files.download(str(file)))
            print(path.name)
            display(button)
        return

    for path in map(Path, paths):
        if path.is_relative_to(Path.cwd()):
            display(FileLink(str(path.relative_to(Path.cwd()))))
        else:
            print(path)


def display_results(summary, paths):
    """Preview readable intervals without rounding the exported data."""
    import pandas as pd
    from IPython.display import display

    frame = pd.DataFrame(summary)
    with pd.option_context("display.precision", 4, "display.max_rows", 20):
        display(frame)
    show_files(paths)


class CurveTables:
    """Collect numeric outputs from the same participant rows used to draw a figure."""

    def __init__(self, analysis, confidence_level):
        self.analysis = analysis
        self.confidence_level = confidence_level
        self.participants = []
        self.summary = []

    def add_panel(
        self,
        curves,
        panel,
        comparison,
        data_labels,
        *,
        categories=None,
        edges=None,
        **indices,
    ):
        """Identify each curve by file, condition and any category split."""
        import numpy as np

        groups = categories if categories is not None else [None]
        if len(curves) != len(panel["datasets"]) * len(groups):
            raise ValueError("Expected one result per group and category.")
        for i, curve in enumerate(curves):
            file_index, category_index = divmod(i, len(groups))
            label = panel["labels"][file_index]
            dataset, condition = (
                (data_labels[0], label)
                if comparison == "conditions"
                else (label, panel["title"])
            )
            subjects = np.asarray(panel["datasets"][file_index]["subject"]).ravel()
            ids = np.unique(subjects[np.asarray(panel["trial_masks"][file_index])])
            keys = dict(Dataset=dataset, Condition=condition, **indices)
            if categories is not None:
                keys["category"] = groups[category_index]
            self._add_curve(curve, ids, keys, edges)

    def _add_curve(self, curve, ids, keys, edges=None):
        for j, x in enumerate(curve["x"]):
            point = dict(keys)
            if self.analysis == "crp":
                point["lag"] = x
            elif self.analysis == "distcrp":
                if edges is None:
                    raise ValueError("Supply the bin edges used for the distance CRP.")
                point.update(
                    bin=j + 1,
                    distance=x,
                    left=edges[j - 1] if j else None,
                    right=edges[j] if j < len(edges) else None,
                )
            elif self.analysis == "catcrp":
                point["relationship"] = "same" if x == 0 else "different"
            elif self.analysis == "termination_probability":
                point.update(
                    output_position=x,
                    recalls=x - 1,
                    terminal_bin=j == len(curve["x"]) - 1,
                )
            elif self.analysis == "cat_recall_rate":
                point["category"] = x
            else:
                point["study_position"] = x
            self.summary.append(
                dict(
                    **point,
                    **{k: curve[k][j] for k in ("n", "mean", "low", "high")},
                    confidence_level=self.confidence_level,
                )
            )
            if ids is not None:
                self.participants.extend(
                    dict(**point, Subject=subject, value=value)
                    for subject, value in zip(ids, curve["values"][:, j], strict=True)
                )

    def add_categories(self, curves, title, labels, comparison):
        """Preserve category-rate templates' separate wide participant table."""
        for curve, label in zip(curves, labels, strict=True):
            dataset, condition = (
                (title, label) if comparison == "conditions" else (label, title)
            )
            self._add_curve(curve, None, {"Dataset": dataset, "Condition": condition})

    def export(self, directory):
        """Save full precision tables and show the download links."""
        import pandas as pd

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        summary_path = directory / "summary_intervals.csv"
        pd.DataFrame(self.summary).to_csv(summary_path, index=False)
        if self.analysis == "cat_recall_rate":
            participant_path = directory / "participant_category_rates.csv"
        else:
            participant_path = directory / f"participant_{self.analysis}.csv"
            pd.DataFrame(self.participants).to_csv(participant_path, index=False)
        display_results(self.summary, [participant_path, summary_path])


def read_pooled_scores(path: Path) -> dict:
    """Sum saved log likelihoods for pooled fits to the same lists.

    Each CSV row gives one model's natural log likelihood for one list.
    Models must cover the same list IDs under the same dataset, likelihood
    and stopping convention. The number of free parameters and optional
    convergence flag describe the pooled fit, so each stays constant across
    its lists. The caller is responsible for the declared scoring conventions.
    """
    import csv
    import math

    common = ("dataset", "likelihood", "stopping_rule")
    required = {"model", "list_id", "log_likelihood", "free_parameters", *common}
    settings = {}
    scores = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing score columns: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, start=2):
            if not all((row[key] or "").strip() for key in required):
                raise ValueError(f"Missing score information on row {line}.")
            model, list_id = row["model"].strip(), row["list_id"].strip()
            k = int(row["free_parameters"])
            value = float(row["log_likelihood"])
            if k < 0 or not math.isfinite(value) or value > 0:
                raise ValueError(f"Invalid parameter count or log probability on row {line}.")
            flag = (row.get("converged") or "").strip().lower()
            if flag not in ("", "true", "false"):
                raise ValueError(f"Expected true, false or a blank for converged on row {line}.")
            converged = flag == "true" if flag else None
            for field in common:
                if settings.setdefault(field, row[field]) != row[field]:
                    raise ValueError(f"All scores must have the same {field}.")
            count, flag, values = scores.setdefault(model, (k, converged, {}))
            if count != k or flag != converged:
                raise ValueError(f"Inconsistent parameter count or convergence for {model}.")
            if list_id in values:
                raise ValueError(f"Duplicate score for {model}, list {list_id}.")
            values[list_id] = value

    if len(scores) < 2:
        raise ValueError("Supply saved scores for at least two pooled models.")
    list_ids = next(iter(scores.values()))[2].keys()
    if any(values.keys() != list_ids for _, _, values in scores.values()):
        raise ValueError("Every model must have a score for the same lists.")
    return {
        **settings,
        "list_count": len(list_ids),
        "models": {
            name: {
                "log_likelihood": math.fsum(values.values()),
                "free_parameters": count,
                "converged": converged,
            }
            for name, (count, converged, values) in scores.items()
        },
    }
