"""Notebook displays and numeric exports for handover workflows."""

from pathlib import Path


def show_files(paths):
    """Show portable filenames and download links in interactive notebooks."""
    from IPython.display import FileLink, display
    import sys

    for path in map(Path, paths):
        if "google.colab" in sys.modules:
            from google.colab import files
            from ipywidgets import Button

            button = Button(description="Download " + path.suffix[1:].upper())
            button.on_click(lambda _, file=path: files.download(str(file)))
            print(path.name)
            display(button)
        elif path.is_relative_to(Path.cwd()):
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
        self, curves, panel, comparison, data_labels, *, categories=None, edges=None, **indices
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
                (data_labels[0], label) if comparison == "conditions" else (label, panel["title"])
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
                    output_position=x, recalls=x - 1, terminal_bin=j == len(curve["x"]) - 1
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
            dataset, condition = (title, label) if comparison == "conditions" else (label, title)
            self._add_curve(curve, None, dict(Dataset=dataset, Condition=condition))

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
