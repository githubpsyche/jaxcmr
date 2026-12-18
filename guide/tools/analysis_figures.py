"""Illustrate the behavioural methods using the templates' saved figures and tables."""

import base64
import json
from io import BytesIO

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


# Choose one panel per measure. Multi-panel templates show mixed lists first,
# emotional lists second and neutral lists third.
PANELS = {
    "spc": 0, "pnr": 0, "crp": 2, "distcrp": 0, "lagrank": 0, "distrank": 0,
    "cat_recall_rate": 0, "cat_spc": 0, "catcrp": 0,
}


def _panel(notebook, index):
    images = [
        output["data"]["image/png"]
        for cell in json.loads(notebook)["cells"]
        for output in cell.get("outputs", [])
        if "image/png" in output.get("data", {})
    ]
    return base64.b64decode("".join(images[index]))


def _axes(xlabel, ylabel):
    axis = Figure(figsize=(5.25, 3.25), constrained_layout=True).subplots()
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#e5e5e5")
    axis.set(xlabel=xlabel, ylabel=ylabel)
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.tick_params(length=3)
    return axis


def _png(axis):
    stream = BytesIO()
    axis.figure.savefig(stream, format="png", dpi=180, facecolor="white")
    return stream.getvalue()


def _curve(axis, rows, column, **options):
    errors = np.array([rows["mean"] - rows.low, rows.high - rows["mean"]])
    axis.errorbar(rows[column].to_numpy(), rows["mean"].to_numpy(), yerr=errors, capsize=3,
                  markersize=5, elinewidth=1, **options)


def _recall(spc, pnr):
    axis = _axes("Study position", "Recall probability")
    _curve(axis, spc, "study_position", fmt="o-", label="Recalled at any point")
    _curve(axis, pnr, "study_position", fmt="s--", label="Recalled first", color="#b55107")
    axis.set(xticks=spc.study_position, ylim=(0, 1))
    axis.legend(loc="upper center", ncol=2, columnspacing=1.1, frameon=False)
    return _png(axis)


def _stopping(rows):
    # Use a short axis label so the explanation of the last bin fits in the caption.
    axis = _axes("Number of recalls", "Probability of stopping")
    last = rows.loc[rows.terminal_bin, "recalls"].item()
    axis.axvspan(last - 0.5, last + 0.5, color="#e8e8e8")
    _curve(axis, rows, "recalls", fmt="o-")
    axis.set_xticks(rows.recalls, [f"{n}+" if n == last else str(n) for n in rows.recalls])
    axis.set(xlim=(-0.5, last + 0.5), ylim=(-0.04, 1.05))
    return _png(axis)


def _participants(scores, point):
    values = np.sort(scores.dropna().to_numpy())
    if len(values) != point.n or not np.isclose(values.mean(), point["mean"]):
        raise ValueError("The lag +1 participant scores and group estimate disagree.")
    axis = _axes("Participants ordered by score", "Probability at lag +1")
    axis.scatter(np.arange(1, len(values) + 1), values, s=5, linewidths=0, color="#1f77b4")
    axis.axhline(point["mean"], color="#a44502", linestyle="--", linewidth=1.5)
    axis.text(3, point["mean"] + 0.035, f"Mean {point['mean']:.1%}", color="#8c3900")
    axis.set(xlim=(-1, len(values) + 2), ylim=(-0.04, 1.05), xticks=[])
    return _png(axis)


def _interval(rows, point):
    axis = _axes("Lag", "Transition probability")
    _curve(axis, rows, "lag", fmt="o-", color="#637889")
    _curve(axis, rows[rows.lag == 1], "lag", fmt="o", color="#b55107", zorder=4)
    for key, label in (("high", "Upper"), ("mean", "Mean"), ("low", "Lower")):
        axis.annotate(f"{label}  {point[key]:.1%}", (1, point[key]), xytext=(-10, 0),
                      textcoords="offset points", ha="right", va="center", color="#8c3900")
    axis.set(xticks=rows.lag, xlim=(-5.5, 5.5), ylim=(0, 0.32))
    return _png(axis)


def analysis_figures(templates, prepared):
    """Return the page illustrations without executing notebooks or resampling."""
    results = templates / "results"

    def table(name, condition, filename="summary_intervals.csv"):
        data = pd.read_csv(BytesIO(prepared[results / name / filename]))
        return data[(data.Dataset == "Observed") & (data.Condition == condition)]

    figures = {
        results / name / "example.png": _panel(prepared[templates / f"{name}.ipynb"], index)
        for name, index in PANELS.items()
    }
    first = table("pnr", "Mixed")
    figures[results / "spc/first-and-any.png"] = _recall(
        table("spc", "Mixed"), first[first.output_position == 1]
    )
    figures[results / "termination_probability/example.png"] = _stopping(
        table("termination_probability", "Mixed")
    )
    neutral = table("crp", "Pure neutral")
    point = neutral[neutral.lag == 1].iloc[0]
    scores = table("crp", "Pure neutral", "participant_crp.csv")
    figures[results / "crp/participants.png"] = _participants(scores[scores.lag == 1].value, point)
    figures[results / "crp/interval.png"] = _interval(neutral, point)
    return figures
