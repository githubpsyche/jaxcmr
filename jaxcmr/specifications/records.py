"""Fit settings, input files and tabular reports for the notebooks."""

import json
from pathlib import Path

import jax
import numpy as np
import pandas as pd

import jaxcmr
from jaxcmr.helpers import resolve_project_path

from .inputs import load_similarity
from .registry import parameter_table


def _portable(path, root):
    path = resolve_project_path(path, root)
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def run_settings(
    spec,
    *,
    root,
    data_path,
    loss,
    algorithm,
    search,
    pooled,
    trial_query,
    rows,
    cohort,
    enable_x64,
):
    """Record input paths and settings for a fit. Callers manage file versions."""
    inputs = {"data_path": _portable(data_path, root)}
    for key in ("embedding_path", "emotion_feature_path"):
        inputs[key] = _portable(spec[key], root) if spec.get(key) else ""
    return dict(
        **inputs,
        model_factory=spec["model_factory"],
        components=spec["components"],
        parameters=spec["parameters"],
        semantic_input=spec.get("semantic_input"),
        semantic_enabled=spec.get("semantic_enabled"),
        parameter_rows=spec.get("parameter_rows"),
        trial_query=trial_query,
        loss_function=loss,
        **({"mse_settings": spec["mse_settings"]} if "mse_settings" in spec else {}),
        fit_algorithm=algorithm,
        pooled=pooled,
        selected_trial_indices=rows,
        cohort_trial_indices=cohort,
        feature_column=spec.get("feature_column", 6),
        concat_features=spec.get("concat_features", False),
        jax_enable_x64=enable_x64,
        simulation_function=spec.get(
            "simulation_function",
            "jaxcmr.simulation.simulate_study_free_recall_and_forced_stop",
        ),
        search_settings=dict(
            search, seed=spec["seed"], bounds=spec["parameters"]["free"]
        ),
        jaxcmr_version=jaxcmr.__version__,
        jax_version=jax.__version__,
    )


def choose_fit_path(directory: Path, stem: str) -> Path:
    """Choose an unused name for the JSON, parameter CSV and README together."""
    if not stem or Path(stem).name != stem or stem == "..":
        raise ValueError("Supply a filename stem without directory components.")
    path = Path(directory) / f"{stem}.json"
    index = 1
    while any(p.exists() or p.is_symlink() for p in result_paths(path)):
        index += 1
        path = Path(directory) / f"{stem}_{index:03d}.json"
    return path


def result_paths(path):
    """Keep the record, parameter table and reading guide together."""
    return (
        path,
        path.with_name(path.stem + "_parameters.csv"),
        path.with_name(path.stem + "_README.txt"),
    )


def load_fit_features(record, root, *, observations=None) -> np.ndarray | None:
    """Restore the recorded cue source. Legacy records retain their original inputs."""
    if record.get("semantic_enabled") is False:
        return None
    source = record.get("semantic_input") or ""
    if not record.get("embedding_path") and source.startswith("/similarity/"):
        path = observations if observations is not None else record["data_path"]
        return load_similarity(
            resolve_project_path(path, root),
            field=source.removeprefix("/similarity/"),
            required=True,
        )
    path = record.get("embedding_path")
    if (
        path == "data/Dupertuys2026_semantic_similarity.npy"
        and not (Path(root) / path).exists()
    ):
        from jaxcmr.examples import copy_example_inputs

        copy_example_inputs([path], base_dir=root)
    semantic = (
        np.load(resolve_project_path(path, root), allow_pickle=False) if path else None
    )
    if record.get("semantic_enabled") and semantic is None:
        raise ValueError("The saved fit requires a similarity matrix.")
    category = None
    if record.get("emotion_feature_path"):
        values = np.load(
            resolve_project_path(record["emotion_feature_path"], root),
            allow_pickle=False,
        )
        column = int(record.get("feature_column", 6))
        category = values[:, column : column + 1]
    if record.get("concat_features"):
        if category is None or semantic is None:
            raise ValueError(
                "Combining features requires both emotion_feature_path and embedding_path."
            )
        return np.concatenate((category, semantic), axis=1)
    return category if category is not None else semantic


def settings_table(record) -> pd.DataFrame:
    """Display stored definitions or reconstruct reported values for a legacy fit."""
    if record.get("parameter_rows"):
        return parameter_table(record)
    params = record.get("fit_configuration", {}).get(
        "parameters", record.get("parameters", record)
    )
    return pd.DataFrame(
        [
            *[
                {"parameter": k, "status": "fixed", "value": v}
                for k, v in params["fixed"].items()
            ],
            *[
                {"parameter": k, "status": "free", "lower": v[0], "upper": v[1]}
                for k, v in params["free"].items()
            ],
        ]
    )


def fit_tables(record, subjects, scores) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach the actual value of each active parameter to each fitted row."""
    definitions = settings_table(record).to_dict("records")
    rows, summaries = [], []
    indices = record.get("selected_trial_indices", list(range(len(subjects))))
    selected = np.asarray(subjects).ravel()[indices]
    for i, participant in enumerate(record["fits"]["subject"]):
        ids = {
            "model": record["model"],
            "subject": participant,
            "pooled": participant == -1,
        }
        ids.update(
            trials=len(selected)
            if participant == -1
            else int((selected == participant).sum()),
            free_parameters=len(record["free"]),
            converged=record.get("converged", [None] * len(scores))[i],
        )
        if record.get("mse_settings") or record.get("loss_function", "").endswith(
            "MseLoss"
        ):
            ids["mse"] = scores[i]
            if record.get("mse_contributions"):
                for name, value in record["mse_contributions"][i].items():
                    ids[f"contribution_{name}"] = value
        elif record.get("loss_function", "").endswith("LikelihoodLoss"):
            ids["log_likelihood"] = -scores[i]
            ids["AIC"] = 2 * (len(record["free"]) + scores[i])
        else:
            ids["loss"] = scores[i]
        for item in definitions:
            key = item.get("tied_to") or item["parameter"]
            value = (
                record["fits"][key][i] if key in record["fits"] else item.get("value")
            )
            rows.append({**ids, **item, "value": value})
        summaries.append(ids)
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def fit_readme(record, path: Path) -> str:
    """Explain the files saved with one run, including its scoring convention."""
    _, table, _ = result_paths(path)
    lines = [
        f"{record['model']} fitted to {record['data_path']}",
        f"List selection = {record.get('trial_query') or 'all lists'} (before participant filters)",
        "",
        f"{path.name} contains the estimates, settings and input references.",
        "Use this JSON file in fit_paths for simulation and parameter shifting.",
        f"{table.name} gives one row per parameter and fitted participant.",
        "Subject -1 means one set of estimates for the pooled sample.",
        "Value is the estimate, fixed value or value shared with the parameter in tied_to.",
        "Lower and upper are estimation bounds. Neutral describes how to remove an effect,",
        "where possible. An inactive parameter does not affect this model.",
        "Fit statistics describe the whole fit and repeat across its parameter rows.",
        "Check convergence before interpreting results.",
    ]
    if settings := record.get("mse_settings"):
        lines.extend(
            [
                "Lower MSE means closer agreement with the selected behavioural measures.",
                "Weighted contributions add to the total. Compare runs with identical targets.",
                json.dumps(settings, indent=2),
            ]
        )
    elif record["loss_function"].endswith("LikelihoodLoss"):
        lines.extend(
            [
                "Higher log likelihood means the model gave the observed responses more probability.",
                "AIC = 2 * free_parameters - 2 * log_likelihood.",
                "Prefer smaller AIC for fits to the same observations under compatible scoring rules.",
            ]
        )
    return "\n".join(lines) + "\n"
