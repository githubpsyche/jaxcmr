"""Portable fit inputs, run identity and tabular reports for the notebooks."""

import json
from hashlib import file_digest, sha256
from pathlib import Path

import jax
import numpy as np
import pandas as pd

import jaxcmr
from jaxcmr.helpers import resolve_project_path

from .inputs import load_similarity
from .registry import parameter_table


def _digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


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
    """Freeze inputs and search settings so an earlier run cannot match by name alone."""
    inputs = {"data_path": _portable(data_path, root)}
    for key in ("embedding_path", "emotion_feature_path"):
        inputs[key] = _portable(spec[key], root) if spec.get(key) else ""
    hashes = {
        key: _digest(resolve_project_path(path, root))
        for key, path in inputs.items()
        if path
    }
    return dict(
        **inputs,
        input_hashes=hashes,
        model_factory=spec["model_factory"],
        components=spec["components"],
        parameters=spec["parameters"],
        semantic_input=spec.get("semantic_input"),
        semantic_enabled=spec.get("semantic_enabled"),
        parameter_rows=spec.get("parameter_rows"),
        trial_query=trial_query,
        loss_function=loss,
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


def choose_fit_path(directory, stem, settings, action):
    """Preserve earlier estimates and only reuse an exact request."""
    if not stem or Path(stem).name != stem:
        raise ValueError("Supply a filename stem without directory components.")
    signature = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    index = 1
    match = None
    while True:
        suffix = "" if index == 1 else f"_{index:03d}"
        path = Path(directory) / f"{stem}{suffix}.json"
        if not any(p.exists() for p in result_paths(path)):
            break
        if action == "fit_if_missing" and path.is_file():
            saved = json.loads(path.read_text())
            if saved.get("request_hash") == signature:
                match = (path, saved)
        index += 1
    if match:
        return *match, signature
    return path, None, signature


def result_paths(path):
    """Keep the record and both tables next to each other."""
    return (
        path,
        path.with_name(path.stem + "_parameters.csv"),
        path.with_name(path.stem + "_summary.csv"),
    )


def _verify_inputs(record, root: Path, observations: str | Path | None) -> None:
    """Check the files before using them to reconstruct a saved fit."""
    if record.get("embedding_path") == "data/Dupertuys2026_semantic_similarity.npy":
        from jaxcmr.examples import copy_example_inputs

        copy_example_inputs([record["embedding_path"]], base_dir=root)
    for key, expected in record.get("input_hashes", {}).items():
        path = resolve_project_path(record[key], root)
        if key == "data_path" and observations is not None:
            path = Path(observations)
        if _digest(path) != expected:
            raise ValueError(
                f"Input changed since fitting: {path}. Restore the original file or refit."
            )


def load_fit_features(record, root, *, observations=None) -> np.ndarray | None:
    """Restore the recorded cue source. Legacy records retain their original inputs."""
    _verify_inputs(record, root, observations)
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
    params = record.get("fit_configuration", {}).get("parameters", record)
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
        for item in definitions:
            key = item.get("tied_to") or item["parameter"]
            value = (
                record["fits"][key][i] if key in record["fits"] else item.get("value")
            )
            rows.append({**ids, **item, "value": value})
        summaries.append(
            dict(
                **ids,
                data_path=record.get("data_path"),
                trial_query=record.get("trial_query"),
                trials=len(selected)
                if participant == -1
                else int((selected == participant).sum()),
                semantic_input=record.get("semantic_input"),
                semantic_enabled=record.get("semantic_enabled"),
                free_parameters=len(record["free"]),
                objective=record["fitness"][i],
                rescored=scores[i],
                converged=record.get("converged", [None] * len(scores))[i],
                algorithm=record.get("fit_algorithm"),
                loss=record.get("loss_function"),
                request_hash=record.get("request_hash"),
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(summaries)
