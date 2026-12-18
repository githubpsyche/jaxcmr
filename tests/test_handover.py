"""Reproduce the numbers linked in the guide and protect fit identities."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jaxcmr.helpers import save_dict_to_hdf5
from jaxcmr.specifications import configure_model
from jaxcmr.specifications.records import choose_fit_path, load_fit_features, run_settings, settings_table

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "guide/examples/results"


@pytest.mark.parametrize(
    "name",
    [
        "spc",
        "pnr",
        "termination_probability",
        "crp",
        "lagrank",
        "distcrp",
        "distrank",
        "cat_recall_rate",
        "cat_spc",
        "catcrp",
    ],
)
def test_participant_exports_reproduce_summary(name):
    directory = RESULTS / name
    participants = pd.read_csv(next(directory.glob("participant_*.csv")))
    summary = pd.read_csv(directory / "summary_intervals.csv")
    if name == "cat_recall_rate":
        participants = participants.melt(
            id_vars=["Dataset", "Condition", "Subject"], var_name="category"
        )
    participants = participants.rename(columns={"Rank": "value"})
    keys = [k for k in participants if k not in ("value", "Subject")]
    assert not participants.duplicated(keys + ["Subject"]).any()
    calculated = (
        participants.groupby(keys, dropna=False)["value"].agg(["mean", "count"]).reset_index()
    )
    merged = summary.merge(calculated, how="outer", on=keys, validate="1:1")
    assert len(summary) == len(merged)
    np.testing.assert_array_equal(merged["n"], merged["count"])
    np.testing.assert_allclose(merged["mean_x"], merged["mean_y"], atol=1e-7, equal_nan=True)
    assert merged.loc[merged.n < 2, ["low", "high"]].isna().all().all()
    intervals = merged.dropna(subset=["low", "high"])
    assert len(intervals) and (intervals.low <= intervals.high).all()


def test_input_versions_are_managed_by_the_caller(tmp_path):
    data = dict(
        subject=np.array([[1]]),
        listLength=np.array([[2]]),
        pres_itemnos=np.array([[1, 2]]),
        pres_itemids=np.array([[2, 1]]),
        recalls=np.array([[2, 1]]),
    )
    matrix = np.array([[0.0, 1.0], [0.1, 0.0]])
    save_dict_to_hdf5(data, tmp_path / "observations.h5")
    np.save(tmp_path / "ratings.npy", matrix)

    def request(**overrides):
        config = configure_model("CMR", data=data, similarity=matrix, **overrides)
        config.update(embedding_path="ratings.npy", semantic_input="ratings.npy")
        return run_settings(
            config,
            root=tmp_path,
            data_path="observations.h5",
            loss=config["loss_function"],
            algorithm="jaxcmr.fitting.ScipyDE",
            search={"best_of": 1},
            pooled=True,
            trial_query=None,
            rows=[0],
            cohort=[0],
            enable_x64=True,
        )

    first = request()
    assert "input_hashes" not in first
    np.testing.assert_array_equal(load_fit_features(first, tmp_path), matrix)
    np.save(tmp_path / "ratings.npy", matrix.T)
    np.testing.assert_array_equal(load_fit_features(first, tmp_path), matrix.T)
    legacy = first | {"input_hashes": {"embedding_path": "old"}}
    np.testing.assert_array_equal(load_fit_features(legacy, tmp_path), matrix.T)


def test_choose_fit_path_protects_every_file_without_reading_it(tmp_path):
    assert choose_fit_path(tmp_path, "run").name == "run.json"
    for filename in ("run.json", "run_002_parameters.csv", "run_003_README.txt"):
        (tmp_path / filename).write_text("earlier output")
    assert choose_fit_path(tmp_path, "run").name == "run_004.json"
    with pytest.raises(ValueError, match="filename"):
        choose_fit_path(tmp_path, "../escape")


def test_neutral_settings_for_earlier_named_fits():
    for path in (ROOT / "data/examples").glob("*.json"):
        record = json.loads(path.read_text())
        table = settings_table(record).set_index("parameter")
        assert table.neutral.fillna("").str.len().min() > 0
        assert table.loc["semantic_scale", "neutral"].startswith("0 ")
        assert record == json.loads(path.read_text())


def test_example_outputs_use_one_table_for_parameters_and_fit_statistics():
    directory = RESULTS / "fits"
    assert not list(directory.glob("*_summary.csv"))
    fits = list(directory.glob("*.json"))
    assert fits
    for path in fits:
        fit = json.loads(path.read_text())
        table = pd.read_csv(path.with_name(path.stem + "_parameters.csv")).set_index("parameter")
        assert path.with_name(path.stem + "_README.txt").is_file()
        assert (table.trials == len(fit["selected_trial_indices"])).all()
        assert (table.free_parameters == len(fit["free"])).all()
        assert (table.subject == -1).all()
        assert not {"objective", "rescored"} & set(table)
        np.testing.assert_allclose(table.log_likelihood, -fit["fitness"][0])
        np.testing.assert_allclose(table.AIC, 2 * (len(fit["free"]) + fit["fitness"][0]))
        assert table.neutral.notna().all()
        assert table.loc["semantic_scale", "status"] == "free"
        if fit["model"] == "eCMR_source_only":
            assert table.loc["emotion_recall_drift_rate", "status"] == "tied"
            assert table.loc["emotion_recall_drift_rate", "value"] == table.loc["recall_drift_rate", "value"]
            assert table.loc["temporal_emotion_scale", "status"] == "inactive"
