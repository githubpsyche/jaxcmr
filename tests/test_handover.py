"""Reproduce the numbers linked in the guide and protect fit identities."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jaxcmr.helpers import save_dict_to_hdf5
from jaxcmr.specifications import configure_model
from jaxcmr.specifications.records import choose_fit_path, load_fit_features, run_settings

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


def test_resume_requires_matching_inputs_and_settings(tmp_path):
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

    def path_for(settings, action="fit_if_missing"):
        return choose_fit_path(tmp_path, "CMR", settings, action)

    first = request()
    path, saved, signature = path_for(first)
    assert saved is None
    path.write_text(json.dumps(dict(first, request_hash=signature)))
    assert path_for(first)[1]["request_hash"] == signature
    assert path_for(first, "estimate")[0] != path
    for changed in (
        request(fixed={"semantic_scale": 0}),
        first | {"pooled": False},
        first | {"selected_trial_indices": [1]},
        request(free={"semantic_scale": [0, 1]}),
    ):
        assert path_for(changed)[0] != path
        assert path_for(changed)[1] is None
    np.testing.assert_array_equal(load_fit_features(first, tmp_path), matrix)
    np.save(tmp_path / "ratings.npy", matrix.T)
    assert path_for(request())[1] is None
    with pytest.raises(ValueError, match="Input changed"):
        load_fit_features(first, tmp_path)


def test_saved_practice_run_has_matching_outputs():
    directory = RESULTS / "fits"
    fit = json.loads(next(directory.glob("*.json")).read_text())
    table = pd.read_csv(next(directory.glob("*_parameters.csv"))).set_index("parameter")
    summary = pd.read_csv(next(directory.glob("*_summary.csv"))).iloc[0]
    assert summary.trials == len(fit["selected_trial_indices"]) == 492
    assert summary.free_parameters == len(fit["free"]) == 11
    assert summary.objective == pytest.approx(summary.rescored)
    assert table.loc["emotion_recall_drift_rate", "status"] == "tied"
    assert (
        table.loc["emotion_recall_drift_rate", "value"] == table.loc["recall_drift_rate", "value"]
    )
    assert table.loc["semantic_scale", "status"] == "free"
    assert table.loc["temporal_emotion_scale", "status"] == "inactive"
