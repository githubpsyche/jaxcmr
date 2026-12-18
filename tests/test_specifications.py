"""Scientific defaults, nested semantic comparisons and vocabulary inputs."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxcmr.helpers import load_data, save_dict_to_hdf5
from jaxcmr.loss.sequence_likelihood import MemorySearchLikelihoodLoss
from jaxcmr.models import model_factory_from_paths
from jaxcmr.simulation import simulate_study
from jaxcmr.specifications import (
    configure_model,
    get_model_spec,
    list_models,
    parameter_table,
)
from jaxcmr.specifications.inputs import load_similarity

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("CMR", "eCMR_source_only", "eCMR_broad")
DATA = {
    "subject": np.array([[1]]),
    "listLength": np.array([[3]]),
    "pres_itemnos": np.array([[3, 1, 2]]),
    "pres_itemids": np.array([[1, 3, 2]]),
    "recalls": np.array([[1, 2, 0]]),
    "valence": np.array([[1, 0, -1]]),
}
# The strong cue at row 1 points to ID 3, local code 1.
S = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])


def probabilities(config, matrix, scale=0.0):
    factory = model_factory_from_paths(config["model_factory"], config["components"])
    params = {key: 0.5 for key in config["parameters"]["free"]}
    params.update(config["parameters"]["fixed"])
    if "semantic_scale" in params:
        params["semantic_scale"] = scale
    trial = factory(DATA, matrix).create_trial_model(0, params)
    start = simulate_study(
        trial, jnp.asarray(DATA["pres_itemnos"][0])
    ).start_retrieving()
    return np.array(
        [start.outcome_probabilities(), start.retrieve(3).outcome_probabilities()]
    )


@pytest.mark.parametrize("name", NAMES)
def test_semantics(name, tmp_path):
    assert tuple(list_models().model) == NAMES + (
        "CMR3_simplified", "CMR3_monitored", "CMR2_monitored",
    )
    plain = configure_model(name, data=DATA)
    external = tmp_path / "ratings.npy"
    embedded = tmp_path / "lists.h5"
    np.save(external, S)
    save_dict_to_hdf5(DATA, embedded, semantic_similarity=S)
    assert "semantic" not in load_data(embedded)
    m = load_similarity(embedded)
    assert np.array_equal(m, S)
    enabled = configure_model(name, data=DATA, similarity=m)
    zero = configure_model(name, similarity=m, fixed={"semantic_scale": 0})
    assert len(enabled["parameters"]["free"]) == len(plain["parameters"]["free"]) + 1
    assert plain["parameters"]["free"] == zero["parameters"]["free"]
    assert plain["model_factory"] == get_model_spec(name).factory
    assert "semantic_scale" not in plain["parameters"]["fixed"]
    assert zero["parameters"]["fixed"]["semantic_scale"] == 0
    legacy = json.loads(
        next((ROOT / "data/fits").glob(f"Dupertuys2026_{name}*.json")).read_text()
    )
    assert plain["model_factory"] == legacy["model_factory"]
    assert plain["parameters"]["free"] == legacy["free"] | {
        "stop_probability_growth": [0.002, 150.0]
    }
    assert plain["parameters"]["fixed"]["stop_probability_scale"] == 0.001
    old = probabilities(dict(plain, components=legacy["components"]), None)
    reference = probabilities(plain, None)
    np.testing.assert_allclose(
        reference[:, 1:] / (1 - reference[:, :1]), old[:, 1:], atol=1e-6
    )
    for config, matrix in [(plain, None), (zero, m), (enabled, m)]:
        np.testing.assert_allclose(probabilities(config, matrix), reference, atol=1e-6)
    changed = probabilities(enabled, m, 1.0)
    np.testing.assert_allclose(changed[0], reference[0])
    assert changed[1, 1] > reference[1, 1]
    np.testing.assert_allclose(
        changed, probabilities(enabled, load_similarity(embedded, external), 1.0)
    )
    np.save(external, S.T)
    np.testing.assert_array_equal(load_similarity(embedded, external), S.T)
    with pytest.raises(FileNotFoundError):
        load_similarity(embedded, tmp_path / "missing.npy")


def test_overrides_and_dependencies():
    cfg = configure_model(
        "eCMR_broad",
        fixed={"recall_drift_rate": 0.4},
        free={"temporal_emotion_scale": [0, 4], "emotion_encoding_drift_rate": [0, 1]},
    )
    rows = parameter_table(cfg).set_index("parameter")
    assert rows.loc["emotion_recall_drift_rate", "tied_to"] == "recall_drift_rate"
    assert rows.loc["semantic_scale", "status"] == "inactive"
    assert "recall_drift_rate" not in cfg["parameters"]["free"]
    assert "emotion_encoding_drift_rate" not in cfg["parameters"]["fixed"]
    assert "emotion_recall_drift_rate" not in cfg["parameters"]["free"]
    assert rows.loc["temporal_emotion_scale", "upper"] == 4
    assert "recall_drift_rate" in configure_model("eCMR_broad")["parameters"]["free"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fixed": {"stop_probability_scale": 1.2}},
        {"free": {"stop_probability_growth": [0, 1]}},
        {"data": DATA | {"recalls": np.array([[1, 0, 2]])}},
        {"data": DATA | {"recalls": np.array([[1, 2]])}},
        {"fixed": {"semantic_scale": 1}},
        {"free": {"semantic_scale": [0, 1]}},
        {"fixed": {"temporal_emotion_scale": 1}},
        {"fixed": {"source_learning_rate": 1}},
        {"fixed": {"emotion_scale": 1}, "free": {"emotion_scale": [0, 1]}},
        {"free": {"learning_rate": [1, 0]}},
        {"fixed": {"recall_drift_rate": 1.1}},
        {"free": {"learning_rate": [0, np.inf]}},
        {"similarity": S[:2]},
        {"data": DATA, "similarity": S[:2, :2]},
        {"data": DATA, "similarity": S * np.nan},
        {"data": DATA | {"pres_itemids": np.array([[1, 0, 2]])}},
        {"data": {k: v for k, v in DATA.items() if k != "valence"}},
    ],
)
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        configure_model("eCMR_source_only", **kwargs)


def test_dupertuys_ratings():
    data = load_data(ROOT / "data/Dupertuys2026.h5")
    distances = np.load(ROOT / "data/Dupertuys2026_semantic_distances.npy")
    ratings = np.load(ROOT / "data/Dupertuys2026_semantic_similarity.npy")
    np.testing.assert_allclose(ratings, 1 - distances, atol=5e-8)
    configure_model("eCMR_broad", data=data, similarity=ratings)


def test_fixed_scales_and_free_drift_x64():
    with jax.enable_x64(True):
        cfg = configure_model("eCMR_source_only")
        params = dict.fromkeys(cfg["parameters"]["free"], 0.5)
        params["recall_drift_rate"] = jnp.array(0.6, dtype=jnp.float64)
        params.update(cfg["parameters"]["fixed"])
        factory = model_factory_from_paths(cfg["model_factory"], cfg["components"])
        model = factory(DATA, None).create_trial_model(0, params)
        assert np.isfinite(model.experience(1).context.state).all()


def test_padding_after_enabling_fit_precision():
    from jaxcmr.repetition import equivalent_study_positions

    with jax.enable_x64(True):
        items = jnp.asarray([3, 1, 3], dtype=jnp.int32)
        np.testing.assert_array_equal(equivalent_study_positions(0, items, 2), [0, 0])
        np.testing.assert_array_equal(equivalent_study_positions(3, items, 2), [1, 3])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("matrix", [None, S])
def test_raw_support_and_sequence_likelihood(name, matrix):
    with jax.enable_x64(True):
        cfg = configure_model(name, data=DATA, similarity=matrix)
        assert cfg["components"]["response_policy_create_fn"].endswith(
            ".RawSupportRatioRelativeChoice"
        )
        assert cfg["loss_function"].endswith(".MemorySearchLikelihoodLoss")
        assert cfg["simulation_function"].endswith(".simulate_study_and_free_recall")
        factory = model_factory_from_paths(cfg["model_factory"], cfg["components"])
        free = {key: 0.5 for key in cfg["parameters"]["free"]}
        fixed = cfg["parameters"]["fixed"]
        model = factory(DATA, matrix).create_trial_model(0, fixed | free)
        start = simulate_study(model, jnp.array([3, 1, 2])).start_retrieving()
        first = start.outcome_probabilities()
        assert first[0] == pytest.approx(0.001)
        state = start.retrieve(3)
        second = state.outcome_probabilities()
        support = np.maximum(state.item_evidence(), 1e-6)
        ratio = support[:2].sum() / support[2]
        assert second[0] == pytest.approx(0.001 + np.exp(-0.5 * ratio))
        assert second[3] == 0
        stop = state.retrieve(1).outcome_probabilities()[0]
        loss = MemorySearchLikelihoodLoss(factory, DATA, matrix)

        def objective(values):
            return loss.present_and_predict_trials_loss(jnp.array([0]), fixed | values)

        value, gradient = jax.value_and_grad(objective)(free)
        assert value == pytest.approx(-np.log(first[3] * second[1] * stop))
        assert all(np.isfinite(v) for v in gradient.values()), gradient
        # Source drift is fixed at 1 for eCMR. Check the derivative through learning
        # independently where source context switches between orthogonal cues.
        delta = 1e-5
        for key in ("learning_rate", "stop_probability_growth"):
            numerical = (
                objective(free | {key: free[key] + delta})
                - objective(free | {key: free[key] - delta})
            ) / (2 * delta)
            assert gradient[key] == pytest.approx(float(numerical), rel=1e-5, abs=1e-7)
        empty = DATA | {"recalls": np.array([[0, 0, 0]])}
        values = MemorySearchLikelihoodLoss(factory, empty, matrix).predict_trial(
            0, fixed | free
        )
        np.testing.assert_allclose(values, [0.001, 1.0, 1.0])
