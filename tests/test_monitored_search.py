"""Check retrieval, reporting, fitting and the list boundaries separately."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.io import savemat

from jaxcmr import load_data
from jaxcmr.helpers import save_dict_to_hdf5
from jaxcmr.loss.sequence_likelihood import sequence_probabilities
from jaxcmr.models import model_factory_from_paths
from jaxcmr.session import RecallSession
from jaxcmr.simulation import simulate_free_recall, simulate_study
from jaxcmr.specifications import configure_model, list_models
from jaxcmr.specifications.objectives import loss_factory, mse_settings, valence_recall
from jaxcmr.specifications.records import fit_tables

LISTS = {
    "pres_itemnos": np.array([[2, 1, 3], [3, 2, 1]]),
    "pres_itemids": np.array([[2, 1, 3], [4, 6, 5]]),
    "recalls": np.array([[1, 2, 0], [3, 2, 1]]),
    "subject": np.array([[7], [7]]),
    "listLength": np.array([[3], [3]]),
    "valence": np.array([[-1, 0, 1], [0, 1, -1]]),
}
CUES = np.zeros((6, 6))
CUES[1, 2] = 1


def build(name, data=LISTS, matrix=None, **changes):
    config = configure_model(name, data=data, similarity=matrix, fixed=changes)
    factory = model_factory_from_paths(config["model_factory"], config["components"])
    params = config["parameters"]["fixed"] | dict.fromkeys(
        config["parameters"]["free"], 0.45
    )
    memory = factory(data, matrix).create_trial_model(0, params)
    return simulate_study(
        memory, jnp.asarray(data["pres_itemnos"][0])
    ).start_retrieving()


@pytest.mark.parametrize(
    "name", ["CMR3_simplified", "CMR3_monitored", "CMR2_monitored"]
)
def test_additive_cue_and_trial_item_codes(name):
    plain = build(name)
    off = build(name, matrix=CUES, semantic_scale=0)
    on = build(name, matrix=CUES, semantic_scale=1)
    for model in (plain, off):
        np.testing.assert_allclose(
            model.outcome_probabilities(), on.outcome_probabilities()
        )
    np.testing.assert_allclose(
        plain.retrieve(2).outcome_probabilities(),
        off.retrieve(2).outcome_probabilities(),
    )
    assert (
        on.retrieve(2).outcome_probabilities()[3]
        > off.retrieve(2).outcome_probabilities()[3]
    )


@pytest.mark.parametrize("name,maximum", [("CMR3_monitored", 2), ("CMR2_monitored", 1)])
def test_rejected_retrieval_affects_search_like_an_accepted_retrieval(name, maximum):
    low = build(name, matrix=CUES, monitoring_threshold=0)
    high = build(name, matrix=CUES, monitoring_threshold=maximum)
    assert 0 < high.context_match(2) < maximum
    accepted, rejected = low.retrieve(2), high.retrieve(2)
    assert accepted.last_accepted and not rejected.last_accepted
    assert accepted.recalls[0] == 2 and rejected.recall_total == 0
    assert rejected.retrieved[1] and rejected.retrieval_total == 1
    assert not np.allclose(high.memory.context.state, rejected.memory.context.state)
    assert rejected.memory._semantic_evidence()[2] > 0
    np.testing.assert_allclose(
        accepted.outcome_probabilities(), rejected.outcome_probabilities()
    )
    assert rejected.outcome_probabilities()[0] > high.outcome_probabilities()[0]
    assert rejected.outcome_probabilities()[2] > 0
    assert accepted.retrieve(2).report_total == 2
    assert accepted.retrieve(2).recall_total == 1
    assert accepted.retrieve(1).suppression[1] == pytest.approx(0.45**2)
    with pytest.raises(ValueError, match="MSE"):
        sequence_probabilities(high, jnp.array([2, 0]))
    with pytest.raises(ValueError, match="monitoring_threshold"):
        build(name, monitoring_threshold=maximum + 0.1)


def test_repetition_suppression_leaves_raw_stopping_probability_unchanged():
    a = (
        build("CMR3_monitored", repetition_penalty=0)
        .retrieve(1)
        .outcome_probabilities()
    )
    b = (
        build("CMR3_monitored", repetition_penalty=20)
        .retrieve(1)
        .outcome_probabilities()
    )
    np.testing.assert_allclose(a[0], b[0])
    assert b[1] < a[1]
    model = build("CMR3_monitored", monitoring_threshold=2)
    state, reports = simulate_free_recall(model, 3, jax.random.key(9))
    assert not state.is_active
    assert state.retrieval_total > 0
    assert not reports.any()


def test_arousal_is_independent_of_valence():
    data = LISTS | {"arousal": np.zeros((2, 3))}
    baseline = build("CMR3_simplified", data, arousal_scale=1)
    off = build("CMR3_simplified", arousal_scale=0)
    high = build(
        "CMR3_simplified", data | {"arousal": np.ones((2, 3))}, arousal_scale=1
    )
    for name in ("mcf", "emotion_mcf"):
        np.testing.assert_allclose(
            getattr(baseline, name).state, getattr(off, name).state
        )
        assert not np.allclose(getattr(baseline, name).state, getattr(high, name).state)
    np.testing.assert_allclose(
        high.emotion_context.state, baseline.emotion_context.state
    )
    assert baseline.is_negative[1] and baseline.is_positive[2]
    binary = build("CMR3_simplified", LISTS | {"valence": np.abs(LISTS["valence"])})
    assert not binary.is_negative.any() and binary.is_positive.sum() == 2
    with pytest.raises(ValueError, match="Arousal"):
        build("CMR3_simplified", data | {"arousal": -np.ones((2, 3))})


@pytest.mark.parametrize("name", list_models().model)
def test_session_preserves_item_identity(name):
    config = configure_model(name, data=LISTS, similarity=CUES)
    experiment = RecallSession(config, LISTS, CUES, tests="both")
    params = dict.fromkeys(config["parameters"]["free"], 0.4)
    y = experiment.simulate(params, jax.random.key(7))
    assert y.shape == (3, 6)
    assert np.isin(y[0], [0, 1, 2, 3]).all()
    if experiment.monitored:
        with pytest.raises(ValueError, match="MSE"):
            experiment.log_likelihood(params, y)
    else:
        # Item 2 can be reported again and can intrude on list two.
        assert np.isfinite(experiment.log_likelihood(params, [[2], [2], [2]]))
        assert not np.isfinite(experiment.log_likelihood(params, [[4], [2], [2]]))
        assert np.isfinite(experiment.log_likelihood(params, y))


def test_session_cumulative_recall_and_participant_boundaries():
    cfg = configure_model("CMR")
    final = RecallSession(cfg, LISTS, tests="final")
    params = dict.fromkeys(cfg["parameters"]["free"], 0.4)
    assert np.isfinite(final.log_likelihood(params, [[6, 1, 4]]))
    with pytest.raises(ValueError, match="one participant"):
        RecallSession(cfg, LISTS | {"subject": np.array([[1], [2]])})


def test_mse_scores_untruncated_simulations_and_saves_contributions():
    data = LISTS | {"recalls": np.zeros((2, 3), dtype=int)}
    config = configure_model(
        "CMR3_simplified", data=data, fixed={"stop_probability_scale": 0}
    )
    factory = model_factory_from_paths(config["model_factory"], config["components"])
    settings = mse_settings({"spc": 1, "recall_count": 2}, 2, 3)
    record = json.loads(json.dumps(dict(config, mse_settings=settings)))
    loss = loss_factory(record)(factory, data, None)
    params = config["parameters"]["fixed"] | dict.fromkeys(
        config["parameters"]["free"], 0.45
    )
    scores = loss.component_scores(jnp.arange(2), params, (), jnp.empty((0, 1)))
    assert scores["spc"][0] > 0 and scores["recall_count"][0] > 0
    record.update(
        model="CMR3_simplified",
        free={"learning_rate": [0, 1]},
        fits={"subject": [-1]},
        mse_contributions=[{"spc": 0.3}],
    )
    rows, _ = fit_tables(record, data["subject"], [0.3])
    assert rows["mse"].eq(0.3).all() and "AIC" not in rows
    del record["mse_settings"]
    rows, _ = fit_tables(record, data["subject"], [4.6])
    assert rows["log_likelihood"].eq(-4.6).all()
    np.testing.assert_allclose(rows["AIC"], 11.2)


@pytest.mark.parametrize("extension", [".mat", ".h5"])
def test_scalar_list_length_for_multiple_lists(tmp_path, extension):
    path = tmp_path / ("lists" + extension)
    data = LISTS | {"listLength": np.array([[3]])}
    if extension == ".mat":
        savemat(path, {"data": data})
    else:
        save_dict_to_hdf5(data, path)
    np.testing.assert_array_equal(load_data(path)["listLength"], LISTS["listLength"])


def test_default_monitored_targets_and_repeated_study_positions():
    settings = configure_model("CMR2_monitored", data=LISTS)
    factory = model_factory_from_paths(
        settings["model_factory"], settings["components"]
    )
    criterion = loss_factory(settings)(factory, LISTS, None)
    assert set(criterion.analysis_fns) == {"spc", "first_recall", "recall_count"}
    data = {
        "pres_itemnos": jnp.array([[1, 2, 1, 3]]),
        "recalls": jnp.array([[1, 0, 0, 0]]),
        "listLength": jnp.array([[4]]),
        "valence": jnp.array([[-1, 0, -1, 1]]),
    }
    np.testing.assert_array_equal(valence_recall(data), [1, 0, 0])
