"""Run memory-search models through study and recall.

A model defines how experiences change memory and how memory determines the
probabilities of subsequent responses. This module uses those operations to
present study lists and generate recall sequences. A dataset supplies the study
lists, participant identities and trial metadata; observed recalls can also
supply a first response or determine which generated response slots are retained.

Use ``simulate_dataset`` to generate responses for selected trials, optionally
repeating each trial. Use ``simulate_parameter_sweep`` to run those trials at
several values of one parameter. Both use ``MemorySearchSimulator``, which can
also be prepared once and called directly with different parameter sets and
random keys.

These dataset operations build on smaller operations that can be used directly:

1. Study and retrieval. ``simulate_study`` presents items to an existing model.
   ``simulate_free_recall`` generates responses with model-controlled stopping;
   ``simulate_free_recall_count`` requests a specified number of responses.
   Keeping study separate allows callers to inspect the resulting memory state
   before retrieval.

2. Trial procedures. The ``simulate_study_*`` functions combine study and recall
   for one list. They differ in whether the first recall is supplied, generated
   responses are masked to observed response slots, or the recall count is
   specified. Masking generated responses does not force the model to produce
   the observed number of recalls. A custom trial procedure can replace these
   procedures without replacing the dataset simulation machinery.

3. Dataset simulation. ``MemorySearchSimulator`` prepares trial models, matches
   participants to parameter rows, and runs the chosen procedure.
   ``replicate_trials`` selects and repeats trials before preparation.
   ``simulate_dataset`` performs one dataset run; ``simulate_parameter_sweep``
   reuses the prepared simulator across parameter values.

During retrieval, response codes identify items within a list. Returned datasets
express recalls as study positions. When an item appears more than once, its
recall is recorded at the first matching study position. Study metadata is
retained; fields describing the original responses are removed.

``load_matching_simulation`` supports reuse of saved responses by checking their
recorded settings against the requested settings. The caller decides when to
reuse responses and handles saving, parameter fitting and behavioral analysis.
"""

import json
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import lax, random, vmap

from jaxcmr.components.monitoring import MonitoredSearch
from jaxcmr.dataset import (
    recall_items_to_positions,
    recall_positions_to_items,
    replace_recalls,
    select_trials,
)
from jaxcmr.helpers import load_data
from jaxcmr.repetition import item_to_study_positions
from jaxcmr.typing import (
    Array,
    Bool,
    Float,
    Int_,
    Integer,
    MemorySearch,
    MemorySearchModelFactory,
    PRNGKeyArray,
    Real,
    RecallDataset,
    TrialSimulator,
)

__all__ = [
    "MemorySearchSimulator",
    "item_to_study_positions",
    "load_matching_simulation",
    "replicate_trials",
    "simulate_dataset",
    "simulate_free_recall",
    "simulate_free_recall_count",
    "simulate_parameter_sweep",
    "simulate_study",
    "simulate_study_and_free_recall",
    "simulate_study_first_recall_and_forced_stop",
    "simulate_study_first_recall_and_free_recall",
    "simulate_study_free_recall_and_forced_stop",
]


def _single_free_recall(
    model: MemorySearch, rng: PRNGKeyArray
) -> tuple[MemorySearch, Integer[Array, ""]]:
    """Execute one free-recall event.

    Parameters
    ----------
    model : MemorySearch
        Retrieval-ready memory search model.
    rng : PRNGKeyArray
        Random key.

    Returns
    -------
    tuple[MemorySearch, Integer[Array, ""]]
        Updated model and chosen item index.

    """
    p_all = model.outcome_probabilities()
    choice = random.choice(rng, p_all.shape[0], p=p_all)
    return model.retrieve(choice), choice


def _maybe_free_recall(
    model: MemorySearch, rng: PRNGKeyArray
) -> tuple[MemorySearch, Integer[Array, ""]]:
    """Perform one recall step if active; no-op otherwise."""
    return lax.cond(
        model.is_active,
        _single_free_recall,
        lambda m, _: (m, 0),
        model,
        rng,
    )


def _maybe_free_recall_count(
    model: MemorySearch, rng: PRNGKeyArray, recall_count: Int_
) -> tuple[MemorySearch, Integer[Array, ""]]:
    """Perform one recall step if under count limit; no-op otherwise."""
    return lax.cond(
        model.recall_total < recall_count,
        _single_free_recall,
        lambda m, _: (m, 0),
        model,
        rng,
    )


def simulate_free_recall(
    model: MemorySearch, list_length: int, rng: PRNGKeyArray
) -> tuple[MemorySearch, Integer[Array, " recall_events"]]:
    """Simulate repeated free-recall steps from a model.

    Parameters
    ----------
    model : MemorySearch
        Retrieval-ready memory search model.
    list_length : int
        Upper bound on recall steps to simulate.
    rng : PRNGKeyArray
        Random key.

    Returns
    -------
    tuple[MemorySearch, Integer[Array, " recall_events"]]
        Updated model and recalled item indices.

    """
    if isinstance(model, MonitoredSearch):
        return _simulate_monitored_recall(model, list_length, rng)
    return lax.scan(_maybe_free_recall, model, random.split(rng, list_length))


def _simulate_monitored_recall(
    model: MonitoredSearch, list_length: int, rng: PRNGKeyArray
) -> tuple[MonitoredSearch, Integer[Array, " recall_events"]]:
    """Run internal competitions until STOP, retaining first accepted reports."""
    def retrieve(state):
        search, key = state
        key, draw = random.split(key)
        probabilities = search.outcome_probabilities()
        item = random.choice(draw, probabilities.shape[0], p=probabilities)
        return search.retrieve(item), key

    result, _ = lax.while_loop(lambda state: state[0].is_active, retrieve, (model, rng))
    return result, jnp.zeros(list_length, dtype=int).at[:result.recalls.size].set(
        result.recalls[:list_length]
    )


def simulate_free_recall_count(
    model: MemorySearch,
    recall_count: Int_,
    list_length: int,
    rng: PRNGKeyArray,
) -> tuple[MemorySearch, Integer[Array, " recall_events"]]:
    """Simulate free recall truncated to a fixed event count.

    Parameters
    ----------
    model : MemorySearch
        Retrieval-ready memory search model.
    recall_count : Int_
        Maximum retrieval events to simulate.
    list_length : int
        Total recall slots in the output.
    rng : PRNGKeyArray
        Random key.

    Returns
    -------
    tuple[MemorySearch, Integer[Array, " recall_events"]]
        Updated model and recalled item indices.

    """

    return lax.scan(
        lambda m, rng: _maybe_free_recall_count(m, rng, recall_count),
        model,
        random.split(rng, list_length),
    )


def simulate_study(
    model: MemorySearch, present: Integer[Array, " study_events"]
) -> MemorySearch:
    """Return the model after experiencing each study item in order.

    Parameters
    ----------
    model : MemorySearch
        Memory search model in its study phase.
    present : Integer[Array, " study_events"]
        One-indexed item codes, in the order passed to ``model.experience``.

    Returns
    -------
    MemorySearch
        Model state after experiencing all supplied study items.

    Notes
    -----
    Retrieval has not started. Callers can inspect the resulting state or call
    ``start_retrieving`` to begin recall.
    """
    return lax.fori_loop(
        0,
        present.size,
        lambda position, state: state.experience(present[position]),
        model,
    )


def simulate_study_and_free_recall(
    model: MemorySearch,
    present: Integer[Array, " study_events"],
    trial: Integer[Array, " recalls"],
    rng: PRNGKeyArray,
) -> tuple[MemorySearch, Integer[Array, " recall_events"]]:
    """Simulate study then free recall for a single trial.

    Parameters
    ----------
    model : MemorySearch
        Memory search model in study mode.
    present : Integer[Array, " study_events"]
        One-indexed study sequence for the trial.
    trial : Integer[Array, " recalls"]
        Observed recall sequence for the trial.
    rng : PRNGKeyArray
        Random key.

    Returns
    -------
    tuple[MemorySearch, Integer[Array, " recall_events"]]
        Updated model and recalled item indices.

    """
    model = simulate_study(model, present)
    model = model.start_retrieving()
    return simulate_free_recall(model, present.size, rng)


def simulate_study_first_recall_and_free_recall(
    model: MemorySearch,
    present: Integer[Array, " study_events"],
    trial: Integer[Array, " recalls"],
    rng: PRNGKeyArray,
) -> tuple[MemorySearch, Integer[Array, " recall_events"]]:
    """Simulate study, forced first recall, then free recall.

    Parameters
    ----------
    model : MemorySearch
        Memory search model in study mode.
    present : Integer[Array, " study_events"]
        One-indexed study sequence for the trial.
    trial : Integer[Array, " recalls"]
        Observed recall sequence; first element is forced.
    rng : PRNGKeyArray
        Random key.

    Returns
    -------
    tuple[MemorySearch, Integer[Array, " recall_events"]]
        Updated model and recalled item indices.

    """
    model = simulate_study(model, present)
    model = model.start_retrieving()
    model = model.retrieve(trial[0])
    model, recalls = simulate_free_recall(model, present.size - 1, rng)
    return model, jnp.concatenate((trial[:1], recalls))


def simulate_study_free_recall_and_forced_stop(
    model: MemorySearch,
    present: Integer[Array, " study_events"],
    trial: Integer[Array, " recalls"],
    rng: PRNGKeyArray,
) -> tuple[MemorySearch, Integer[Array, " recall_events"]]:
    """Simulate study and free recall with stop timing from data.

    Parameters
    ----------
    model : MemorySearch
        Memory search model in study mode.
    present : Integer[Array, " study_events"]
        One-indexed study sequence for the trial.
    trial : Integer[Array, " recalls"]
        Observed recall sequence; first zero marks stop.
    rng : PRNGKeyArray
        Random key.

    Returns
    -------
    tuple[MemorySearch, Integer[Array, " recall_events"]]
        Updated model and masked recall indices.

    """
    model = simulate_study(model, present)
    model = model.start_retrieving()
    model, recalls = simulate_free_recall(model, trial.size, rng)
    return model, recalls * (trial != 0)


def simulate_study_first_recall_and_forced_stop(
    model: MemorySearch,
    present: Integer[Array, " study_events"],
    trial: Integer[Array, " recalls"],
    rng: PRNGKeyArray,
) -> tuple[MemorySearch, Integer[Array, " recall_events"]]:
    """Simulate study and recall conditional on the first item and total count.

    Parameters
    ----------
    model : MemorySearch
        Memory search model in study mode. Use a response rule that continues until exhaustion to prevent
        early stopping, and disable repeated recalls for first-mention data.
    present : Integer[Array, " study_events"]
        One-indexed study sequence for the trial.
    trial : Integer[Array, " recalls"]
        Compact observed sequence with trailing zeros. Its first item is
        forced and its nonzero count sets the total number of recalls.
    rng : PRNGKeyArray
        Random key for the generated recalls after the first item.

    Returns
    -------
    tuple[MemorySearch, Integer[Array, " recall_events"]]
        Updated model and recalls with the same width as trial. The forced
        first recall updates retrieval state exactly once. Zero- and
        one-recall trials generate no additional choices.

    """
    model = simulate_study(model, present)
    model = model.start_retrieving()
    if trial.size == 0:
        return model, trial
    recall_count = jnp.count_nonzero(trial)
    model = lax.cond(
        recall_count > 0, lambda m: m.retrieve(trial[0]), lambda m: m, model
    )
    # The count primitive compares model.recall_total with an absolute target.
    # The forced first recall is already included in that total.
    model, recalls = simulate_free_recall_count(
        model, recall_count, trial.size - 1, rng
    )
    return model, jnp.concatenate((trial[:1], recalls))


def _parameter_indices_for_subjects(
    subject_ids: Integer[Array, " trial_count"],
    parameters: Mapping[
        str, Real[Array, " subject_count"] | Bool[Array, " subject_count"]
    ],
) -> Integer[Array, " trial_count"]:
    """Map integer participant IDs to parameter rows under the simulation contract.

    With a subject column, IDs are unique and cover the selected participants.
    Without it, dataset IDs already are valid zero-based parameter-row indices.
    Participant identities are concrete host inputs; numerical parameter columns
    remain available for JAX transformations.
    """
    if "subject" not in parameters:
        return subject_ids
    parameter_subject_ids = np.asarray(parameters["subject"])
    row_by_subject = {
        subject: index for index, subject in enumerate(parameter_subject_ids)
    }
    return jnp.asarray(
        [row_by_subject[subject] for subject in np.asarray(subject_ids)],
        dtype=jnp.int32,
    )


class MemorySearchSimulator:
    """Prepare a dataset once, then simulate its trials under different parameters.

    ``simulate_trial`` returns within-list item codes for one model instance.
    ``simulate`` returns a new dataset with recalls recorded as study positions.
    Preparation is reused; each call supplies its own parameters and random key.
    """

    def __init__(
        self,
        model_factory_cls: type[MemorySearchModelFactory],
        dataset: RecallDataset,
        features: Float[Array, " word_pool_items features_count"] | None,
        simulate_trial_fn: TrialSimulator = simulate_study_and_free_recall,
    ) -> None:
        """Initialize simulator from a dataset and model factory.

        Parameters
        ----------
        model_factory_cls : type[MemorySearchModelFactory]
            Factory class for memory search models.
        dataset : RecallDataset
            Dataset with presentation and recall sequences.
        features : Optional[Float[Array, " ..."]]
            Feature matrix for the word pool, or None.
        simulate_trial_fn : TrialSimulator
            Trial simulation function.

        """
        self._dataset = dataset
        factory = model_factory_cls(dataset, features)
        self.create_model = factory.create_trial_model
        self.present_lists = jnp.array(dataset["pres_itemnos"])
        self._simulate_trial_fn = simulate_trial_fn

        self.trials = recall_positions_to_items(dataset["recalls"], self.present_lists)

    def simulate_trial(
        self,
        trial_index: Integer[Array, ""],
        subject_index: Integer[Array, ""],
        parameters: Mapping[
            str, Real[Array, " participants"] | Bool[Array, " participants"]
        ],
        rng: PRNGKeyArray,
    ) -> Integer[Array, " recall_events"]:
        """Simulate a single trial using per-subject parameters.

        Parameters
        ----------
        trial_index : Integer[Array, ""]
            Index of the trial to simulate.
        subject_index : Integer[Array, ""]
            Index into per-subject parameter arrays.
        parameters : Mapping[str, Array]
            Numeric or Boolean columns with one value per participant.
            An optional ``subject`` identity
            column is not passed to the model constructor.
        rng : PRNGKeyArray
            Random key.

        Returns
        -------
        Integer[Array, " recall_events"]
            Recalled item indices for the trial.

        """
        # Participant identity selects the row; it is not a model parameter.
        model_parameters = {
            name: values[subject_index]
            for name, values in parameters.items()
            if name != "subject"
        }
        model = self.create_model(trial_index, model_parameters)
        return self._simulate_trial_fn(
            model, self.present_lists[trial_index], self.trials[trial_index], rng
        )[1]

    def simulate(
        self,
        parameters: Mapping[
            str, Real[Array, " participants"] | Bool[Array, " participants"]
        ],
        rng: PRNGKeyArray,
        size: int = 3,
        recall_dependent_fields: Collection[str] = (),
    ) -> RecallDataset:
        """Simulate every prepared trial and return a dataset with new recalls.

        Args:
            parameters: Aligned numeric or Boolean parameter columns. The optional
                integer ``subject`` column maps participants to rows; without it,
                dataset IDs are valid zero-based parameter-row indices. Assign
                pooled fits to participants before calling this method.
            rng: Random key split once across the prepared trials.
            size: Maximum matching study positions gathered per recalled item;
                the first position supplies the output recall code.
            recall_dependent_fields: Additional response fields to omit from the
                output, alongside the library's known response-dependent fields.

        Selection and trial repetition happen before construction. Calls reuse
        the factory and prepared observations without modifying them or the
        parameter mapping. Participant IDs are concrete host inputs; numerical
        parameter columns may be mapped with JAX, as in ``simulate_dataset``.
        """
        total_trials = self._dataset["subject"].size
        trial_indices = jnp.arange(total_trials, dtype=jnp.int32)
        subject_ids = self._dataset["subject"].flatten()
        parameter_row_indices = _parameter_indices_for_subjects(subject_ids, parameters)
        trial_keys = random.split(rng, total_trials)
        recalls = vmap(self.simulate_trial, in_axes=(0, 0, None, 0))(
            trial_indices, parameter_row_indices, parameters, trial_keys
        )
        simulated_recalls = recall_items_to_positions(
            recalls, self._dataset["pres_itemnos"]
        )
        return replace_recalls(
            self._dataset, simulated_recalls, recall_dependent_fields
        )


def replicate_trials(
    data: RecallDataset, trial_mask: Bool[Array, " trial_count"], experiment_count: int
) -> RecallDataset:
    """Replicate selected trials for batch simulation.

    Parameters
    ----------
    data : RecallDataset
        Input dataset.
    trial_mask : Bool[Array, " trial_count"]
        Mask selecting trials to include.
    experiment_count : int
        Replication count per trial; copies of each selected trial are adjacent.

    Returns
    -------
    RecallDataset
        Dataset with selected trials replicated.

    """
    trial_indices = jnp.repeat(jnp.flatnonzero(trial_mask), experiment_count)
    return select_trials(data, trial_indices)


def simulate_dataset(
    model_factory_cls: type[MemorySearchModelFactory],
    dataset: RecallDataset,
    features: Float[Array, " word_pool_items features_count"] | None,
    parameters: dict[
        str, Real[Array, " subject_count"] | Bool[Array, " subject_count"]
    ],
    trial_mask: Bool[Array, " trial_count"],
    experiment_count: int,
    rng: PRNGKeyArray,
    size: int = 3,
    simulate_trial_fn: TrialSimulator = simulate_study_and_free_recall,
    recall_dependent_fields: Collection[str] = (),
) -> RecallDataset:
    """Simulate a dataset using per-subject parameters.

    Dataset selection and participant identities are prepared on the host.
    Numerical parameter columns can be mapped with JAX while those inputs
    remain fixed; they are not converted to NumPy.

    Parameters
    ----------
    model_factory_cls : type[MemorySearchModelFactory]
        Factory class for memory search models.
    dataset : RecallDataset
        Original dataset containing trial data.
    features : Optional[Float[Array, " ..."]]
        Feature matrix for the word pool, or None.
    parameters : dict[str, Array]
        Nonempty, aligned one-dimensional numeric or Boolean parameter columns.
        An optional ``subject`` column contains unique integer IDs covering all
        selected dataset participants. Floating-point IDs, Boolean IDs and pooled
        rows are excluded; assign pooled fits with ``parameters_for_subjects``.
        Without ``subject``, dataset IDs must be valid zero-based indices into
        every parameter column. These are caller preconditions, not runtime checks.
    trial_mask : Bool[Array, " trial_count"]
        Mask selecting trials to simulate.
    experiment_count : int
        Replications per selected trial.
    rng : PRNGKeyArray
        Random key.
    size : int
        Max study positions per item when reindexing.
    simulate_trial_fn : TrialSimulator
        Trial-level simulation function.
    recall_dependent_fields : Collection[str]
        Additional fields tied to the original recall events, omitted from output.
        The known fields ``rec_itemids``, ``irt``, ``cue_clips``, and
        ``_should_tabulate`` are always omitted when recalls are regenerated.

    Returns
    -------
    RecallDataset
        Simulated dataset with recall sequences.

    """

    simulation_data = replicate_trials(dataset, trial_mask, experiment_count)
    simulator = MemorySearchSimulator(
        model_factory_cls, simulation_data, features, simulate_trial_fn
    )
    return simulator.simulate(parameters, rng, size, recall_dependent_fields)


def simulate_parameter_sweep(
    model_factory_cls: type[MemorySearchModelFactory],
    dataset: RecallDataset,
    features: Float[Array, " word_pool_items features_count"] | None,
    parameters: dict[
        str, Real[Array, " subject_count"] | Bool[Array, " subject_count"]
    ],
    trial_mask: Bool[Array, " trial_count"],
    experiment_count: int,
    varied_parameter: str,
    parameter_values: Sequence[float],
    rng: PRNGKeyArray,
    size: int = 3,
    simulate_trial_fn: TrialSimulator = simulate_study_and_free_recall,
    recall_dependent_fields: Collection[str] = (),
) -> Sequence[RecallDataset]:
    """Simulate multiple datasets by sweeping a single parameter.

    Parameters
    ----------
    model_factory_cls : type[MemorySearchModelFactory]
        Factory class for memory search models.
    dataset : RecallDataset
        Original dataset containing trial data.
    features : Optional[Float[Array, " ..."]]
        Feature matrix for the word pool, or None.
    parameters : dict[str, Array]
        Nonempty, aligned one-dimensional numeric or Boolean parameter columns.
        An optional ``subject`` column contains unique integer IDs covering all
        selected dataset participants. Floating-point IDs, Boolean IDs and pooled
        rows are excluded; assign pooled fits with ``parameters_for_subjects``.
        Without ``subject``, dataset IDs must be valid zero-based indices into
        every parameter column. These are caller preconditions, not runtime checks.
    trial_mask : Bool[Array, " trial_count"]
        Mask selecting trials to simulate.
    experiment_count : int
        Replications per selected trial.
    varied_parameter : str
        Name of the parameter to sweep.
    parameter_values : Sequence[float]
        Values to assign to the swept parameter.
    rng : PRNGKeyArray
        Random key.
    size : int
        Max study positions per item when reindexing.
    simulate_trial_fn : TrialSimulator
        Trial-level simulation function.
    recall_dependent_fields : Collection[str]
        Additional fields tied to the original recall events, omitted from output.
        The known fields ``rec_itemids``, ``irt``, ``cue_clips``, and
        ``_should_tabulate`` are always omitted when recalls are regenerated.

    Returns
    -------
    Sequence[RecallDataset]
        One simulated dataset per parameter value.

    """

    simulation_data = replicate_trials(dataset, trial_mask, experiment_count)
    simulator = MemorySearchSimulator(
        model_factory_cls, simulation_data, features, simulate_trial_fn
    )
    results: list[RecallDataset] = []
    for value in parameter_values:
        rng, sweep_key = random.split(rng)
        swept_parameters = {
            **parameters,
            varied_parameter: jnp.full_like(parameters[varied_parameter], value),
        }
        results.append(
            simulator.simulate(
                swept_parameters, sweep_key, size, recall_dependent_fields
            )
        )
    return results


def load_matching_simulation(
    response_path: str | Path, expected_settings: Mapping[str, Any]
) -> RecallDataset | None:
    """Load saved responses when their recorded settings match the request.

    Args:
        response_path: HDF5 response file. Its settings are stored alongside it
            with the same basename and a ``.json`` suffix.
        expected_settings: Requested JSON-compatible settings. Every supplied
            field must be present and equal; extra saved fields are allowed.
            Older records can supply ``jaxcmr_version`` and ``jax_enable_x64``
            inside ``implementation`` when absent at the top level.

    Returns:
        The dataset loaded by ``load_data``, or ``None`` if either file is absent
        or the requested settings differ. Missing fields differ from explicit
        ``None`` values. Neither file nor the requested settings are modified.

    JSON parsing and dataset-reading errors propagate when loading is attempted.
    The caller decides whether reuse is allowed after a refit or an explicit
    regeneration request. Matching settings do not detect edits to input files
    or model code at the same location.
    """
    response_path = Path(response_path)
    metadata_path = response_path.with_suffix(".json")
    if not response_path.exists() or not metadata_path.exists():
        return None
    saved_settings = dict(json.loads(metadata_path.read_text()))
    # Older files kept these settings inside "implementation".
    implementation = saved_settings.get("implementation", {})
    for key in ("jaxcmr_version", "jax_enable_x64"):
        if key not in saved_settings and key in implementation:
            saved_settings[key] = implementation[key]
    if any(
        key not in saved_settings or saved_settings[key] != value
        for key, value in expected_settings.items()
    ):
        return None
    return load_data(response_path)
