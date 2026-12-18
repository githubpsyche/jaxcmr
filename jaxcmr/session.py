"""Study several lists in one memory and test immediate or final recall.

Each row in a session belongs to the same participant, in presentation
order. A session uses vocabulary IDs for reports because a response on
one list can name an earlier item. Independent-list fits and simulations
continue to use study positions.
"""

from collections.abc import Mapping
from typing import Literal, cast

import jax.numpy as jnp
import numpy as np
from jax import lax, random

from jaxcmr.components.monitoring import MonitoredSearch
from jaxcmr.models import model_factory_from_paths
from jaxcmr.simulation import simulate_free_recall, simulate_study
from jaxcmr.specifications.inputs import validate_similarity, vocabulary_ids
from jaxcmr.typing import Array, Float, Parameters, PRNGKeyArray, RecallDataset

__all__ = ["RecallSession"]


def _begin_list(model):
    """Reset list-specific recording while retaining context and associations."""
    if isinstance(model, MonitoredSearch):
        return model.replace(
            memory=_begin_list(model.memory),
            suppression=jnp.zeros_like(model.suppression),
            retrieved=jnp.zeros_like(model.retrieved),
            reported=jnp.zeros_like(model.reported),
            retrieval_total=jnp.zeros_like(model.retrieval_total),
            report_total=jnp.zeros_like(model.report_total),
            recall_total=jnp.zeros_like(model.recall_total),
            recalls=jnp.zeros_like(model.recalls),
            last_accepted=False,
            is_active=True,
        )
    return model.replace(
        is_active=True,
        study_index=jnp.zeros_like(model.study_index),
        recall_total=jnp.zeros_like(model.recall_total),
        recalls=jnp.zeros_like(model.recalls),
        recallable=model.studied,
    )


class RecallSession:
    """Prepare a participant's ordered lists for continuous memory search.

    Parameters
    ----------
    config : dict
        Named configuration returned by `configure_model`.
    data : RecallDataset
        A single participant's lists in chronological order. The same
        pres_itemids value denotes the same item across the entire session.
    similarity : array or None
        Vocabulary similarities when enabled in the configuration.
    tests : {"immediate", "final", "both"}
        Test each list, test once after all study lists, or do both. Earlier
        items remain candidates at each test. List onset restarts primacy.
        Search history and suppression reset at each test. There is no
        additional context displacement at a list boundary.
    """

    def __init__(
        self,
        config: dict,
        data: RecallDataset,
        similarity: Array | None = None,
        *,
        tests: Literal["immediate", "final", "both"] = "immediate",
    ) -> None:
        if tests not in {"immediate", "final", "both"}:
            raise ValueError("Select immediate, final or both.")
        ids = vocabulary_ids(data)
        if (
            np.unique(data["subject"]).size != 1
            or np.size(data["subject"]) != len(ids)
            or not np.all(np.any(ids > 0, axis=1))
        ):
            raise ValueError("Supply nonempty lists for exactly one participant.")
        self.vocabulary = np.unique(ids[ids > 0])
        self.width = len(self.vocabulary)
        self.tests = tests
        self.test_count = (len(ids) if tests != "final" else 0) + int(
            tests != "immediate"
        )
        codes = np.where(ids > 0, np.searchsorted(self.vocabulary, ids) + 1, 0)
        self.lists = jnp.asarray(codes)
        # Reserve enough rows for an entire list's primacy schedule even
        # when the same word occurs in several study positions.
        capacity = max(self.width, ids.shape[1])
        session = {
            "pres_itemnos": codes.reshape(1, -1),
            "pres_itemids": ids.reshape(1, -1),
            "listLength": np.array([[capacity]]),
        }
        fields = cast(Mapping[str, Array], data)
        for field in ("valence", "arousal"):
            if field in fields:
                session[field] = np.asarray(fields[field]).reshape(1, -1)
        if config["semantic_enabled"]:
            if similarity is None:
                raise ValueError("Supply the session's similarity matrix.")
            validate_similarity(similarity, session)
        factory = model_factory_from_paths(
            config["model_factory"], config["components"]
        )
        self.factory = factory(
            cast(RecallDataset, session),
            similarity if config["semantic_enabled"] else None,
        )
        self.fixed = config["parameters"]["fixed"]
        self.monitored = config["model_factory"].startswith("jaxcmr.models.monitored_")

    def _run(self, parameters, test):
        model = self.factory.create_trial_model(
            jnp.asarray(0), self.fixed | dict(parameters)
        )
        results = []
        for study_list in self.lists:
            model = simulate_study(_begin_list(model), study_list)
            if self.tests != "final":
                model, result = test(model.start_retrieving(), len(results))
                results.append(result)
        if self.tests != "immediate":
            model, result = test(_begin_list(model).start_retrieving(), len(results))
            results.append(result)
        return jnp.stack(results)

    def simulate(self, parameters: Parameters, rng: PRNGKeyArray) -> Array:
        """Return first reports as vocabulary IDs, padded with zero per test."""
        keys = random.split(rng, self.test_count)

        def test(model, index):
            return simulate_free_recall(model, self.width, keys[index])

        codes = self._run(parameters, test)
        return jnp.asarray(np.r_[0, self.vocabulary])[codes]

    def log_likelihood(
        self, parameters: Parameters, reports: Array
    ) -> Float[Array, ""]:
        """Score complete tests in vocabulary IDs, including termination.

        Supply one row per test with optional trailing zeros. Pass every
        report in order, including prior-list intrusions. Only fully
        observed retrievals support this calculation.
        """
        if self.monitored:
            raise ValueError(
                "Monitored retrievals require simulation-based MSE fitting."
            )
        observed = np.asarray(reports)
        if (
            observed.ndim != 2
            or observed.shape[0] != self.test_count
            or not np.isin(observed, np.r_[0, self.vocabulary]).all()
            or np.any(np.diff((observed > 0).astype(int), axis=1) > 0)
        ):
            raise ValueError(
                "Use one row of vocabulary IDs per test with trailing zero padding."
            )
        codes = np.where(
            observed > 0, np.searchsorted(self.vocabulary, observed) + 1, 0
        )
        events = jnp.pad(jnp.asarray(codes), ((0, 0), (0, 1)))

        def test(model, index):
            def score(state, item):
                return state.retrieve(item), jnp.log(state.outcome_probability(item))

            end, values = lax.scan(score, model, events[index])
            return end, values.sum()

        return self._run(parameters, test).sum()
