"""Postretrieval editing for temporal and valence context models.

One competition selects a retrieval, including possible repeats. A separate
comparison determines whether it is reported. The standard study-position
dataset retains the first accepted report of each item.
"""

from typing import Self

import jax.numpy as jnp
from jax import lax

from jaxcmr._vendor.simple_pytree import Pytree
from jaxcmr.math import normalize_magnitude
from jaxcmr.typing import Array, Float, Int_, Parameters


class MonitoredSearch(Pytree):
    """Wrap an item-based model with a record of retrievals and reports.

    Parameters
    ----------
    memory : model
        Trial model with temporal context and optionally valence context.
    parameters : Parameters
        Context-match criterion, repetition penalty and its retention factor.
    """

    def __init__(self, memory, parameters: Parameters) -> None:
        self.memory = memory
        self.threshold = parameters["monitoring_threshold"]
        self.penalty = parameters["repetition_penalty"]
        self.retention = parameters["suppression_retention"]
        self.suppression = jnp.zeros(memory.item_count)
        self.retrieved = jnp.zeros(memory.item_count, dtype=bool)
        self.reported = jnp.zeros(memory.item_count, dtype=bool)
        self.retrieval_total = jnp.array(0, dtype=int)
        self.report_total = jnp.array(0, dtype=int)
        self.recall_total = jnp.array(0, dtype=int)
        self.recalls = jnp.zeros(memory.item_count, dtype=int)
        self.is_active = jnp.array(True)
        self.last_accepted = jnp.array(False)

    def experience(self, choice: Int_) -> Self:
        """Present one study item to the underlying memory."""
        return self.replace(memory=self.memory.experience(choice))

    def start_retrieving(self) -> Self:
        """Reinstate the start context before the first retrieval."""
        return self.replace(memory=self.memory.start_retrieving())

    def context_match(self, choice: Int_) -> Float[Array, ""]:
        """Compare evoked context with the state before this retrieval."""
        item = self.memory.items[choice - 1]
        temporal = normalize_magnitude(self.memory.mfc.probe(item))
        match = jnp.dot(temporal, self.memory.context.state)
        if hasattr(self.memory, "emotion_mfc"):
            emotional = normalize_magnitude(self.memory.emotion_mfc.probe(item))
            match += jnp.dot(emotional, self.memory.emotion_context.state)
        return match

    def _retrieve_item(self, choice: Int_) -> Self:
        index = choice - 1
        accepted = self.context_match(choice) >= self.threshold
        first_report = accepted & ~self.reported[index]
        # The inner semantic cue needs only the latest retrieval. The outer
        # record stores first reports separately, even after many repetitions.
        memory = self.memory.replace(recall_total=jnp.zeros_like(self.recall_total))
        memory = memory.retrieve(choice)
        suppression = (self.suppression * self.retention).at[index].set(self.penalty)
        return self.replace(
            memory=memory,
            suppression=suppression,
            retrieved=self.retrieved.at[index].set(True),
            reported=self.reported.at[index].set(self.reported[index] | accepted),
            retrieval_total=self.retrieval_total + 1,
            report_total=self.report_total + accepted,
            recall_total=self.recall_total + first_report,
            last_accepted=accepted,
            recalls=lax.cond(
                first_report,
                lambda: self.recalls.at[self.recall_total].set(choice),
                lambda: self.recalls,
            ),
        )

    def retrieve(self, choice: Int_) -> Self:
        """Update context and suppression for every winner. Zero ends search."""
        return lax.cond(
            choice == 0,
            lambda: self.replace(is_active=False, last_accepted=False),
            lambda: self._retrieve_item(choice),
        )

    def outcome_probabilities(self) -> Float[Array, " outcomes"]:
        """Return probabilities of STOP and internal retrievals."""
        return self.memory.response_policy.outcome_probabilities(self)

    def outcome_probability(self, choice: Int_) -> Float[Array, ""]:
        """Prevent internal probabilities from being used to score reports."""
        raise ValueError("Monitored retrievals require simulation-based MSE fitting.")
