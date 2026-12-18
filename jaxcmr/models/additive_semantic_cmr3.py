"""Valence and arousal in probabilistic CMR3.

A signed score supplies the valence channel. An optional study-aligned
arousal field replaces its absolute magnitude for enhancement of learning.
Both named CMR3 procedures use the same encoding and retrieval equations.
"""

from collections.abc import Mapping
from typing import cast

import numpy as np
from jax import lax
from jax import numpy as jnp

import jaxcmr.components.context as TemporalContext
import jaxcmr.components.linear_memory as LinearMemory
from jaxcmr.components.factory import (
    build_trial_connections_from_similarity,
    global_item_ids_by_code,
    source_categories_by_item,
)
from jaxcmr.components.support_ratio import RawSupportRatioRelativeChoice
from jaxcmr.dataset import _require_pres_itemids
from jaxcmr.math import FLOAT32_EPS, relative_power_scale
from jaxcmr.models.cmr3 import CMR3
from jaxcmr.typing import (
    Array,
    Bool,
    ContextCreateFn,
    Float,
    Float_,
    Integer,
    MemoryCreateFn,
    MemorySearch,
    MemorySearchModelFactory,
    Parameters,
    RecallDataset,
    ResponsePolicyCreateFn,
)

__all__ = [
    "AdditiveSemanticCMR3",
    "make_factory",
]


class AdditiveSemanticCMR3(CMR3):
    """Add a cue from the last retrieved item and scale learning by arousal."""

    def __init__(
        self,
        list_length: int,
        parameters: Parameters,
        valence: Integer[Array, " item_count"],
        arousal: Float[Array, " item_count"],
        connections: Float[Array, " item_count item_count"],
        mfc_create_fn: MemoryCreateFn = LinearMemory.init_mfc,
        mcf_create_fn: MemoryCreateFn = LinearMemory.init_mcf,
        context_create_fn: ContextCreateFn = TemporalContext.init,
        response_policy_create_fn: ResponsePolicyCreateFn[
            CMR3
        ] = RawSupportRatioRelativeChoice,
    ) -> None:
        """Initialize additive semantic CMR3."""
        super().__init__(
            list_length,
            dict(parameters)
            | {
                "emotion_recall_drift_rate": parameters.get(
                    "emotion_recall_drift_rate",
                    parameters["emotion_encoding_drift_rate"],
                ),
                "modulate_emotion_by_primacy": True,
                "modulate_temporal_emotion_by_primacy": True,
                "phi_emot_modulates_temporal": True,
            },
            valence < 0,
            valence > 0,
            mfc_create_fn,
            mcf_create_fn,
            context_create_fn,
            response_policy_create_fn,
        )
        # Neutral items can learn associations to the prevailing source context.
        gain = parameters["arousal_scale"] * arousal
        self.phi_emot = parameters["emotion_scale"] * (1 + gain)
        self.temporal_phi_emot = gain
        self.semantic_scale = parameters.get("semantic_scale", 0.0)
        self.msem = connections * self.semantic_scale

    def _semantic_evidence(self) -> Float[Array, " items"]:
        return lax.cond(
            self.recall_total == 0,
            lambda: jnp.zeros_like(self.msem[0]),
            lambda: self.msem[self.recalls[self.recall_total - 1] - 1],
        )

    def item_evidence(self) -> Float[Array, " items"]:
        """Add the last recall's semantic cue to absolute memory evidence."""
        return super().item_evidence() + self._semantic_evidence()

    def candidate_weights(
        self, candidates: Bool[Array, " candidates"], sensitivity: Float_
    ) -> Float[Array, " items"]:
        """Compute item weights for the selected studied candidates."""
        candidates = candidates & self.studied
        # Historical relative-power choice masks memory before adding semantics.
        combined = super().item_evidence() * candidates + self._semantic_evidence()
        return (relative_power_scale(combined, sensitivity) + FLOAT32_EPS) * candidates


def _arousal_by_item(dataset: RecallDataset, item_count: int) -> Array:
    """Place nonnegative arousal scores in local item order."""
    codes = np.asarray(dataset["pres_itemnos"])
    fields = cast(Mapping[str, Array], dataset)
    values = np.asarray(fields.get("arousal", np.abs(fields["valence"])), dtype=float)
    if values.shape != codes.shape:
        raise ValueError("Arousal must supply one score per study position.")
    rows, positions = np.nonzero(codes > 0)
    items = codes[rows, positions] - 1
    scores = values[rows, positions]
    if not np.all(np.isfinite(scores) & (scores >= 0)):
        raise ValueError("Arousal must be finite and nonnegative.")
    result = np.zeros((len(codes), item_count))
    result[rows, items] = scores
    if np.any(result[rows, items] != scores):
        raise ValueError("Repeated presentations have conflicting arousal values.")
    return jnp.asarray(result)


def make_factory(
    mfc_create_fn: MemoryCreateFn = LinearMemory.init_mfc,
    mcf_create_fn: MemoryCreateFn = LinearMemory.init_mcf,
    context_create_fn: ContextCreateFn = TemporalContext.init,
    response_policy_create_fn: ResponsePolicyCreateFn[
        CMR3
    ] = RawSupportRatioRelativeChoice,
) -> type[MemorySearchModelFactory]:
    """Add semantic support to emotional and temporal support before weighting candidates.

    Parameters
    ----------
    mfc_create_fn : MemoryCreateFn
        Construct the memory probed to reinstate context.
    mcf_create_fn : MemoryCreateFn
        Construct the memory probed for candidate support.
    context_create_fn : ContextCreateFn
        Construct the temporal context for a trial.
    response_policy_create_fn : ResponsePolicyCreateFn[CMR3]
        The policy assigns probability to STOP and each recorded item.

    Returns
    -------
    type[MemorySearchModelFactory]
        A factory class initialized with the dataset and any semantic inputs.
    """

    class AdditiveSemanticCMR3ModelFactory:
        """Factory creating trial-specific additive semantic CMR3 instances."""

        def __init__(
            self,
            dataset: RecallDataset,
            features: Float[Array, " word_pool_items features_count"] | None,
        ) -> None:
            self.present_lists = jnp.array(_require_pres_itemids(dataset))
            self.trial_valence = source_categories_by_item(dataset, signed=True)
            self.max_list_length = self.trial_valence.shape[1]
            self.trial_arousal = _arousal_by_item(dataset, self.max_list_length)
            vocabulary_ids = global_item_ids_by_code(
                dataset["pres_itemnos"], self.present_lists, self.max_list_length
            )
            self.trial_connections = build_trial_connections_from_similarity(
                vocabulary_ids, features
            )

            def model_create_fn(
                list_length: int,
                parameters: Parameters,
                valence: Integer[Array, " item_count"],
                arousal: Float[Array, " item_count"],
                connections: Float[Array, " item_count item_count"],
            ) -> MemorySearch:
                return AdditiveSemanticCMR3(
                    list_length,
                    parameters,
                    valence,
                    arousal,
                    connections,
                    mfc_create_fn,
                    mcf_create_fn,
                    context_create_fn,
                    response_policy_create_fn,
                )

            self.model_create_fn = model_create_fn

        def create_model(self, parameters: Parameters) -> MemorySearch:
            """Create model from first trial for shape inference."""
            return self.model_create_fn(
                self.max_list_length,
                parameters,
                self.trial_valence[0],
                self.trial_arousal[0],
                self.trial_connections[0],
            )

        def create_trial_model(
            self,
            trial_index: Integer[Array, ""],
            parameters: Parameters,
        ) -> MemorySearch:
            """Create model for a specific trial."""
            return self.model_create_fn(
                self.max_list_length,
                parameters,
                self.trial_valence[trial_index],
                self.trial_arousal[trial_index],
                self.trial_connections[trial_index],
            )

    return AdditiveSemanticCMR3ModelFactory
