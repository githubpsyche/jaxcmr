"""Reconstruct a fitting objective from the settings in a saved fit."""

from collections.abc import Mapping
from math import isfinite
from typing import cast

import jax.numpy as jnp

from jaxcmr.analyses._study_positions import recall_status, study_position_mask
from jaxcmr.analyses.crp import crp
from jaxcmr.analyses.lagrank import lagrank
from jaxcmr.analyses.pnr import pnr
from jaxcmr.analyses.spc import spc
from jaxcmr.helpers import import_from_string
from jaxcmr.loss import mse
from jaxcmr.typing import Array, RecallDataset


def recall_count(data: RecallDataset) -> Array:
    """Return the proportion of lists at each recall count, including zero."""
    width = data["pres_itemnos"].shape[1]
    counts = jnp.count_nonzero(data["recalls"], axis=1)
    return jnp.bincount(counts, length=width + 1) / counts.size


def temporal_clustering(data: RecallDataset) -> Array:
    """Average defined temporal ranks over lists."""
    return jnp.nanmean(lagrank(data))


def valence_recall(data: RecallDataset) -> Array:
    """Return study-item recall probabilities for negative, neutral and positive items."""
    recalled = recall_status(data)
    valence = cast(Mapping[str, Array], data)["valence"]
    groups = jnp.sign(valence)[..., None] == jnp.array([-1, 0, 1])
    groups &= study_position_mask(data)[..., None]
    return (groups & recalled[..., None]).sum((0, 1)) / groups.sum((0, 1))


MEASURES = {
    "spc": spc,
    "first_recall": pnr,
    "recall_count": recall_count,
    "lag_crp": crp,
    "temporal_clustering": temporal_clustering,
    "valence_recall": valence_recall,
}


def mse_settings(
    weights: Mapping[str, float], simulation_count: int, seed: int
) -> dict:
    """Check the measures and freeze the settings used for every candidate."""
    if unknown := weights.keys() - MEASURES.keys():
        raise ValueError(
            f"Unknown MSE measures {sorted(unknown)}. Choose from {list(MEASURES)}."
        )
    if not weights or not all(isfinite(w) and w > 0 for w in weights.values()):
        raise ValueError("Specify a positive weight for each selected MSE measure.")
    if not isinstance(simulation_count, int) or simulation_count < 1:
        raise ValueError(
            "Use a positive integer for the number of simulations per list."
        )
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("Use a nonnegative integer for the simulation seed.")
    return {
        "weights": dict(weights),
        "simulation_count": simulation_count,
        "seed": seed,
        "reduction": "per_analysis",
    }


# The low-level factory uses the same measures as the fitting notebook.
DEFAULT_WEIGHTS = {"spc": 1.0, "first_recall": 1.0, "recall_count": 1.0}
DefaultBehaviouralMseLoss = mse.make_factory(
    {name: MEASURES[name] for name in DEFAULT_WEIGHTS},
    **mse_settings(DEFAULT_WEIGHTS, 20, 1),
)


def loss_factory(record: Mapping):
    """Use identical simulations and scoring rules for fitting and re-evaluation."""
    if settings := record.get("mse_settings"):
        analyses = {name: MEASURES[name] for name in settings["weights"]}
        return mse.make_factory(analyses, **settings)
    path = record["loss_function"].replace(
        "jaxcmr.loss.transform_sequence_likelihood.", "jaxcmr.loss.sequence_likelihood."
    )
    return import_from_string(path)
