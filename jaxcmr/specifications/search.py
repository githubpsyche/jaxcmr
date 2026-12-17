"""Fitting settings for the reusable free-recall procedures."""

from collections.abc import Mapping

TRUST = "jaxcmr.fitting.ScipyTrustConstr"
DE = "jaxcmr.fitting.ScipyDE"


def search_settings(algorithm: str, free: Mapping, overrides: Mapping) -> dict:
    """Prepare one search, applying transforms only to estimated parameters.

    The screened trust-region settings follow the regular CMR investigation.
    Its timing limits were specific to the benchmark. Additional model parameters
    use the optimizer's linear coordinates unless the caller specifies otherwise.
    """
    if algorithm == TRUST:
        decay = {"primacy_decay": "exp_neg"} if "primacy_decay" in free else {}
        sample = {
            key: "log1p"
            for key in (
                "shared_support",
                "item_support",
                "primacy_scale",
                "choice_sensitivity",
            )
            if key in free
        }
        defaults = {
            "screening_size": 64,
            "screening_batch_size": 16,
            "best_of": 4,
            "min_start_distance": 0.1,
            "num_steps": 1000,
            "gradient_tolerance": 1e-7,
            "step_tolerance": 1e-12,
            "barrier_tolerance": 1e-10,
            "transforms": decay,
            "sampling_transforms": decay | sample,
        }
    elif algorithm == DE:
        defaults = {
            "num_steps": 1000,
            "pop_size": 15,
            "best_of": 3,
            "relative_tolerance": 0.0001,
            "absolute_tolerance": 0.0,
            "cross_over_rate": 0.9,
            "diff_w": [0.5, 1.0],
            "init": "latinhypercube",
            "polish": False,
            "display_iterations": False,
            "progress_bar": False,
        }
    else:
        defaults = {}
    return {**defaults, **overrides}
