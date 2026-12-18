"""CMR2 with postretrieval monitoring and temporary repetition suppression."""

from jaxcmr.components.monitoring import MonitoredSearch
from jaxcmr.components.support_ratio import RetrievedSupportRatioRelativeChoice
from jaxcmr.models import additive_semantic_matrix_cmr, cmr
from jaxcmr.typing import (
    Array,
    ContextCreateFn,
    Float,
    Integer,
    MemoryCreateFn,
    MemorySearchModelFactory,
    Parameters,
    RecallDataset,
    ResponsePolicyCreateFn,
)

__all__ = ["make_factory"]


def make_factory(
    mfc_create_fn: MemoryCreateFn,
    mcf_create_fn: MemoryCreateFn,
    context_create_fn: ContextCreateFn,
    response_policy_create_fn: ResponsePolicyCreateFn = RetrievedSupportRatioRelativeChoice,
) -> type[MemorySearchModelFactory]:
    """Prepare one monitored search per study list.

    The factory accepts a vocabulary similarity matrix or None. The
    simulation returns first reports in recall order. Use an MSE objective.
    """

    class MonitoredCMR2ModelFactory:
        def __init__(
            self,
            dataset: RecallDataset,
            features: Float[Array, " vocabulary vocabulary"] | None,
        ) -> None:
            module = cmr if features is None else additive_semantic_matrix_cmr
            factory = module.make_factory(
                mfc_create_fn,
                mcf_create_fn,
                context_create_fn,
                response_policy_create_fn=response_policy_create_fn,
            )
            self.factory = factory(dataset, features)

        def create_trial_model(
            self, trial_index: Integer[Array, ""], parameters: Parameters
        ) -> MonitoredSearch:
            """Use the selected list's item and cue representations."""
            memory = self.factory.create_trial_model(trial_index, parameters)
            return MonitoredSearch(memory, parameters)

    return MonitoredCMR2ModelFactory
