from jaxcmr.dataset import make_dataset
from jaxcmr.fitting import EvosaxDE, ScipyDE
from jaxcmr.helpers import load_data, load_similarity, save_data
from jaxcmr.simulation import simulate_free_recall
from jaxcmr.typing import (
    Array,
    Bool,
    Float,
    Float_,
    Int_,
    Integer,
    MemorySearch,
    MemorySearchModelFactory,
    PRNGKeyArray,
    RecallDataset,
)

__all__ = [
    "Array",
    "Bool",
    "EvosaxDE",
    "Float",
    "Float_",
    "Int_",
    "Integer",
    "MemorySearch",
    "MemorySearchModelFactory",
    "PRNGKeyArray",
    "RecallDataset",
    "ScipyDE",
    "__version__",
    "load_data",
    "load_similarity",
    "make_dataset",
    "save_data",
    "simulate_free_recall",
]

__version__ = "0.2.0rc1"
