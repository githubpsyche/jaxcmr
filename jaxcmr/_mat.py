"""MATLAB storage for JAXCMR trial arrays and optional vocabulary similarities."""

import re
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat, savemat

_INTEGER_FIELDS = frozenset({
    "subject", "listLength", "pres_itemnos", "recalls", "pres_itemids", "rec_itemids",
})
_SIMILARITY_KEYS = ("similarity", "semantic_similarity")


def _fields(value: np.ndarray, name: str) -> dict[str, np.ndarray]:
    """Unpack a scalar MATLAB struct without squeezing single lists or columns."""
    if value.size != 1 or not value.dtype.names:
        raise ValueError(f"Expected '{name}' to be a scalar MATLAB struct.")
    record = value.reshape(-1)[0]
    return {field: record[field] for field in value.dtype.names}


def _numeric(value, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise TypeError(f"MAT field '{name}' must be a real numeric or logical array.")
    return array


def _v73_array(dataset, name: str) -> np.ndarray:
    """MATLAB stores the dimensions of v7.3 numeric arrays in reverse order."""
    if not isinstance(dataset, h5py.Dataset) or dataset.attrs.get("MATLAB_empty", False):
        raise TypeError(f"Expected a numeric MATLAB dataset for '{name}'.")
    values = _numeric(dataset[()], name).T
    if dataset.attrs.get("MATLAB_class") in (b"logical", "logical"):
        return values.astype(bool)
    return values


def _read_fields(path: Path) -> dict[str, np.ndarray]:
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as file:
            group = file.get("data", file)
            if not isinstance(group, h5py.Group):
                raise TypeError("Expected a scalar MATLAB struct named 'data'.")
            return {
                name: _v73_array(value, name)
                for name, value in group.items()
                if not name.startswith("#") and name not in _SIMILARITY_KEYS
            }

    variables = loadmat(path, appendmat=False, mat_dtype=True)
    if "data" in variables:
        return _fields(variables["data"], "data")
    return {
        name: value for name, value in variables.items()
        if not name.startswith("__") and name not in _SIMILARITY_KEYS
    }


def read_mat_trials(path: Path) -> dict[str, np.ndarray]:
    """Keep trial rows intact and accept MATLAB doubles for integer-valued IDs."""
    fields = _read_fields(path)
    for required in ("subject", "listLength", "pres_itemnos", "recalls"):
        if required not in fields:
            raise KeyError(f"Missing '{required}' in {path.name}. Supply a data struct or named arrays.")
    n_trials = np.size(fields["subject"])
    for name, value in fields.items():
        array = _numeric(value, name)
        if name == "listLength" and array.size == 1:
            array = np.full((n_trials, 1), array.item(), dtype=array.dtype)
        if name in {"subject", "listLength"}:
            if array.ndim != 2 or 1 not in array.shape or array.size != n_trials:
                raise ValueError(f"Expected one '{name}' value per trial in {path.name}.")
            array = array.reshape(-1, 1)
        elif array.shape == (1, n_trials) and name not in _INTEGER_FIELDS:
            array = array.T
        if array.ndim < 1 or array.shape[0] != n_trials:
            raise ValueError(f"MAT field '{name}' needs one row per trial ({n_trials}).")
        if name in _INTEGER_FIELDS and array.dtype.kind == "f":
            if not np.all(np.isfinite(array) & (array == np.trunc(array))):
                raise ValueError(f"MAT field '{name}' must contain finite integers.")
            array = array.astype(np.int64)
        fields[name] = array
    return fields


def mat_similarities(path: Path) -> dict[str, np.ndarray]:
    """Read named matrices without treating their vocabulary rows as trials."""
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as file:
            if "similarity" in file:
                group = file["similarity"]
                if not isinstance(group, h5py.Group):
                    raise TypeError("Expected a MATLAB struct named 'similarity'.")
                return {key: _v73_array(value, key) for key, value in group.items()}
            if "semantic_similarity" in file:
                return {"semantic": _v73_array(file["semantic_similarity"], "semantic_similarity")}
            return {}

    variables = loadmat(path, appendmat=False, variable_names=_SIMILARITY_KEYS)
    if "similarity" in variables:
        return _fields(variables["similarity"], "similarity")
    if "semantic_similarity" in variables:
        return {"semantic": variables["semantic_similarity"]}
    return {}


def check_field_name(name: str) -> None:
    """Keep matrix names portable between MATLAB structs and HDF5 groups."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,62}", name):
        raise ValueError(f"Use a valid MATLAB field name of at most 63 characters: {name!r}.")


def write_mat(data, path: Path, similarities: dict[str, np.ndarray]) -> None:
    """Write a Level 5 MAT file with the same trial rows seen in Python."""
    for key in data:
        check_field_name(key)
    variables = {"data": {key: np.asarray(value) for key, value in data.items()}}
    if similarities:
        variables["similarity"] = similarities
    savemat(
        path, variables, appendmat=False, oned_as="column",
        do_compression=True, long_field_names=True,
    )
