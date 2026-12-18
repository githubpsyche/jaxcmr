"""Read and save array files, resolve project paths, and support configured calls.

``load_data`` reads recall datasets from MATLAB or HDF5 files and can limit
the number of participants. ``save_data`` writes either format. For arbitrary
arrays in the JAXCMR HDF5 layout use ``load_hdf5_arrays`` and ``save_dict_to_hdf5``.

``find_project_root`` searches for an enclosing project and fails when none is
found. ``resolve_project_root`` instead chooses a working directory, using an
explicit path, Colab's current directory, or Git discovery with a
current-directory fallback. ``resolve_project_path`` resolves filenames against
an explicit directory. All three return ``pathlib.Path`` objects.

``import_from_string`` resolves dotted Python names for configured calls, and
``format_floats`` formats numeric labels. Figure saving lives in
``jaxcmr.plotting``; dataset operations live in ``jaxcmr.dataset``.
"""

import importlib
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import h5py
import jax.numpy as jnp
import numpy as np

from jaxcmr._mat import check_field_name, mat_similarities, read_mat_trials, write_mat
from jaxcmr.dataset import limit_to_first_subjects
from jaxcmr.typing import Array, RecallDataset, Shaped

__all__ = [
    "find_project_root",
    "format_floats",
    "import_from_string",
    "load_data",
    "load_hdf5_arrays",
    "load_similarity",
    "resolve_project_path",
    "resolve_project_root",
    "save_data",
    "save_dict_to_hdf5",
]


def find_project_root(marker: str = ".git") -> Path:
    """Find the nearest enclosing directory containing a marker.

    Parameters
    ----------
    marker : str, optional
        File or directory name to seek, starting in the current directory.
        Defaults to .git; a Git worktree's marker file also qualifies.

    Returns
    -------
    pathlib.Path
        Absolute path to the first matching directory.

    Raises
    ------
    FileNotFoundError
        No matching directory exists between the current directory and its root.
    """
    working_directory = Path.cwd()
    for directory in [working_directory, *working_directory.parents]:
        if (directory / marker).exists():
            return directory
    raise FileNotFoundError(f"Could not find project root containing {marker}.")


def resolve_project_path(path: str | Path, base_dir: str | Path) -> Path:
    """Resolve a filename against an explicit base directory.

    Parameters
    ----------
    path : str or pathlib.Path
        Native filesystem path. Relative paths are joined to base_dir;
        absolute paths retain their own root. A leading tilde is expanded.
    base_dir : str or pathlib.Path
        Base for relative paths. A relative base is itself interpreted against
        the current directory.

    Returns
    -------
    pathlib.Path
        Absolute resolved path, with parent references and symlinks resolved.
        The destination need not exist; no file or directory is created.
    """
    path = Path(path).expanduser()
    return (path if path.is_absolute() else Path(base_dir).expanduser() / path).resolve()


def resolve_project_root(project_root: str | Path | None = None) -> Path:
    """Choose the working project directory, with a current-directory fallback.

    Parameters
    ----------
    project_root : str, pathlib.Path or None, optional
        Explicit directory, resolved against the current directory. When omitted,
        Colab uses the current directory; elsewhere the nearest enclosing Git
        project is used, falling back to the current directory if none is found.

    Returns
    -------
    pathlib.Path
        Absolute project directory. The function does not print, change the
        working directory, create directories, or fetch inputs.
    """
    if project_root is not None:
        return resolve_project_path(project_root, Path.cwd())
    if "google.colab" in sys.modules:
        return Path.cwd()
    try:
        return find_project_root()
    except FileNotFoundError:
        return Path.cwd()


def load_hdf5_arrays(path: str | Path) -> dict[str, Array]:
    """Read named arrays from the transposed /data HDF5 layout.

    Parameters
    ----------
    path : str or pathlib.Path
        HDF5 file whose /data group contains array datasets.

    Returns
    -------
    dict[str, Array]
        Each stored array is transposed with .T and converted to a JAX array.
        For matrices, this restores trial rows. No recall fields are required,
        and no participant selection is performed. JAX's configured precision
        determines whether 64-bit values retain their storage dtype.

    Raises
    ------
    KeyError
        The /data group is absent.
    TypeError
        The /data object is not an HDF5 group.
    """
    with h5py.File(path, "r") as data_file:
        data_group = data_file["/data"]
        if not isinstance(data_group, h5py.Group):
            raise TypeError("Expected /data to be an HDF5 group.")
        return {
            name: jnp.array(values[()].T)
            for name, values in data_group.items()
        }


def load_data(data_path: str | Path, max_subjects: int = 0) -> RecallDataset:
    """Read study lists and recall sequences from a MAT or HDF5 file.

    Parameters
    ----------
    data_path : str or pathlib.Path
        In a MATLAB ``.mat`` file, supply a scalar struct named ``data``
        or separate numeric variables with one row per trial. For ``.h5``
        and ``.hdf5`` files, use the transposed arrays under ``/data``.
        Both formats require subject, listLength, pres_itemnos and recalls.
        Supply a single listLength for a common length or one value per list.
    max_subjects : int, optional
        Keep the lowest participant IDs in their original trial order.
        Zero keeps everyone.

    Returns
    -------
    RecallDataset
        JAX arrays with one row per trial, including any additional trial
        fields. A vocabulary similarity matrix is read separately.

    Raises
    ------
    KeyError
        A required recall field or HDF5 data group is absent.
    TypeError
        The input contains unsupported data types.
    ValueError
        The MATLAB trial rows or integer codes are invalid.

    Examples
    --------
    >>> from jaxcmr import load_data
    >>> data = load_data("data/Dupertuys2026.mat", max_subjects=2)
    >>> data["recalls"].shape
    (8, 12)
    """
    path = Path(data_path)
    if path.suffix.lower() == ".mat":
        data_arrays = {key: jnp.asarray(value) for key, value in read_mat_trials(path).items()}
    else:
        data_arrays = load_hdf5_arrays(path)
        lengths = data_arrays["listLength"]
        count = data_arrays["subject"].size
        if lengths.size == 1:
            data_arrays["listLength"] = jnp.broadcast_to(lengths.reshape(()), (count, 1))
        elif lengths.size != count:
            raise ValueError("Supply one listLength or one value per study list.")
    if max_subjects != 0:
        data_arrays = limit_to_first_subjects(data_arrays, max_subjects)
    dataset: RecallDataset = {
        "subject": data_arrays["subject"],
        "listLength": data_arrays["listLength"],
        "pres_itemnos": data_arrays["pres_itemnos"],
        "recalls": data_arrays["recalls"],
    }
    for name, values in data_arrays.items():
        dataset[name] = values
    return dataset


def load_similarity(
    data_path: str | Path,
    similarity_path: str | Path | None = None,
    *,
    field: str = "semantic",
    required: bool = False,
) -> np.ndarray | None:
    """Select one vocabulary matrix by name, independently of the trial rows.

    Parameters
    ----------
    data_path : str or pathlib.Path
        The observations file passed to load_data.
    similarity_path : str or pathlib.Path, optional
        A separate ``.npy`` similarity matrix overrides the embedded field.
    field : str, optional
        Name inside the MATLAB ``similarity`` struct or HDF5 ``/similarity``
        group. The Dupertuys example contains semantic, emotional, visual
        and overall ratings.
    required : bool, optional
        Raise an error if the file has no similarity matrices. A misspelt
        field always raises an error when matrices are present.

    Returns
    -------
    numpy.ndarray or None
        Cue-by-target similarities in vocabulary order. Without a matrix,
        the default semantic field is optional for fitting.

    Examples
    --------
    >>> visual = load_similarity("data/Dupertuys2026.mat", field="visual")
    """
    if similarity_path is not None:
        path = Path(similarity_path)
        if path.suffix.lower() != ".npy":
            raise ValueError("Choose a .npy similarity matrix.")
        if path.name == "Dupertuys2026_semantic_distances.npy":
            raise ValueError(
                "Use Dupertuys2026_semantic_similarity.npy for fitting, not distances."
            )
        return np.load(path, allow_pickle=False)
    check_field_name(field)
    path = Path(data_path)
    if path.suffix.lower() == ".mat":
        matrices = mat_similarities(path)
        if field in matrices:
            return np.asarray(matrices[field])
        available = sorted(matrices)
    else:
        with h5py.File(path, "r") as file:
            group = file.get("similarity")
            if group is not None and not isinstance(group, h5py.Group):
                raise TypeError("Expected /similarity to be an HDF5 group.")
            if group is not None and field in group:
                ratings = group[field]
                if not isinstance(ratings, h5py.Dataset):
                    raise TypeError(f"Expected a matrix at /similarity/{field}.")
                return np.asarray(ratings[()])
            available = sorted(group.keys()) if group is not None else []
    if available or required or field != "semantic":
        choices = ", ".join(available) or "none"
        raise ValueError(
            f"{path.name} has no similarity field {field!r}. Available fields: {choices}."
        )
    return None


def _checked_matrices(data, similarities, semantic_similarity) -> dict[str, np.ndarray]:
    matrices = dict(similarities or {})
    if semantic_similarity is not None:
        if "semantic" in matrices:
            raise ValueError("Supply the semantic matrix only once.")
        matrices["semantic"] = semantic_similarity
    if matrices:
        from jaxcmr.specifications.inputs import validate_similarity

        for field, values in matrices.items():
            check_field_name(field)
            matrices[field] = validate_similarity(values, data)
    return matrices


def save_data(
    data: Mapping[str, Shaped[Array | np.ndarray, "..."]],
    path: str | Path,
    *,
    semantic_similarity: np.ndarray | None = None,
    similarities: Mapping[str, np.ndarray] | None = None,
) -> None:
    """Save the trial arrays in either format accepted by load_data.

    Parameters
    ----------
    data : mapping of str to NumPy or JAX arrays
        Named arrays with one row per trial. Use valid MATLAB field names
        when writing a MAT file.
    path : str or pathlib.Path
        Write a MATLAB ``data`` struct for ``.mat`` or the JAXCMR ``/data``
        group for ``.h5`` or ``.hdf5``. An existing file is overwritten.
    semantic_similarity : array, optional
        Square vocabulary matrix with cues in rows and targets in columns.
        Stored separately as ``similarity.semantic`` in MATLAB or
        ``/similarity/semantic`` in HDF5.
    similarities : mapping of str to NumPy arrays, optional
        Name each matrix by the property rated, for example
        ``{"semantic": meaning, "visual": appearance}``.
    """
    destination = Path(path)
    suffix = destination.suffix.lower()
    if suffix in {".h5", ".hdf5"}:
        save_dict_to_hdf5(
            data, destination, semantic_similarity=semantic_similarity, similarities=similarities
        )
        return
    if suffix != ".mat":
        raise ValueError("Choose a .mat, .h5 or .hdf5 file for the recall data.")

    write_mat(data, destination, _checked_matrices(data, similarities, semantic_similarity))


def save_dict_to_hdf5(
    data: Mapping[str, Shaped[Array | np.ndarray, "..."]],
    path: str | Path,
    *,
    semantic_similarity: np.ndarray | None = None,
    similarities: Mapping[str, np.ndarray] | None = None,
) -> None:
    """Write named arrays in the transposed /data HDF5 layout.

    Parameters
    ----------
    data : mapping of str to NumPy or JAX arrays
        Arrays stored under their supplied names. Each array is transposed with
        .T before writing; load_hdf5_arrays reverses that transformation.
        Recall-specific fields are not required.
    path : str or pathlib.Path
        Destination file. An existing file is overwritten, including its other
        groups. The parent directory must already exist.
    semantic_similarity : array, optional
        Square vocabulary matrix, rows as cues and columns as targets. Stored
        untransposed in /similarity/semantic, separately from the trial arrays.
    similarities : mapping of str to NumPy arrays, optional
        Additional named matrices stored under /similarity.

    Returns
    -------
    None
        The file is written and closed; input arrays remain unchanged.
    """
    matrices = _checked_matrices(data, similarities, semantic_similarity)
    with h5py.File(path, "w") as data_file:
        for field, matrix in matrices.items():
            data_file.create_dataset(f"similarity/{field}", data=matrix)
        data_group = data_file.create_group("data")
        for name, values in data.items():
            data_group.create_dataset(name, data=values.T)


def import_from_string(import_string: str) -> Any:
    """Import an attribute named by a dotted module path.

    Parameters
    ----------
    import_string : str
        Module path followed by one attribute name, such as module.function.
        The module is imported normally, including any module initialization.

    Returns
    -------
    Any
        The named Python object. Its interface depends on the requested object;
        the caller determines whether it is suitable for the intended operation.

    Raises
    ------
    ValueError
        The path has no module/attribute separator.
    ImportError
        The module cannot be imported.
    AttributeError
        The module does not contain the named attribute.
    """
    module_name, attribute_name = import_string.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, attribute_name)


def format_floats(iterable: Iterable[float], precision: int = 2) -> list[str]:
    """Format numeric values with a common number of decimal places.

    Parameters
    ----------
    iterable : iterable of float
        Values to format, in label order.
    precision : int, optional
        Number of digits after the decimal point. Defaults to two.

    Returns
    -------
    list of str
        Fixed-point labels in input order, using Python's numeric formatting.
    """
    number_format = f"{{:.{precision}f}}"
    return [number_format.format(value) for value in iterable]
