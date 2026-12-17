"""Interoperability of MATLAB and JAXCMR HDF5 recall files."""

import ast
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.io import loadmat, savemat

from jaxcmr import load_data, load_similarity, save_data
from jaxcmr.examples import copy_example_inputs
from jaxcmr.specifications.records import load_fit_features

DATA = Path(__file__).resolve().parents[1] / "data"
FIELDS = ("semantic", "emotional", "visual", "overall")


def _trials():
    return {
        "subject": np.array([[4], [2], [4]]),
        "listLength": np.array([[2], [2], [2]]),
        "pres_itemnos": np.array([[1, 2], [1, 2], [1, 2]]),
        "pres_itemids": np.array([[1, 2], [2, 1], [1, 2]]),
        "recalls": np.array([[1, 0], [2, 1], [0, 0]]),
        "selected": np.array([[True], [False], [True]]),
    }


@pytest.mark.parametrize("ext", ["mat", "h5", "hdf5"])
def test_matrix_selection_and_record_replay(ext, tmp_path):
    path = tmp_path / f"arrays.{ext}"
    data = _trials()
    semantic = np.array([[1, 0.2], [0.3, 1]])
    visual = semantic.T
    save_data(data, path, similarities={"semantic": semantic, "visual": visual})
    loaded = load_data(path, max_subjects=1)
    assert loaded.keys() == data.keys()
    for name, array in data.items():
        np.testing.assert_array_equal(loaded[name], array[[1]])
    np.testing.assert_array_equal(load_similarity(path), semantic)
    np.testing.assert_array_equal(load_similarity(path, field="visual"), visual)
    record = {"data_path": path.name, "semantic_input": "/similarity/visual"}
    np.testing.assert_array_equal(load_fit_features(record, tmp_path), visual)
    with pytest.raises(ValueError, match="unknown.*semantic, visual"):
        load_similarity(path, field="unknown")
    override = tmp_path / "other.npy"
    np.save(override, semantic / 2)
    np.testing.assert_array_equal(load_similarity(path, override, field="visual"), semantic / 2)
    if ext == "mat":
        stored = loadmat(path)
        np.testing.assert_array_equal(stored["data"]["subject"][0, 0], data["subject"])
        np.testing.assert_array_equal(stored["similarity"]["visual"][0, 0], visual)
    else:
        with h5py.File(path) as stored:
            np.testing.assert_array_equal(stored["data/subject"][()], data["subject"].T)
            np.testing.assert_array_equal(stored["similarity/visual"][()], visual)


def test_matlab_variable_and_single_list_shapes(tmp_path):
    path = tmp_path / "one.MAT"
    data = {k: v[:1].astype(float) for k, v in _trials().items()}
    savemat(path, data, appendmat=False)
    one = load_data(path)
    assert one["subject"].shape == (1, 1)
    assert one["recalls"].shape == (1, 2)
    assert one["recalls"].dtype.kind == "i"
    assert load_similarity(path) is None
    with pytest.raises(ValueError, match="semantic"):
        load_similarity(path, required=True)
    data["recalls"][0, 0] = 1.5
    savemat(path, {"data": data}, appendmat=False)
    with pytest.raises(ValueError, match="recalls.*integers"):
        load_data(path)


def test_matlab_column_vectors_and_missing_data(tmp_path):
    path = tmp_path / "study.mat"
    trials = _trials()
    trials["subject"] = trials["subject"].T
    trials["listLength"] = trials["listLength"].T
    savemat(path, {"data": trials})
    assert load_data(path)["subject"].shape == (3, 1)
    trials.pop("recalls")
    savemat(path, {"data": trials})
    with pytest.raises(KeyError, match="recalls"):
        load_data(path)


def test_v73_numeric_structs(tmp_path):
    path = tmp_path / "arrays.mat"
    data = _trials()
    matrix = np.array([[1, 0.1], [0.3, 1]])
    with h5py.File(path, "w", userblock_size=512) as file:
        file.create_group("#refs#")
        for key, array in data.items():
            ds = file.create_dataset("data/" + key, data=array.astype(float).T)
            ds.attrs["MATLAB_class"] = b"logical" if key == "selected" else b"double"
        file.create_dataset("similarity/emotional", data=matrix.T)
    loaded = load_data(path)
    assert loaded["selected"].dtype == bool
    for name, array in data.items():
        np.testing.assert_array_equal(loaded[name], array)
    np.testing.assert_array_equal(load_similarity(path, field="emotional"), matrix)


def test_mat_and_hdf5_bundle_have_identical_observations(tmp_path):
    copy_example_inputs(["data/Dupertuys2026.mat"], base_dir=tmp_path)
    path = tmp_path / "data/Dupertuys2026.mat"
    with h5py.File(DATA / "Dupertuys2026.h5") as old:
        raw = loadmat(path)["data"][0, 0]
        assert set(raw.dtype.names) == set(old["data"])
        for key, stored in old["data"].items():
            np.testing.assert_array_equal(raw[key], stored[()].T, strict=True)
    data = load_data(path)
    assert data["pres_itemids"].shape == (492, 12)
    assert len(np.unique(data["subject"])) == 123
    ids = np.asarray(data["pres_itemids"])
    pairs = {(i - 1, j - 1) for row in ids for i in row for j in row if 0 < i < j}
    assert len(pairs) == 408
    assert set(loadmat(path)["similarity"].dtype.names) == set(FIELDS)
    for field in FIELDS:
        matrix = load_similarity(path, field=field)
        assert matrix.shape == (73, 73)
        np.testing.assert_array_equal(matrix, matrix.T)
        assert all(np.isfinite(matrix[i, j]) for i, j in pairs)
    semantic = load_similarity(path)
    np.testing.assert_array_equal(semantic, np.load(DATA / "Dupertuys2026_semantic_similarity.npy"))
    distances = np.load(DATA / "Dupertuys2026_semantic_distances.npy")
    np.testing.assert_array_equal(1 - semantic.astype(np.float32), distances, strict=True)



@pytest.mark.parametrize("name", ["fitting", "distcrp", "distrank"])
def test_templates_select_the_same_ratings_by_name(name):
    path = DATA.parent / "templates" / f"{name}.ipynb"
    cells = json.loads(path.read_bytes())["cells"]
    (parameters,) = (
        cell for cell in cells if "parameters" in cell["metadata"].get("tags", [])
    )
    source = "".join(parameters["source"])
    keys = {"data_paths", "data_path", "similarity_field", "similarity_path", "distance_matrix_path"}
    settings = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in keys
    }
    first_path = settings["data_path"] if name == "fitting" else settings["data_paths"][0]
    assert first_path == "data/Dupertuys2026.mat"
    assert settings["similarity_field"] == "semantic"
    assert settings["similarity_path" if name == "fitting" else "distance_matrix_path"] is None
    assert all(f'"{field}"' in source for field in FIELDS)
    assert "field=similarity_field" in "".join(
        line for cell in cells if cell["cell_type"] == "code" for line in cell["source"]
    )
