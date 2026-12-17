"""Read vocabulary associations independently of trial-level arrays."""

import numpy as np

from jaxcmr.components.factory import source_categories_by_item
from jaxcmr.helpers import load_similarity

EMBEDDED = "/similarity/semantic"

__all__ = [
    "EMBEDDED", "load_similarity", "validate_similarity", "validate_trials", "vocabulary_ids",
]


def vocabulary_ids(data):
    """Validate one-based vocabulary IDs against local study codes."""
    if "pres_itemids" not in data:
        raise ValueError(
            "Supply pres_itemids with a vocabulary ID for each studied item."
        )
    ids = np.asarray(data["pres_itemids"])
    codes = np.asarray(data["pres_itemnos"])
    if (
        ids.shape != codes.shape
        or ids.ndim != 2
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any((ids == 0) != (codes == 0))
    ):
        raise ValueError(
            "pres_itemids must match pres_itemnos with positive integer IDs and zero padding."
        )
    for row, local in zip(ids, codes, strict=True):
        if len(set(zip(row, local, strict=True))) != len(set(local)):
            raise ValueError(
                "A local item code has conflicting vocabulary IDs within one list."
            )
    return ids


def validate_similarity(matrix, data=None):
    """Check the vocabulary and only require ratings for pairs used together."""
    values = np.asarray(matrix)
    if (
        values.ndim != 2
        or values.shape[0] != values.shape[1]
        or not values.size
        or values.dtype.kind not in "fiu"
    ):
        raise ValueError(
            "Supply a square numeric similarity matrix, with cues in rows and targets in columns."
        )
    if data is not None:
        ids = vocabulary_ids(data)
        if ids.max(initial=0) > len(values):
            raise ValueError(
                "A pres_itemids value exceeds the similarity matrix size. ID 1 indexes row 0."
            )
        for row in ids:
            index = np.unique(row[row > 0]).astype(int) - 1
            missing = ~np.isfinite(values[np.ix_(index, index)])
            np.fill_diagonal(missing, False)
            if missing.any():
                i, j = np.argwhere(missing)[0]
                raise ValueError(
                    f"Missing similarity for vocabulary IDs {index[i] + 1} and {index[j] + 1}."
                )
    return values


def validate_trials(data, required):
    """Check the study and recall fields consumed by the named models."""
    if missing := set(required).difference(data):
        raise ValueError("Required data fields missing: " + ", ".join(sorted(missing)))
    codes = np.asarray(data["pres_itemnos"])
    sizes = np.asarray(data["listLength"]).ravel()
    recalls = np.asarray(data["recalls"])
    if (
        codes.ndim != 2
        or not len(codes)
        or codes.dtype.kind not in "iu"
        or len(sizes) != len(codes)
        or np.any(sizes < 1)
        or np.any(sizes > codes.shape[1])
        or np.any(codes < 0)
        or np.any(codes > sizes.max())
        or np.asarray(data["subject"]).size != len(codes)
    ):
        raise ValueError("Check study codes, listLength and participant rows.")
    if (
        recalls.ndim != 2
        or len(recalls) != len(codes)
        or recalls.dtype.kind not in "iu"
        or recalls.shape[1] == 0
        or np.any(np.diff((recalls > 0).astype(int), axis=1) > 0)
        or np.any(recalls < 0)
        or np.any(recalls > codes.shape[1])
    ):
        raise ValueError(
            "List the recalled study positions in order, followed by zero padding."
        )
    for row, positions in zip(codes, recalls, strict=True):
        recalled = row[positions[positions > 0] - 1]
        if len(recalled) == len(positions) and len(set(row) - {0}) > len(recalled):
            raise ValueError(
                "Include a final zero when recall stops before all items are recalled."
            )
        if 0 in recalled or len(set(recalled)) != len(recalled):
            raise ValueError("Use correct, unrepeated recalls of studied items only.")
    if "valence" in required:
        vocabulary_ids(data)
        valence = np.asarray(data["valence"])
        if valence.shape != codes.shape or not np.isfinite(valence[codes > 0]).all():
            raise ValueError("Provide a finite valence for each study presentation.")
        source_categories_by_item(data, signed=False)
