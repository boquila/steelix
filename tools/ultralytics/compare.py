"""Independent checks for decoded Ultralytics predictions. No image I/O in the timer."""
from pathlib import Path
import json

import numpy as np

if __package__:
    from .accuracy import matching
else:
    from accuracy import matching


def outputs(directory):
    root = Path(directory)
    for i, record in enumerate(json.loads((root / "results.json").read_bytes())):
        tensors = {}
        for key in sorted(record.keys() - {"path", "image", "input"}):
            dtype = "<u2" if key == "semantic_mask" else "<f4"
            data = np.fromfile(root / f"{i}-{key}.bin", dtype=dtype).reshape(record[key])
            if not np.isfinite(data).all():
                raise ValueError(f"{key} has nonfinite values")
            tensors[key] = data
        yield (Path(record["path"]).name, record["image"], record["input"]), tensors


LIMITS = dict(box_px=.01, keypoint_px=.01, angle_rad=1e-4, score=1e-4,
              visibility=1e-4, probability=1e-4, mask_error=.001,
              changed_labels=.0001, depth_error=1e-4)


def mask_error(left, right):
    union = np.count_nonzero(np.logical_or(left, right))
    return np.count_nonzero(left != right) / max(union, 1)


def order(ref, got, key):
    """Match boxes once within each class, preserving the associated predictions."""
    x, y = ref[key], got[key]
    if sorted(x[:, -1]) != sorted(y[:, -1]):
        raise ValueError("different class counts")
    limits = [LIMITS["box_px"]] * 4
    if key == "obb":
        limits.append(LIMITS["angle_rad"])
    limits.extend([LIMITS["score"], 0])
    candidates = [np.flatnonzero((np.abs(y - row) <= limits).all(axis=1)) for row in x]

    def linked(i, j):
        if "masks" in ref and mask_error(ref["masks"][i], got["masks"][j]) > LIMITS["mask_error"]:
            return False
        if "keypoints" in ref:
            err = np.abs(ref["keypoints"][i] - got["keypoints"][j])
            return (err[..., :2] <= LIMITS["keypoint_px"]).all() and (err[..., 2:] <= LIMITS["visibility"]).all()
        return True

    if any(len(ids) > 1 for ids in candidates):
        candidates = [[j for j in ids if linked(i, j)] for i, ids in enumerate(candidates)]
    assignment = matching(candidates)
    if len(assignment) != len(x):
        raise ValueError("unmatched box, score or associated prediction")
    return [assignment[i] for i in range(len(x))]


def compare(reference, candidate):
    """Return worst errors across every result and every image of the request."""
    errors = {}
    has_values = False

    def track(name, values):
        errors[name] = max(errors.get(name, 0), float(np.max(values, initial=0)))

    for a, b in zip(outputs(reference), outputs(candidate), strict=True):
        if a[0] != b[0]:
            raise ValueError("image, input size or original size changed")
        expected, actual = a[1], b[1]
        if expected.keys() != actual.keys():
            raise ValueError("different output fields")
        perm = None
        for key, x in expected.items():
            has_values |= bool(x.size)
            y = actual[key]
            if x.shape != y.shape:
                raise ValueError(f"{key}: {x.shape} vs {y.shape}")
            if key in ("boxes", "obb"):
                perm = order(expected, actual, key)
                y = y[perm]
                track("box_px", np.abs(x[:, :4] - y[:, :4]))
                track("score", np.abs(x[:, -2] - y[:, -2]))
                if key == "obb":
                    track("angle_rad", np.abs(x[:, 4] - y[:, 4]))
            elif key in ("masks", "keypoints") and perm is None and not len(x):
                # Empty pose frames have an empty keypoints array and no boxes.
                continue
            elif key in ("masks", "keypoints") and (perm is None or len(perm) != len(x)):
                raise ValueError("missing corresponding boxes")
            elif key == "masks":
                for left, right in zip(x, y[perm], strict=True):
                    track("mask_error", mask_error(left, right))
            elif key == "keypoints":
                y = y[perm]
                track("keypoint_px", np.abs(x[..., :2] - y[..., :2]))
                track("visibility", np.abs(x[..., 2:] - y[..., 2:]))
            elif key == "probs":
                # Upstream Probs::top1 returns the last maximum on a tie.
                if x.ravel()[::-1].argmax() != y.ravel()[::-1].argmax():
                    raise ValueError("different winning class")
                track("probability", np.abs(x - y))
            elif key == "semantic_mask":
                track("changed_labels", np.mean(x != y))
            elif key == "depth":
                track("depth_abs", np.abs(x - y))
                track("depth_error", np.abs(x - y) / (1.0 + np.abs(x)))
            else:
                raise ValueError(f"unverified field {key}")
    if not has_values:
        raise ValueError("No predictions to compare in this request")
    return errors
