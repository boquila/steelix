"""Compare every output in order. Keep detector rows and decoded decisions separate."""
import json
import numpy as np


def outputs(folder):
    meta = json.loads((folder / "outputs.json").read_bytes())
    if not meta or len({name for name, _ in meta}) != len(meta):
        raise ValueError("Missing or repeated output names")
    result = {}
    for i, (name, dims) in enumerate(meta):
        values = np.fromfile(folder / f"out{i}.bin", "<f4").reshape(dims)
        if not values.size or not np.isfinite(values).all():
            raise ValueError(f"Empty or nonfinite output {name}")
        result[name] = values
    return result


def matching(edges):
    """Maximum one-to-one assignment, including ties with multiple candidates."""
    owners = {}

    def add(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owners or add(owners[j], seen):
                owners[j] = i
                return True
        return False

    for i in sorted(range(len(edges)), key=lambda k: len(edges[k])):
        add(i, set())
    return {i: j for j, i in owners.items()}


def detector_matches(actual, expected):
    missing = extra = 0
    for x, y in zip(expected, actual, strict=True):
        x, y = x[x[:, 4] >= .001], y[y[:, 4] >= .001]
        if (x.shape == y.shape and np.array_equal(x[:, 5], y[:, 5])
                and np.allclose(y, x, rtol=1e-4, atol=1e-4)):
            continue
        edges = []
        for row in x:
            candidates = np.flatnonzero((row[5] == y[:, 5]) & (np.abs(row[4] - y[:, 4]) <= 1e-4 + 1e-4 * abs(row[4])))
            valid = np.isclose(y[candidates], row, rtol=1e-4, atol=1e-4).all(axis=1)
            edges.append(candidates[valid])
        n = len(matching(edges))
        missing += len(x) - n
        extra += len(y) - n
    return dict(missing_above_0_001=missing, extra_above_0_001=extra)


def dense_errors(task, actual, expected, outside):
    """Check all aligned anchors before filtering, including changes below FP32 tolerance."""
    # The pinned dense heads have four coordinates, class scores, then
    # either 17 xyz joints, 32 mask coefficients or one rotation angle.
    extras = {"detect": 0, "pose": 51, "segment": 32, "obb": 1}[task]
    end = expected.shape[1] - extras
    if end <= 4 or expected.shape[1] >= expected.shape[2]:
        raise ValueError(f"Unknown dense {task} layout {expected.shape}")
    a, b = actual[:, 4:end], expected[:, 4:end]
    scores, reference = a.max(axis=1), b.max(axis=1)
    high = np.maximum(scores, reference) >= .001
    crossed = (scores >= .001) != (reference >= .001)
    # The detector retains the first winning class in a tie.
    changed = (a.argmax(axis=1) != b.argmax(axis=1)) & high
    different = outside.any(axis=1)
    wrong = (different & high) | changed | crossed
    return {
        "max_score_error": float(np.abs(scores - reference).max()),
        "outside_rows": int(different.sum()),
        "highest_affected_score": float(np.maximum(scores, reference)[different].max(initial=0)),
        "rows_above_0.001": int(high.sum()),
        "threshold_crossings": int(crossed.sum()),
        "changed_decisions": int(changed.sum()),
        "rows_outside_above_0.001": int((different & high).sum()),
        "unmatched_anchors": int(wrong.sum()),
    }


def decision_changes(row):
    """Count cases even when every scalar lies within the FP32 allowance."""
    if "unmatched_anchors" in row:
        return row["unmatched_anchors"]
    if "missing_above_0_001" in row:
        return row["missing_above_0_001"] + row["extra_above_0_001"]
    return row.get("changed_decisions", 0)


def compare(task, got, ref):
    from benchmark_models import detection_errors

    if list(got) != list(ref):
        raise ValueError("Output names or order changed")
    result = []
    for name, x in ref.items():
        y = got[name]
        if x.shape != y.shape or not np.isfinite(y).all():
            raise ValueError(f"Invalid output for {name}")
        error = np.abs(x - y.astype(np.float32, copy=False))
        outside = error > 1e-4 + 1e-4 * np.abs(x)
        row = dict(name=name, shape=list(x.shape), max_abs=float(error.max()), outside=int(outside.sum()))
        if x.ndim == 3 and task in ("detect", "segment", "pose", "obb"):
            if x.shape[1] == 300:
                row.update(detection_errors(y, x), **detector_matches(y, x))
            else:
                row.update(dense_errors(task, y, x, outside))
        elif task == "reid":
            def unit(vec):
                v = vec.astype(np.float64)
                norm = np.linalg.norm(v, axis=1, keepdims=True)
                if (norm == 0).any():
                    raise ValueError("Zero embedding")
                return v / norm
            row["min_cosine"] = float(np.clip(np.sum(unit(x) * unit(y), axis=1).min(), -1, 1))
        elif task in ("recognition", "orientation", "classify"):
            # Classification resolves ties to the last class. OCR uses the first.
            if task == "classify":
                x, y = x[..., ::-1], y[..., ::-1]
            a, b = x.argmax(axis=-1), y.argmax(axis=-1)
            if task == "recognition":
                def ctc(seq):
                    return [v for i, v in enumerate(seq) if v and (i == 0 or seq[i-1] != v)]
                row["changed_steps"] = int((a != b).sum())
                row["changed_decisions"] = sum(ctc(i) != ctc(j) for i, j in zip(a, b, strict=True))
            else:
                row["changed_decisions"] = int((a != b).sum())
        elif task == "semantic":
            row["changed_decisions"] = int((x != y).sum())
        result.append(row)
    return result
