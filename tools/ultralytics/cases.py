"""Real image, tracking and OCR inputs, materialized once for both runtimes."""
import math
import shutil

import cv2
import numpy as np

SCRIPTS = "arabic cyrillic devanagari el en eslav korean latin ta te th".split()
HELPERS = {
    **{f"yolo26{s}-reid": "reid" for s in "nsmlx"},
    **{f"{s}_PP-OCRv5_mobile_rec": "recognition" for s in SCRIPTS},
    "PP-OCRv6_medium_rec": "recognition",
    "PP-LCNet_x0_25_textline_ori": "orientation",
}


def crops(root):
    # Hand-selected xyxy boxes on the original photos. No detector or tracker.
    assets = root / "stock" / "assets"
    if not assets.is_dir():
        assets = root / "inference" / "assets"
    bus, zidane = (cv2.imread(str(assets / f"{s}.jpg")) for s in ("bus", "zidane"))
    if bus is None or bus.shape[:2] != (1080, 810) or zidane is None or zidane.shape[:2] != (720, 1280):
        raise ValueError(f"Expected upstream bus.jpg and zidane.jpg in {assets}")
    people = []
    for image, boxes in [
        (bus, [(51, 399, 245, 897), (216, 403, 346, 861), (670, 392, 810, 878), (0, 558, 79, 871)]),
        (zidane, [(140, 201, 1150, 720), (754, 41, 1138, 719), (186, 212, 668, 637), (771, 45, 1084, 436)]),
    ]:
        for x, y, r, b in boxes:
            dx, dy = (r - x) * 0.01 + 5, (b - y) * 0.01 + 5
            people.append(image[max(0, int(y - dy)):int(b + dy), max(0, int(x - dx)):int(r + dx)])
    # Cero, emisiones, the vehicle branding, route and text along its roof.
    signs = [bus[y:b, x:r] for x, y, r, b in [
        (557, 546, 617, 583), (557, 575, 679, 617), (632, 429, 749, 456),
        (415, 320, 504, 353), (40, 326, 153, 374), (557, 328, 617, 353),
        (636, 329, 729, 354), (83, 268, 114, 282),
    ]]
    return {"reid": people, "recognition": signs,
            "orientation": [im[::-1, ::-1] if i % 2 else im for i, im in enumerate(signs)]}


def tensor(task, images):
    # OpenCV decodes BGR. ReID interpolates floats; OCR resizes bytes first.
    if task == "reid":
        # Match the crop size used by the upstream tracker.
        pixels = [cv2.resize(im[:, :, ::-1].astype(np.float32) / 255, (224, 224)) for im in images]
    elif task == "orientation":
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        pixels = [(cv2.resize(im, (160, 80))[:, :, ::-1] * np.float32(1/255) - mean) / std for im in images]
    else:
        widths = [48 * (im.shape[1] / im.shape[0]) for im in images]
        padded = [min(3200, max(320, int(w))) for w in widths]
        pixels = np.zeros((len(images), 48, max(padded), 3), np.float32)
        for out, im, width, cap in zip(pixels, images, widths, padded, strict=True):
            w = min(math.ceil(width), cap)
            out[:, :w] = (cv2.resize(im, (w, 48)) * np.float32(1/255) - 0.5) / 0.5
    return np.ascontiguousarray(np.asarray(pixels).transpose(0, 3, 1, 2), dtype="<f4")


def photos(root, name, task, shape):
    b, _, h, w = shape
    files = ("boats", "zidane", "bus") if name.endswith("-obb") else ("bus", "zidane", "boats")
    output = np.empty(shape, "<f4")
    for i, out in enumerate(output):
        im = cv2.imread(str(root / "stock/assets" / (files[i % 3] + ".jpg")))
        if im is None:
            raise ValueError(f"Image missing for {name}")
        ih, iw = im.shape[:2]
        if task == "classify":
            side = min(ih, iw)
            x, y = (iw - side) // 2, (ih - side) // 2
            im = im[y:y+side, x:x+side]
        elif not (task == "depth" or name.startswith("rtdetr-")):
            scale = min(w / iw, h / ih)
            dx, dy = w - round(iw * scale), h - round(ih * scale)
            im = cv2.resize(im, (w - dx, h - dy))
            im = cv2.copyMakeBorder(im, dy//2, dy-dy//2, dx//2, dx-dx//2,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        im = cv2.resize(im, (w, h))
        out[:] = im[:, :, ::-1].transpose(2, 0, 1) * np.float32(1/255)
    return output


def prepare(root, cache, name, batch):
    import json
    if __package__:
        from .prepare import FILES, digest
    else:
        from prepare import FILES, digest

    if name in HELPERS:
        file = root / "models" / (name + ".onnx")
        task, sha = HELPERS[name], FILES[file.name]
        x = tensor(task, crops(root)[task][:batch])
    else:
        file = root / "fixed" / str(batch) / (name + ".onnx")
        spec = json.loads(file.with_suffix(".json").read_bytes())
        if spec["name"] != name or spec["pt"] != FILES[name + ".pt"] or spec["shape"][0] != batch:
            raise ValueError(f"Unexpected export for {name}")
        task, sha = spec["task"], spec["sha256"]
        x = photos(root, name, task, spec["shape"])
    if digest(file) != sha:
        raise ValueError(f"Graph changed for {file}")
    folder = cache / str(batch)
    folder.mkdir(exist_ok=True, parents=True)
    graph = folder / "model.onnx"
    graph.unlink(missing_ok=True)
    try:
        graph.hardlink_to(file)
    except OSError:
        # The model cache may be on a different volume from the run directory.
        shutil.copyfile(file, graph)
    (folder / "input-shape.json").write_text(json.dumps(x.shape))
    x.tofile(folder / "input.bin")
    return dict(model=name, batch=batch, task=task, shape=list(x.shape),
                graph=sha, input=digest(folder / "input.bin"))
