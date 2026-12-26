import hashlib

import numpy as np

from .calibration import NearProfile as NearProfile
from .calibration import calibrate_near as calibrate_near
from .core import audit as audit
from .experiment_report import experiment_html as experiment_html
from .experiments import contamination_curve as contamination_curve
from .experiments import nested_impact as nested_impact
from .impact import impact as impact
from .planning import catalog as catalog
from .planning import compare as compare
from .planning import suggest as suggest
from .report import LEVELS
from .report import Finding as Finding
from .report import Report as Report
from .scanner import scan as scan


def audit_cv(data, splitter, *, target=None, group=None, **kwargs):
    """Run the same checks on each positional split from a sklearn splitter."""
    y = data[target] if target else None
    groups = data[group] if group else None
    reports = []
    for i, j in splitter.split(data, y, groups):
        i, j = np.asarray(i), np.asarray(j)
        for idx in (i, j):
            if (
                idx.ndim != 1
                or idx.dtype.kind not in "iu"
                or (idx < 0).any()
                or (idx >= len(data)).any()
            ):
                raise ValueError(
                    "Fold indices must be valid nonnegative integer positions"
                )
        r = audit(data.iloc[i], data.iloc[j], target=target, group=group, **kwargs)
        r.check(
            "cv_overlap",
            np.isin(j, i),
            "Fold trains on validation positions",
            "Repair the splitter before fitting.",
            scope="test",
            severity="critical",
        )
        for indices, scope in [(i, "train"), (j, "test")]:
            _, counts = np.unique(indices, return_counts=True)
            r.check(
                "cv_repeated_index",
                bool((counts > 1).any()),
                "Repeated fold positions",
                "Check bootstrap sampling and score weighting.",
                scope=scope,
            )
        r.findings.sort(key=lambda f: LEVELS.index(f.severity))
        reports.append(r)
    return reports


def audit_images(train, test, *, distance=4):
    """Compare local image paths using horizontal and vertical difference hashes."""
    from PIL import Image, ImageOps

    if not 0 <= distance <= 128 or not len(train) or not len(test):
        raise ValueError("Provide nonempty path lists and distance 0..128")

    r = Report(len(train), len(test), ["image"])

    def fingerprint(path):
        with Image.open(path) as src:
            oriented = ImageOps.exif_transpose(src)
            img = oriented.convert("L")
            pixels = (
                img.size,
                hashlib.sha256(oriented.convert("RGB").tobytes()).digest(),
            )
            mode = src.mode
            entropy = img.entropy()
            x = np.asarray(img.resize((9, 8)))
            y = np.asarray(img.resize((8, 9)))
            bits = np.concatenate(
                [(x[:, 1:] > x[:, :-1]).ravel(), (y[1:] > y[:-1]).ravel()]
            )
            return (
                int.from_bytes(np.packbits(bits).tobytes(), "big"),
                pixels,
                mode,
                entropy,
            )

    def inspect(paths, scope):
        data = []
        for path in paths:
            try:
                data.append(fingerprint(path))
            except (OSError, ValueError, Image.DecompressionBombError):
                data.append(None)
        r.check(
            "image_invalid",
            [item is None for item in data],
            "Image cannot be decoded",
            "Check file paths and recover corrupted originals.",
            scope=scope,
            severity="critical",
        )
        r.check(
            "image_uniform",
            [item is not None and item[3] < 0.1 for item in data],
            "Very low grayscale entropy",
            "Inspect blank captures and rendering failures.",
            scope=scope,
        )
        r.check(
            "image_small",
            [item is not None and min(item[1][0]) < 32 for item in data],
            "Image side shorter than 32 pixels",
            "Verify expected resolution and thumbnail selection.",
            scope=scope,
            severity="info",
        )
        return data

    left = [item for item in inspect(train, "train") if item]
    right = inspect(test, "test")
    if not left:
        r.notes.append("No readable training images for comparison.")
        return r
    refs = {v[0] for v in left}
    pixels = {v[1] for v in left}
    modes = {v[2] for v in left}
    r.check(
        "image_pixels",
        [v is not None and v[1] in pixels for v in right],
        "Matching oriented RGB pixels",
        "Group identical decoded images together.",
        scope="test",
    )
    r.check(
        "image_mode",
        [v is not None and v[2] not in modes for v in right],
        "Unseen image mode",
        "Apply consistent color conversion.",
        scope="test",
    )
    r.notes.append(
        "First frame only. Low-texture images can collide. Compare originals visually."
    )
    r.check(
        "image_near",
        [
            v is not None and any((v[0] ^ k).bit_count() <= distance for k in refs)
            for v in right
        ],
        "Similar image fingerprints across splits",
        "Keep crops, resizes and augmentations with the source image.",
        scope="test",
        evidence=f"Hamming distance ≤ {distance}/128",
    )
    r.findings.sort(key=lambda f: LEVELS.index(f.severity))
    return r
