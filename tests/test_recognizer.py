import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from constellation_recognizer import (
    IMAGES_DIR,
    compute_triangle_angles,
    draw_overlay,
    load_templates,
    match_triangle,
    recognize_constellation,
)

NAMES = ["Gemini", "Orion", "Scorpius", "Ursa Major", "Ursa Minor"]


def rotate_bound(img, angle):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    nw = int(h * abs(m[0, 1]) + w * abs(m[0, 0]))
    nh = int(h * abs(m[0, 0]) + w * abs(m[0, 1]))
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, m, (nw, nh))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("method", ["multistar", "triangle"])
def test_sample_images(name, method):
    templates = load_templates()
    res, overlay, mask, stars = recognize_constellation(IMAGES_DIR / f"{name}.jpg", method=method, templates=templates)
    assert res["predicted"] == name
    assert res["confidence"] >= 0.99
    assert len(stars) >= 3
    assert sum(res["triangle_angles"]) == pytest.approx(180.0, abs=1e-6)
    assert overlay.shape[:2] == mask.shape


@pytest.mark.parametrize("name", NAMES)
def test_transforms_and_thresholds(name):
    templates = load_templates()
    img = cv2.imread(str(IMAGES_DIR / f"{name}.jpg"))
    cases = [
        (rotate_bound(img, 45), 80),
        (cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), 80),
        (cv2.rotate(img, cv2.ROTATE_180), 80),
        (cv2.resize(img, None, fx=0.6, fy=0.6), 80),
        (cv2.resize(img, None, fx=1.4, fy=1.4), 80),
        (img, 60),
        (img, 120),
    ]
    for sample, thr in cases:
        res, _, _, _ = recognize_constellation(sample, threshold=thr, templates=templates)
        assert res["predicted"] == name


def test_cropped_orion():
    templates = load_templates()
    img = cv2.imread(str(IMAGES_DIR / "Orion.jpg"))
    res, _, _, _ = recognize_constellation(img[250:, :], templates=templates)
    assert res["predicted"] == "Orion"
    assert res["matched_count"] >= 7


def test_angle_and_boundary_edge_cases():
    angs = compute_triangle_angles((10, 10), (10, 50), (50, 10))
    assert angs == pytest.approx([45.0, 45.0, 90.0], abs=1e-6)
    obtuse = compute_triangle_angles((0, 0), (10, 2), (20, 0))
    assert max(obtuse) > 90.0 and sum(obtuse) == pytest.approx(180.0, abs=1e-6)
    assert compute_triangle_angles((5, 5), (5, 5), (10, 10)) is None

    templates = load_templates()
    dark = np.zeros((100, 120, 3), dtype=np.uint8)
    res, _, _, stars = recognize_constellation(dark, templates=templates)
    assert res["predicted"] == "Unknown" and len(stars) == 0

    stars_edge = [(0, 0, 5), (119, 99, 4), (119, 0, 3)]
    res_tri = match_triangle(stars_edge, templates)
    assert draw_overlay(dark, res_tri, stars_edge).shape == dark.shape


def test_random_sky_rejected():
    templates = load_templates()
    rng = np.random.default_rng(42)
    sky = np.zeros((600, 800, 3), dtype=np.uint8)
    for _ in range(30):
        cv2.circle(sky, (int(rng.integers(20, 780)), int(rng.integers(20, 580))), int(rng.integers(2, 6)), (255, 255, 255), -1)
    res, _, _, _ = recognize_constellation(sky, templates=templates)
    assert res["predicted"] == "Unknown"


def test_notebook_and_app(monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(plt, "show", lambda *a, **kw: None)
    monkeypatch.chdir(ROOT)

    nb = json.loads((ROOT / "Constellation Recognizer.ipynb").read_text(encoding="utf-8"))
    ns = {}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), cell.get("id", "cell"), "exec"), ns)
    plt.close("all")

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception
    assert any("Gemini" in m.value for m in at.metric)
