"""Checks of the eigenvector export on a small synthetic point cache."""

import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cache  # noqa: E402
import visualize_eigenvectors as ve  # noqa: E402

MODES = 6


@pytest.fixture(scope="module")
def point_cache(tmp_path_factory):
    root = tmp_path_factory.mktemp("cache")
    shapes = [trimesh.creation.icosphere(subdivisions=3), trimesh.creation.capsule(height=2, radius=.4),
              trimesh.creation.box(), trimesh.creation.annulus(r_min=.5, r_max=1, height=.3)]
    samples, records = [], []
    for i, mesh in enumerate(shapes):
        points, _ = trimesh.sample.sample_surface(mesh, 400, seed=i)
        points = points - points.mean(0)
        samples.append({"raw": points / np.linalg.norm(points, axis=1).max()})
        records.append({"mesh": f"shape{i}.off", "label": i // 2, "split": ["train", "test"][i % 2], "index": i})
    cache.save_stacked(root / "arrays", samples)
    manifest = {"classes": ["round", "boxy"], "laplacian": "points", "records": records, "failures": []}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def args(point_cache, **overrides):
    values = dict(cache=point_cache, modes=MODES, classes=None, per_class=2, split="all", ids=None,
                  laplacian=None, points=200)
    return Namespace(**{**values, **overrides})


def test_payload_shapes_and_scaling(point_cache):
    payload = ve.build_payload(args(point_cache))
    assert payload["laplacian"] == "points" and len(payload["objects"]) == 4
    for obj in payload["objects"]:
        assert len(obj["points"]) == 200 and len(obj["modes"]) == MODES
        lam = np.array(obj["eigenvalues"])
        assert np.all(lam > 0) and np.all(np.diff(lam) >= -1e-6)
        values = np.array(obj["modes"])
        assert values.shape == (MODES, 200) and np.abs(values).max() <= 1


def test_modes_match_prepare_signs(point_cache):
    """The largest XYZ projection of each exported mode is positive, as in prepare.spectrum."""
    points = np.asarray(cache.open_cache(point_cache)["raw"][0], dtype=np.float64)
    import spectral
    C, M = spectral.point_cloud_laplacian(points)
    M = M / M.sum()
    _, vectors, _ = ve.object_modes(points, "points", MODES)
    projection = vectors.T @ (M[:, None] * (points - M @ points))
    assert np.all(projection[np.arange(MODES), np.abs(projection).argmax(1)] > 0)


def test_selection(point_cache):
    rows = ve.select_rows(json.loads((point_cache / "manifest.json").read_text()), ["boxy"], 1, "all", None)
    assert [r["mesh"] for r in rows] == ["shape2.off"]
    with pytest.raises(ValueError):
        ve.select_rows(json.loads((point_cache / "manifest.json").read_text()), ["nope"], 1, "all", None)


def test_html_embeds_payload(point_cache, tmp_path):
    out = tmp_path / "eig.html"
    ve.main(args(point_cache, out=out, points=50))
    html = out.read_text()
    assert "/*__EIGEN_DATA__*/" not in html and '"modes":6' in html
