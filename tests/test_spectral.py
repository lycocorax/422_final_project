"""Checks of spectral.py against the analytic spectrum of a sphere (PLAN.md, section 11)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spectral  # noqa: E402

K = 32


@pytest.fixture(scope="module", params=["cotan", "robust"])
def sphere(request):
    mesh = trimesh.creation.icosphere(subdivisions=4)
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    V = spectral.scale_to_unit_area(V - V.mean(0), F)
    build = spectral.cotan_laplacian if request.param == "cotan" else spectral.robust_laplacian
    C, M = build(V, F)
    lam, phi = spectral.eigenpairs(C, M, K + 1, np.random.default_rng(0))
    return V, F, C, M, lam, phi, build


def test_eigenvalues_match_sphere(sphere):
    _, _, _, _, lam, _, _ = sphere
    # Unit-area sphere has radius r = 1/sqrt(4 pi); eigenvalues l(l+1)/r^2 with multiplicity 2l+1.
    expected = np.concatenate([[4 * np.pi * l * (l + 1)] * (2 * l + 1) for l in range(5)])
    assert lam[0] == pytest.approx(0, abs=1e-6)
    np.testing.assert_allclose(lam[1:25], expected[1:25], rtol=0.01)


def test_orthonormal_under_mass(sphere):
    _, _, _, M, _, phi, _ = sphere
    np.testing.assert_allclose(phi.T @ (M[:, None] * phi), np.eye(K + 1), atol=1e-8)


def test_coordinates_live_in_first_three_modes(sphere):
    V, _, _, M, _, phi, _ = sphere
    c = spectral.spectral_coeffs(V, M, phi[:, 1:])
    energy = (c**2).sum(1)
    assert energy[:3].sum() / energy.sum() == pytest.approx(1, abs=1e-4)


def test_dirichlet_energy_of_coordinates(sphere):
    # sum_k lam_k |c_k|^2 = trace(X^T C X) = 2 * area for a unit-area surface.
    V, _, C, M, lam, phi, _ = sphere
    c = spectral.spectral_coeffs(V, M, phi[:, 1:])
    assert (lam[1:] * (c**2).sum(1)).sum() == pytest.approx(2, rel=0.01)
    assert np.trace(V.T @ (C @ V)) == pytest.approx(2, rel=0.01)


def test_features_invariant_to_rotation(sphere):
    V, F, _, M, lam, phi, build = sphere
    R = Rotation.random(random_state=1).as_matrix()
    c = spectral.spectral_coeffs(V, M, phi[:, 1:])
    a = spectral.invariant_features(lam, phi, M, c, 1, K)
    Cr, Mr = build(V @ R.T, F)
    lam_r, phi_r = spectral.eigenpairs(Cr, Mr, K + 1, np.random.default_rng(0))
    b = spectral.invariant_features(lam_r, phi_r, Mr, spectral.spectral_coeffs(V @ R.T, Mr, phi_r[:, 1:]), 1, K)
    # K + 1 = 33 cuts the l = 5 eigenspace (modes 25..35), so per-vertex HKS at the
    # smallest time depends slightly on which basis of that space the solver returns.
    for name in ("shape_dna", "heat_trace", "hks"):
        np.testing.assert_allclose(a[name], b[name], rtol=1e-2, atol=1e-4, err_msg=name)
    np.testing.assert_allclose(a["band_energy"], b["band_energy"], atol=1e-6)


def test_heat_limits(sphere):
    _, _, _, _, lam, phi, _ = sphere
    t = np.array([10.0])
    np.testing.assert_allclose(spectral.hks(lam, phi, t), 1.0, rtol=1e-6)  # 1 / area
    assert spectral.heat_trace(lam, t)[0] == pytest.approx(1.0, rel=1e-6)


def test_components_get_separate_zero_modes():
    a = trimesh.creation.icosphere(subdivisions=2)
    b = a.copy()
    b.apply_translation([3, 0, 0])
    mesh = trimesh.util.concatenate([a, b])
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    V = spectral.scale_to_unit_area(V, F)
    ncomp, _ = spectral.components(len(V), F)
    lam, _ = spectral.eigenpairs(*spectral.cotan_laplacian(V, F), 4)
    assert ncomp == 2
    assert lam[:2] == pytest.approx(0, abs=1e-6)
    assert lam[2] > 1
