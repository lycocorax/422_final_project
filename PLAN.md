# Spectral mesh representations for object classification: implementation plan

**Question.** Can low-dimensional spectral representations of 3D meshes preserve enough geometric information for object classification, while reducing model complexity or training time compared with raw point-cloud inputs?

**Hypotheses.**
- **H1 (information):** a few dozen spectral numbers carry enough geometry to classify objects, compared with raw points.
- **H2 (efficiency):** a lightweight network on those numbers matches the accuracy of heavier point-based models at lower training cost (reported with preprocessing included).
- **H3 (when it helps):** some object types and tasks benefit more than others from the spectral representation.

Status of the numbers in this document: the code in section 4 was run and tested (see section 11). Time estimates in section 10 are my estimates from compute counting, not measurements. Hyperparameters are starting points, not tuned values. Items marked *(verify)* come from memory or were not checked.

---

## 1. Concepts in one place

- **Mesh Laplacian (cotangent).** A sparse matrix built from triangle angles and vertex areas. It depends only on edge lengths and connectivity, so it ignores how the mesh sits in space. Generalized eigenproblem: `C phi = lambda M phi`, where `C` is the stiffness (weight) matrix and `M` the diagonal vertex areas.
- **Patterns (eigenvectors).** Per-vertex colorings, sorted from smooth (small lambda) to wiggly. They are perpendicular under the area-weighted dot product.
- **Spectral coefficients of xyz (Karni-Gotsman).** The vertex coordinates are three functions on the vertices. Project each onto the first k patterns: `c_k = sum_i M_i phi_k(i) * (x_i, y_i, z_i)`. Result: a k x 3 array. Position and bending live in these coefficients, not in the patterns.
- **Energy signature.** `E_k = ||c_k||^2`. Invariant to rotation and to eigenvector sign. Individual `E_k` can be unstable when eigenvalues repeat, so bin by eigenvalue band.
- **Eigenvalues ("shape DNA").** Intrinsic (pose-independent). Normalize the mesh to unit area first.
- **Heat kernel signature (HKS).** Per vertex: `sum_k exp(-lambda_k t) phi_k(x)^2` at several times t. Intrinsic and sign-invariant.
- **Heat trace.** `sum_k exp(-lambda_k t)`, one number per time per shape. Only meaningful at times where the first k eigenvalues dominate.

Intrinsic features (eigenvalues, HKS, heat trace) cannot see pose or bending. Extrinsic features (xyz coefficients, energy signature) can, but need care about rotation, scale and sign.

## 2. Repository layout

```
spectral-mesh/
  README.md
  pyproject.toml / environment.yml
  src/
    spectral.py          # section 4 (Laplacian, eigenpairs, features)
    preprocess.py        # load, clean, decimate, normalize, cache eigenpairs
    datasets.py          # torch Datasets for each representation (R0..R6)
    models/
      mlp.py  spectral_transformer.py  pointnet2.py  dgcnn.py
      naive_transformer.py  diffusionnet_wrapper.py
    train.py  eval.py  robustness.py
  configs/               # one yaml per (dataset, representation, model)
  tests/test_spectral.py # section 11
  scripts/               # slurm/Hyak launchers, timing, plotting
  cache/                 # per-mesh .npz of eigenpairs (gitignored)
```

## 3. Environment

Core: Python 3.10+, numpy, scipy, torch, trimesh, scikit-learn, pandas, matplotlib.
Mesh tools: pymeshlab or open3d (decimation, repair), `robust_laplacian` (point-cloud and bad-mesh Laplacians) *(verify package name and API)*.
Baselines: Pointcept (Point Transformer V3 and the Utonia inference code), the DiffusionNet reference implementation (`nmwsharp/diffusion-net`) *(verify)*.

Utonia: paper arXiv 2603.03283, weights at `huggingface.co/Pointcept/Utonia`, code at `github.com/pointcept/utonia`. Point Transformer V3 is arXiv 2312.10035 *(identified from memory)*.

## 4. Core code (tested)

This is `src/spectral.py`. It was run against a unit-area icosphere (section 11).

```python
"""Spectral features for triangle meshes (cotangent Laplacian)."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


def normalize_mesh(V):
    """Center at the origin; caller scales to unit area with scale_to_unit_area."""
    return V - V.mean(0)


def mesh_area(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()


def scale_to_unit_area(V, F):
    return V / np.sqrt(mesh_area(V, F))


def cotan_laplacian(V, F):
    """Return stiffness matrix C (sparse, PSD) and lumped vertex areas M (n,).
    Operator is L = M^-1 C; generalized eigenproblem is C phi = lam M phi."""
    n = len(V)
    i0, i1, i2 = F[:, 0], F[:, 1], F[:, 2]
    v0, v1, v2 = V[i0], V[i1], V[i2]

    def cot(a, b, c):  # cotangent of the angle at a
        u, w = b - a, c - a
        return (u * w).sum(1) / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1e-12)

    c0, c1, c2 = cot(v0, v1, v2), cot(v1, v2, v0), cot(v2, v0, v1)
    I = np.concatenate([i1, i2, i2, i0, i0, i1])
    J = np.concatenate([i2, i1, i0, i2, i1, i0])
    W = 0.5 * np.concatenate([c0, c0, c1, c1, c2, c2])
    Wm = sp.coo_matrix((W, (I, J)), shape=(n, n)).tocsr()
    C = sp.diags(np.asarray(Wm.sum(1)).ravel()) - Wm
    area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    M = np.bincount(F.ravel(), weights=np.repeat(area / 3, 3), minlength=n)
    return C.tocsc(), M


def eigenpairs(C, M, k):
    """Smallest k+1 generalized eigenpairs (includes the constant pattern).
    Columns of phi satisfy phi^T diag(M) phi = I."""
    vals, vecs = sla.eigsh(C, k=k + 1, M=sp.diags(M).tocsc(), sigma=-1e-6, which="LM")
    o = np.argsort(vals)
    vals, vecs = vals[o], vecs[:, o]
    vals[0] = max(vals[0], 0.0)
    return vals, vecs


def canonical_signs(phi, M):
    """Flip each pattern so its area-weighted skewness is positive.
    Fails (arbitrary) when skewness ~ 0, e.g. symmetric shapes."""
    s = np.sign((M[:, None] * phi**3).sum(0))
    s[s == 0] = 1
    return phi * s


def spectral_coeffs(V, M, phi):
    """Karni-Gotsman coefficients of the coordinates: array (k, 3), skipping pattern 0."""
    X = V - (M[:, None] * V).sum(0) / M.sum()
    return phi[:, 1:].T @ (M[:, None] * X)


def energy_signature(coeffs):
    """Rotation- and sign-invariant energy per pattern, normalized to sum 1."""
    E = (coeffs**2).sum(1)
    return E / E.sum()


def band_energy(lam, coeffs, edges):
    """Energy summed within eigenvalue bands (stable under degeneracy/order swaps)."""
    E = (coeffs**2).sum(1)
    b = np.digitize(lam[1:], edges)
    out = np.bincount(b, weights=E, minlength=len(edges) + 1)
    return out / out.sum()


def default_times(lam, n_times=16):
    lo, hi = 4 * np.log(10) / lam[-1], 4 * np.log(10) / lam[1]
    return np.exp(np.linspace(np.log(lo), np.log(hi), n_times))


def hks(lam, phi, times):
    """Heat kernel signature, (n_vertices, n_times). Includes pattern 0."""
    return (phi**2) @ np.exp(-np.outer(lam, times))


def hks_normalized(lam, phi, times):
    h = hks(lam, phi, times)
    return h / h.sum(1, keepdims=True)


def heat_trace(lam, times):
    return np.exp(-np.outer(times, lam)).sum(1)


def shape_dna(lam, k=None):
    """Eigenvalues of an area-normalized mesh (scale-invariant if area=1)."""
    return lam[1:(k + 1) if k else None]
```

Preprocessing convention used throughout: **center the mesh, then scale to unit area, then build the Laplacian.** Eigenvalues then scale-normalize automatically. Use `scale_to_unit_area(normalize_mesh(V), F)` before everything else.

## 5. Preprocessing pipeline (`preprocess.py`)

1. Load the mesh (trimesh). Drop degenerate faces and unreferenced vertices.
2. Decide the Laplacian path:
   - **Clean manifold mesh** (SHREC11): cotangent Laplacian directly.
   - **Dirty mesh** (much of ModelNet40): repair (merge duplicate vertices, remove non-manifold edges) or use `robust_laplacian` on the vertices or sampled points. Log which path each mesh took.
3. Decimate large meshes to a target vertex count (start with about 2,000 to 5,000) with quadric error decimation. Keep the decimation setting fixed across train and test.
4. Normalize: center, scale to unit area.
5. `C, M = cotan_laplacian(V, F)`; `lam, phi = eigenpairs(C, M, k=128)`.
6. Save to `cache/<dataset>/<id>.npz`: `lam` (k+1,), `coeffs` (k,3) from `spectral_coeffs`, `hks` pooled stats, `energy`, plus the sampled point cloud (for R0) and timing. Only the first `k` patterns are stored, not the full `phi` (except for DiffusionNet, which needs `phi` and the gradient operators).
7. Record per-mesh eigen-solve wall time and vertex count: these feed the cost analysis.

Cost note: the shift-invert sparse solver for 128 pairs is typically seconds for meshes of this size *(measure on your data)*. Cache everything once.

**Sign handling.** Eigenvector signs are arbitrary. Options to ablate:
- `none` (raw), with random sign-flip augmentation during training (flip `c_k` for random k),
- `canonical_signs` (skewness rule; unstable on symmetric shapes),
- sign-invariant features only (energy signature, eigenvalues, HKS).

**Degeneracy.** Repeated eigenvalues make individual patterns arbitrary within the eigenspace. Prefer band-binned energies (`band_energy`) and eigenvalue-based features over per-index values for the invariant representations.

## 6. Representations

| ID | Input | Dimension | Invariances | Notes |
|---|---|---|---|---|
| R0 | raw sampled points | N x 3 | none | Naive baseline. N = 1024 first. |
| R1 | points sampled from the mesh rebuilt with first k patterns | N x 3 | none | Tests "is low-pass geometry enough". Your Risk 1 fallback. |
| R2 | xyz coefficients, k x 3, flattened | 3k | none | Variants: raw, PCA-aligned, sign-augmented, canonical signs. |
| R3 | eigenvalues lambda_1..k and heat trace at fixed times | about k + 16 | pose, rotation | Shape DNA. |
| R4 | pooled HKS (mean, max, histogram over vertices, area-weighted) | about 16 x 3 | pose, rotation | Per-vertex HKS pooled to a shape vector. |
| R5 | band-binned energy signature | about 16 | rotation, sign | Extrinsic but invariant. |
| R6 | concatenations: R3+R4+R5, and R2+R3+R4+R5 | varies | varies | Test complementarity. |

Normalize every feature vector (z-score using train statistics only). Use log-spaced heat times from `default_times`.

## 7. Models

| Model | Inputs | Role | Starting point |
|---|---|---|---|
| Logistic regression, kNN, gradient-boosted trees | R2 to R6 | Floor for the representation alone | sklearn defaults, tune regularization |
| MLP | R2 to R6 | The lightweight model | 3 hidden layers, width 256 to 512, dropout 0.1 to 0.3, AdamW |
| Spectral token transformer | R2 tokens: one token per pattern `(lambda_k, c_k (3), E_k)` | Handles frequency structure | 4 layers, width 128, learned embedding of lambda, mean-pool head |
| PointNet++ and/or DGCNN | R0 and R1 | Naive point baselines at similar size | Standard classification configs |
| Naive transformer | R0 (points as tokens) | Full-attention baseline | 6 layers, width 256, 8 heads, flash attention (SDPA, bf16), MLP positional embedding of xyz, mean-pool head |
| DiffusionNet | per-vertex xyz or HKS/WKS, pooled | Spectral-aware baseline | Reference config: about 4 blocks, width 128, 128 eigenpairs *(verify defaults in the repo)* |
| Point Transformer V3, from scratch | R0 | Strong supervised baseline | Pointcept's classification config, adapt dataset path |
| Utonia, frozen, linear probe (optional fine-tune) | R0 | State-of-the-art reference | Extract pooled features once, fit logistic regression or a linear layer |

Optional third point baseline: group points into a few dozen patches first (farthest-point sampling plus kNN, as in Point-BERT and Point-MAE) and attend over patch tokens. Use it if full attention gets too slow at larger N.

Parameter matching: report parameters and FLOPs for every model, and where practical size the point baselines to be comparable to the MLP and token models so differences are not just capacity.

## 8. Datasets

| Dataset | Use | Caveat |
|---|---|---|
| SHREC11 (about 600 meshes, 30 classes, non-rigid) | Debugging, intrinsic features, pose-change robustness | Small; follow a standard split protocol *(verify the split used in the literature you compare against)* |
| ModelNet40 (about 12k models, 40 classes) | Main benchmark | Meshes often not manifold; objects pre-aligned |
| ShapeNetCore subset | Scaling, data efficiency | Needs cleanup; large |
| ScanObjectNN (optional) | Noisy real scans | No meshes: point-Laplacian path only |

Use each dataset's standard train/test split, plus a validation split carved from train for model selection (never tune on test).

## 9. Experiments

| ID | Experiment | What it answers |
|---|---|---|
| E1 | All models on all datasets, 3 to 5 seeds | Main comparison (H1, H2) |
| E2 | k sweep for spectral inputs: 8, 16, 32, 64, 128 | Accuracy vs dimensionality; also log Karni-Gotsman reconstruction error vs k |
| E3 | Feature ablation: R2 vs R3 vs R4 vs R5 vs R6 | Which spectral features carry the signal |
| E4 | Laplacian ablation: connectivity-only (graph) vs cotangent | Whether geometry-aware weights matter for classification. As I recall, Karni-Gotsman use a connectivity-only Laplacian *(verify in the paper)* |
| E5 | Data efficiency: train on 1%, 5%, 10%, 100% | Whether spectral inputs win in low-data regimes |
| E6 | Robustness: random SO(3) rotation, decimation or remeshing, noise, missing patches or holes, point-count change; pose change on SHREC11 | Invariance claims, failure modes |
| E7 | Task analysis (H3): per-class accuracy vs geometric properties (elongation, thinness, genus, symmetry); regression of a shape attribute | Which tasks benefit from the decomposition |
| E8 | Cost accounting: preprocessing time vs vertex count, training time, inference latency with and without preprocessing | The efficiency claim (H2) |

## 10. Compute estimates

Assumptions: ModelNet40-sized training set (about 9,800 objects), 1,024 points per object, bf16, one L40, 200 epochs. These are estimates from FLOP counting, not measurements.

| Model | Per epoch | Full run |
|---|---|---|
| Point Transformer V3 from scratch | about 1 to 3 min | about 3 to 10 hours |
| Naive transformer (6 layers, width 256, flash attention) | about 20 to 60 s | about 1 to 3 hours |
| Utonia frozen + linear probe | n/a | feature extraction probably under an hour; probe takes minutes |
| MLP or token transformer on spectral vectors | seconds | minutes |

Scaling: PTv3 is roughly linear in points per object. The naive transformer's attention cost grows with the square of N: attention is about N/(3d) times the rest of each layer (N points, width d). At N = 1024, d = 256 that ratio is about 1.3; at N = 4096 about 5x; at N = 8192 about 11x. Without flash attention the attention matrices will not fit in memory at large N. Budget roughly 15 to 40 L40-hours for 3 seeds of PTv3 plus the naive baseline on one dataset, before ablations.

**Before planning around these numbers:** time 200 iterations of each model at your real batch size and point count, then extrapolate. Data augmentation on the CPU is a common bottleneck, so use several loader workers.

## 11. Tests (`tests/test_spectral.py`)

These were run on a unit-area icosphere (2,562 vertices, 4 subdivisions) with the code above:

| Test | Result |
|---|---|
| Eigenvalues vs analytic sphere values (0; 25.1 x3; 75.4 x5; 150.8 x7 for unit area) | 0, 25.1 x3, 75.2 x5, 150.1: within about 0.5% |
| Patterns orthonormal under the area-weighted dot product | max error 0 (to printed precision) |
| Sphere coordinates live entirely in the first 3 non-constant patterns | energy fraction 1.0 |
| Sum of lambda_k E_k equals 2 x area (Dirichlet energy of the coordinates) | 2.0 vs 2.0 |
| Band energy signature invariant to a random rotation | difference 0 |
| Eigenvalues invariant to a random rotation | difference 0 |
| HKS tends to 1/area at large t | 1.0 |
| Heat trace tends to 1 at large t | 1.0 |

Add to the suite when you have real data: remeshing the same shape (decimate) should move eigenvalues, band energies and pooled HKS only slightly. If the classifier can tell two remeshings of one shape apart, it is learning the mesh and not the shape.

## 12. Order of work

1. **Pipeline.** `spectral.py` and tests in place; preprocess SHREC11; cache; timing log.
2. **Baselines.** PointNet++ and naive transformer on R0; Utonia linear probe; DiffusionNet. This gives the ceiling early.
3. **Spectral models.** R2 to R6 with MLP and token transformer; k sweep; ablations E3 to E5.
4. **ModelNet40 at scale.** Mesh cleanup path, caching, full comparison E1.
5. **Robustness and data efficiency.** E6, E7.
6. **Analysis and write-up.** E8, E9, Pareto plots (accuracy vs parameters, vs training time, vs total latency).

## 13. Metrics

- **Accuracy:** overall accuracy, mean per-class accuracy, macro-F1, top-5, confusion matrices.
- **Calibration:** expected calibration error.
- **Efficiency:** input dimension, parameters, FLOPs, peak GPU memory, time per epoch, time to target accuracy.
- **Total cost:** preprocessing time per mesh vs vertex count; inference latency with and without preprocessing.
- **Representation quality:** linear-probe and kNN accuracy; reconstruction error vs k.
- **Robustness:** accuracy vs perturbation strength; feature drift (relative change) under rotation and remeshing.
- **Reliability:** mean and standard deviation over seeds, bootstrap confidence intervals, McNemar test between pairs of models.

## 14. Risks and decisions to settle

1. **Raw xyz coefficients are not invariant** to rotation or scale, and signs are arbitrary. Aligned datasets hide this, so treat random rotation as a robustness test and report both.
2. **Mesh quality** in ModelNet40 and ShapeNet. Decide early on repair vs the point-Laplacian path, and report how many meshes took each path.
3. **Efficiency claim honesty.** Spectral inputs move cost into preprocessing. Report both training time and total pipeline cost.
4. **Compute budget.** Decide whether PTv3 from scratch is feasible or only the frozen Utonia probe.
5. **Dataset priority.** ModelNet40 as the main benchmark with SHREC11 for debugging, or the reverse.
6. **Headline claim.** Input dimension, training time, or both. This decides which plots lead.
7. **Risk 2 fallback.** For large meshes, decimate first and cache; use smaller synthetic meshes if needed.

## 15. Open questions to verify in the sources

- Which Laplacian the original Karni-Gotsman paper uses, and how it handles ordering of eigenvectors.
- DiffusionNet's default hyperparameters and operator-caching API.
- Utonia's expected input conventions for object-level data (normalization, grid size, whether color and normals are required), and the recommended way to extract a pooled global feature.
- Standard train/test splits for SHREC11 and the preprocessing used by prior work on ModelNet40 meshes.