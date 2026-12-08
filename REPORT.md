# Progress report: spectral mesh classification

Status as of 2026-12-07. The question (from PLAN.md): can a small set of Laplacian eigen-coefficients keep enough geometry for classification, while lowering the input size or training cost?

## Summary

- The complete pipeline is implemented and tested:
  - Laplacian operators and spectral features.
  - Cached data preparation, with perturbed test sets.
  - Nine models.
  - Training and evaluation scripts.
  - A resumable experiment runner.
  - An analysis script that writes the report tables and figures.
- All ModelNet40 meshes (12,311) are processed, with no failures. SHREC11 is processed with cotangent, graph and point-cloud Laplacians.
- Seven ModelNet40 runs (seed 42) are finished. A frozen Utonia feature probe is best (89.5% test accuracy). PointNet on raw points gets 83.5%. Spectral features alone with an MLP get 64–76%.
- PointNet on points rebuilt from only 32 spectral modes is as accurate as PointNet on the raw points (83.1% vs 83.5%).
- The experiment queue is paused. Most of the grid (E1 with other seeds and heavy models, E2–E8) has not run yet.

## What was built

| File | Purpose |
|---|---|
| `spectral.py` | Laplacians, eigenpairs, coefficients, invariant features |
| `prepare.py` | Builds a cache from a mesh dataset (parallel, resumable outputs) |
| `cache.py` | Packed array storage (one memory-mapped `.npy` per field) |
| `models.py` | All classifiers |
| `train.py` | Training with validation-based checkpoint selection |
| `diffusion_ops.py` | Precomputes DiffusionNet operators |
| `utonia_features.py` | Extracts frozen Utonia features |
| `evaluate.py` | Robustness tests on perturbed caches, and inference latency |
| `experiments.py` | Runs the E1–E8 grid; skips finished runs |
| `analyze.py` | Writes `results/summary.md`, `runs.csv` and figures |
| `tests/test_spectral.py` | 13 operator tests on a sphere (all pass) |

### Spectral representation

- The generalized eigenproblem `C φ = λ M φ` is solved with sparse shift-invert (`eigsh`), or with a dense solver for small inputs.
- Every shape is scaled to unit surface area. Eigenvalues then follow Weyl's law, λ_j ≈ 4πj, for every shape. Heat times and band edges come from this law, so they are the same for all shapes.
- Coefficients are `φᵀ M X` (Karni–Gotsman). Each eigenvector's sign is fixed so that its largest projection is positive.
- Invariant features:
  - log shape DNA (eigenvalues);
  - log heat trace;
  - pooled heat kernel signature (area-weighted mean, std and max);
  - band energies.

Five Laplacians are available:

| Name | Built on | Weights |
|---|---|---|
| `points` (default) | the 1,024 sampled points | Sharp–Crane robust point-cloud Laplacian |
| `points-graph` | the same neighbors | unit weights (connectivity only) |
| `cotan` | mesh vertices | cotangent |
| `robust` | mesh vertices | Sharp–Crane robust mesh Laplacian |
| `graph` | mesh vertices | unit weights |

**Why point-cloud Laplacians for ModelNet40.** ModelNet40 meshes are triangle soups, not connected surfaces. In a 60-mesh sample, the median mesh had 240 disconnected pieces (maximum 39,472). A mesh Laplacian has one zero mode per piece, so its low spectrum describes the pieces and not the shape. The point-cloud Laplacian on the 1,024 sampled points avoids this: each object has at most 4 components. It also lets the raw, coefficient and reconstruction inputs describe exactly the same points. SHREC11 meshes are clean (one component each, about 9.4k vertices), so the cotangent Laplacian is used there.

**Tests.** The tests run on a unit-area icosphere, with the cotangent and the robust Laplacians:
- Eigenvalues are within 1% of 4π·l(l+1).
- Eigenvectors are M-orthonormal.
- The coordinates lie in the first three nonconstant modes.
- The Dirichlet energy is correct.
- Features do not change under rotation.
- Heat limits are correct.
- There is one zero mode per connected component.

### Representations

| Code | Input |
|---|---|
| R0 `raw` | raw points |
| R1 `recon` | low-pass reconstruction with k modes |
| R2 `coeff` | k × 3 coefficients |
| R3 `dna`, `heat` | log eigenvalues, log heat trace |
| R4 `hks` | pooled heat kernel signature |
| R5 `energy` | band energies |
| `invariant` | R3 + R4 + R5 |
| R6 `all` | R2 + R3 + R4 + R5 |
| `tokens` | one token per mode (log λ, coefficients, energy) |
| `utonia` | frozen features from a pretrained model |

The cache stores k = 8, 16, 32, 64 and 128 modes for the k sweep.

### Models

| Model | Input | Description |
|---|---|---|
| `mlp` | spectral vectors | 3 × 256, LayerNorm, GELU, dropout 0.2 |
| `linear` | Utonia features | linear probe |
| `tokens` | spectral tokens | transformer, 4 layers × 128, masked padding |
| `pointnet` | points | original shared MLP + max pool |
| `pointnet2` | points | PointNet++ SSG (512/128/all centers) |
| `dgcnn` | points | k = 20, 4 EdgeConv layers, 1.8M parameters |
| `transformer` | points | points as tokens, 6 × 256, 8 heads |
| `ptv3` | points | Point Transformer V3 encoder trained from scratch, 38.7M parameters |
| `diffusionnet` | points + operators | reference implementation, 4 × 128 |
| (feature extractor) | points + normals | frozen Utonia base (137M), mean + max pooled |

- **Optimizer:** AdamW with warmup and cosine decay.
- **Augmentation:** point inputs are randomly scaled by [2/3, 3/2] and shifted by ±0.2.
- **Validation:** 10% of each class of the training split.
- **Checkpoint:** the one with the best validation mean class accuracy is kept. The test split is used only for the final numbers.

## Data and caches built

| Cache | Contents | Status |
|---|---|---|
| `mn40-points` | ModelNet40, 9,843 train / 2,468 test, robust point-cloud Laplacian | done, 0 failures |
| `mn40-points` Utonia features | frozen Utonia base, 12,311 objects | done (about 30 min on MPS) |
| `mn40-points` DiffusionNet operators | k = 128 | done |
| `mn40-points-graph` | unit-weight graph Laplacian (E4) | done |
| `shrec11-cotan`, `shrec11-graph`, `shrec11-points` | SHREC11, 30 classes, 10/10 split | done |
| `shrec11-points` DiffusionNet operators | | done |
| `mn40-test-*` (8 caches) | perturbed test sets (see below) | done |
| DiffusionNet operators for the perturbed test sets | | `rotate` done; the rest not done |

The eight perturbed test sets are:
- `rotate`: random 3D rotation.
- `noise01`, `noise02`: Gaussian noise, σ = 0.01 and σ = 0.02.
- `holes20`, `holes35`: points within radius 0.2 and 0.35 of a random surface point removed.

Distances are in units of the unit sphere that holds the shape.
- `resample`: a new point sample (seed 7).
- `points512`, `points2048`: different point counts.

## Preliminary results

ModelNet40, seed 42, a single run each. "Mean class" is the mean per-class accuracy. Times are training only, on Apple silicon (MPS).

| Model | Input | Test acc. | Mean class | Train time | Parameters |
|---|---|---|---|---|---|
| linear probe | frozen Utonia features | 0.895 | 0.875 | 3 min | 111k |
| PointNet | raw points (1,024 × 3) | 0.835 | 0.752 | 22 min | 34k |
| PointNet | reconstruction, k = 32 | 0.831 | 0.767 | 22 min | 34k |
| MLP | all spectral features, k = 32 | 0.761 | 0.696 | 8 min | 197k |
| spectral tokens | tokens, k = 32 | 0.747 | 0.685 | 24 min | 816k |
| MLP | invariant features | 0.720 | 0.667 | 6 min | 172k |
| MLP | coefficients only, k = 32 | 0.639 | 0.582 | 6 min | 168k |

Observations (one seed only, so treat these as preliminary):

1. **32 modes keep the shape information PointNet uses.** Accuracy on the reconstruction is within 0.4 points of the raw-point accuracy, and the mean class accuracy is slightly higher.
2. **Invariant features beat raw coefficients** by about 8 points. Coefficients depend on pose and on eigenvector sign and order. The invariants do not. Combining both gives another 4 points.
3. **The spectral MLPs are much cheaper but less accurate.** They train 3–4 times faster than PointNet, but on these inputs they are 7–20 points less accurate.
4. **The frozen Utonia probe is the strongest result.** But it uses a large pretrained model. Its pretraining data has not yet been checked for overlap with ModelNet40.

**Smoke tests.** All 12 model/input combinations ran end to end on a small cache (3 objects per class). Below is the measured speed per training step (batch 32 × 1,024 points, MPS):

| Model | ms per step |
|---|---|
| PointNet | 8 |
| DiffusionNet | 321 |
| PointNet++ | 440 |
| PTv3 (fp16) | 754 |
| DGCNN | 768 |
| point transformer | 800 |

## Experiment grid status

| Experiment | What it measures | Status |
|---|---|---|
| E1 | all models, 3 seeds | 7 of the cheap seed-42 runs done; seeds 43/44 and the heavy models (PointNet++, DGCNN, PTv3, point transformer, DiffusionNet) not run |
| E2 | k sweep (8–128) and reconstruction error | caches ready, not trained |
| E3 | feature ablation R2–R6 | not run |
| E4 | graph vs geometric Laplacian (ModelNet40 and SHREC11) | caches ready, not trained |
| E5 | data efficiency at 1/5/10/100% | not run |
| E6 | robustness, including pose change on SHREC11 | perturbed caches ready, not evaluated |
| E7 | per-class accuracy vs geometry | analysis code ready; needs E1 |
| E8 | cost accounting (preprocessing, training, latency) | not run |

The full GPU queue has 330 training jobs. The heavy models take several hours per run on MPS, so the complete grid needs several days on this machine. A CUDA workstation would be much faster.

## Engineering notes

- **Storage.** Caches and runs live on an external drive (`data` and `runs` are symlinks; neither is in git). The drive is exFAT with 1 MB clusters, so many small files waste a lot of space. The cache therefore stores each field as one stacked array: the ModelNet40 cache went from 12 GB to 1.0 GB.
- **MPS speed.** `torch.gather` was about 20 times slower than a flattened `index_select`, so all neighbor gathers use `index_select`. Mixed precision (fp16) helps only PTv3. Spectral inputs are batched on the device, without a DataLoader, which halved MLP training time.
- **DiffusionNet** comes from the reference repository (`.deps/diffusion-net`) in point-cloud mode. Its operators take 2–4 s per object.

## How to resume

```sh
export HF_HOME="<drive>/422-spectral/hf"
python experiments.py --kind cpu --only E1 E4 E6 E6eval E8   # caches and operators
python experiments.py --kind gpu --only E1 E3 E2 E1heavy E5 E4 E6eval E8   # training and evaluation
python analyze.py   # results/summary.md and figures
```

The runner skips finished runs and redoes unfinished ones from the start. Two jobs were stopped mid-way and will be redone: the MLP on coefficients with seed 43, and the DiffusionNet operators for `mn40-test-noise01`. `--dry-run` lists what would run.

## Next steps

1. Finish E1 (seeds 43/44 and the heavy models), then E3 and E2. These answer the main question.
2. Run E4, E5 and E6. E6 includes the SHREC11 cotangent experiment, where pose invariance should help the spectral features most.
3. Check Utonia's pretraining data for overlap with ModelNet40, and add Point-MAE as a published reference.
4. Run `analyze.py`, and add to the README the command that regenerates each table and figure.
