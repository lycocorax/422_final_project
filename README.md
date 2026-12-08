# Point-cloud classification with spectral encoders

Given a point cloud of one object, predict its class. We want to measure which shape cues survive Laplacian-based processing and whether spectral models offer a useful trade-off between classification accuracy, model size, and training time.

## Repository status

The experimental pipeline from `origin/spectral-experiments` (`1de57ce`) is integrated into local `main`. See [REPORT.md](REPORT.md) for the single-seed results and [PLAN.md](PLAN.md) for the broader experiment grid. Caches and runs live outside Git and need to be recovered or rebuilt.

## Target models

All four pipelines take the same fixed-size normalized XYZ point cloud and produce class logits and a predicted label. Use ModelNet40's OFF meshes as a source of sampled points, with no mesh connectivity at model input time. Build Laplacians from those same sampled points using the experimental branch's robust point-cloud operator.

| Model | Input to the network | Implementation status |
| --- | --- | --- |
| Raw MLP | Flattened XYZ, length `3N` | Reuse the MLP, add raw XYZ to its allowed input routes, and verify training and evaluation. |
| PointNet | `N × 3` XYZ | Reuse the existing PointNet-style shared MLP and max pooling. |
| Diffusion Transformer | Per-point features with learned spectral heat diffusion | Proposed classification model. Reuse the spectral operators and attention block. Apply learned diffusion to point features, then self-attention and permutation-invariant pooling. Verify an otherwise identical diffusion-off model. |
| Eigenpair MLP | `[eigenvalues, flatten(eigenvectors)]`, length `k + Nk` | Reuse the MLP and eigensolver. Add an input adapter and cache the first `k` positive eigenvectors aligned to the XYZ rows, with the associated eigenvalues and a documented padding rule. Check reuse of the existing DiffusionNet operator cache where the operator, ordering, and precision agree. |

The experimental branch already has a spectral-token transformer over eigenvalues, XYZ projection coefficients and energy, plus separate DiffusionNet and raw-point transformer models. The proposed Diffusion Transformer combines learned diffusion with attention. The eigenpair MLP consumes eigenvectors directly, while the existing coefficient MLP uses their projections of XYZ. At `N = 1024` and `k = 32`, eigenpairs have 32,800 input values versus 3,072 for raw XYZ. Measure actual model size and costs before making compactness claims.

## Implementation checklist

- [x] Integrate the experimental pipeline into local `main`.
- [ ] Locate the existing caches and run artifacts, then reproduce a small end-to-end run.
- [ ] Freeze common point sampling, normalization, sample IDs, and stratified validation indices from the official training split. Use separate split and training seeds. Verify that all four models see identical object IDs and labels. Use the same augmentation policy for all four, starting with augmentation off for cached spectra.
- [ ] Wire up raw MLP and eigenpair MLP inputs and the Diffusion Transformer. Use deterministic point ordering for flattened inputs, document the eigenvector sign convention and how padded modes are handled, and reuse train-only normalization. Verify that prediction and perturbation evaluation rebuild or load features using the same point ordering as training.
- [ ] Check eigensolver residuals and mass orthogonality, padding and cache alignment, logits and gradients for each model, diffusion at zero time, and permutation behavior of the pooled models. Log configuration, seeds, versions, device, cache provenance and failures with each run.

## Experiment checklist

- [ ] **Main benchmark.** Run four-way ModelNet40 classification at a common point count (start at 1,024). Use the same splits, comparable tuning and training budgets, and validation-selected checkpoints. Aim for three training seeds per finalist with fixed validation indices. Report mean and standard deviation for overall and mean per-class test accuracy. Keep test data out of configuration selection.
- [ ] **Ablations.** Start with a validation sweep at `k = 16, 32, 64` for the spectral models and run the transformer with and without diffusion at matched width and depth. Compare eigenvalues-only with full eigenpairs and add a coefficient MLP if compute permits. Report the parameter increase from concatenation and, if feasible, include a parameter-matched raw/eigenpair MLP comparison. Compare PointNet on raw XYZ and low-pass XYZ at the same point count to isolate filtering from architecture.
- [ ] **Shape cues.** Use per-class accuracy and confusion matrices to see which distinctions change. Pick a small, predeclared set of examples or class pairs with a documented hypothesis about coarse silhouette versus fine parts. Plot paired raw and reconstructed clouds and predictions. Perturb the same test objects with resampling or a point-row permutation, recompute the spectral inputs as appropriate, and measure accuracy drops. Sign flips and rotations within repeated eigenspaces are additional tests for eigenvector sensitivity. Use qualitative binary classification or a labeled roughness probe as an optional diagnostic, with controlled labels and object-level splits if trained separately.
- [ ] **Efficiency.** On the same hardware and precision, record trainable parameters, model bytes, input/cache bytes, preprocessing time including eigendecomposition, training wall time and time per epoch, and inference latency with and without preprocessing. Include validation and I/O in total run time or state their exclusion. Plot test accuracy against parameters and training time, and show where preprocessing changes the ranking. Record batch size and optionally peak memory.
- [ ] **External comparison.** Include an appropriate published ModelNet40 method and describe differences in preprocessing, pretraining, and test-time voting. Use a same-split local reference from the branch if practical. Prioritize the four models, diffusion ablation, and reproducible reporting over the branch's full experiment grid. If compute is tight, narrow the validation sweep first and report the exact number of completed seeds.

## Stretch goal · Mesh Laplacian comparison

- [ ] Compare the unweighted mesh graph Laplacian (`graph`, `L = D - A`) with the cotangent mesh Laplacian (`cotan`) on clean meshes such as the SHREC11 subset already set up on the experimental branch. Use the same vertices, faces, and split for both. Keep the raw XYZ MLP as a reference and use the same eigenpair MLP architecture for both Laplacian variants.
- [ ] Keep the eigenpair input size fixed across objects. Compute both bases on the mesh vertices, then interpolate each of the first `k` positive mode functions at the same `N` surface samples using the same faces and barycentric weights. Feed those sampled mode values and their eigenvalues to the MLP. Use the same `k`, sample order, training budget and seeds. Record the mass and eigenvector normalization conventions, since the cotangent pipeline changes both weights and the mass matrix. Compare overall and mean per-class accuracy and preprocessing time. Report results as a comparison of the two operator pipelines.

The experimental branch already has both mesh operator options in `prepare.py`, but the eigenpair MLP still needs an input adapter for sampled mode values. The existing DiffusionNet path builds a robust point-cloud Laplacian from sampled XYZ. A mesh cotangent comparison uses face connectivity, so it is a separate experiment from the main point-cloud-only benchmark.

## Report and submission checklist

Based on the [CSE 422 project guidelines](project_guidelines%20%281%29.pdf).

- [ ] **Proposal.** One page with team members, chosen paper and target result, the extension, datasets and compute, and one risk with a fallback. Confirm the Nov. 13, 11:59 p.m. Canvas submission.
- [ ] **Report.** Submit on Canvas by Dec. 11 at 11:59 p.m. Use 5–10 pages, 11-point font, a single column and one-inch margins. References are outside the page count. LaTeX is recommended. End with a contribution statement for a two-person team and the AI usage note required by course policy.
- [ ] **Report content.** Open with the problem, motivation and related work. Explain the course connection through symmetric positive semidefinite eigendecomposition and SVD, orthogonal projection, and the graph Dirichlet energy identity. For the mass-weighted operator, explain `Cφ = λMφ` and mass orthogonality. Connect low modes to smooth variation, truncation to lost detail, and heat diffusion to `exp(-tλ)`. Describe all four pipelines and justify the controls, splits and metrics. Include an accuracy/cost table, a mode-count plot, ablation results, per-class or qualitative examples, and an interpretation of limitations such as sampling, basis instability and preprocessing costs.
- [ ] **Code.** Submit one ZIP on Canvas with code, setup steps and an exact command to regenerate every report figure and table. Verify the commands from a clean checkout. Link to datasets and model weights and keep those large files out of the ZIP.
- [ ] **Presentation.** Confirm the in-person slot with Jerry during the week of Dec. 7 or the following week. Plan about 12 minutes of talk plus questions within the 15-minute slot. Both partners should present. Cover the course tool, strongest controlled result, and the accuracy/cost trade-off.

## Data

- **ModelNet40** (main benchmark): the original OFF archive with its official splits, `<root>/<class>/{train,test}/*.off`. `prepare.py` skips macOS `._*` files. [Princeton ModelNet downloads](https://modelnet.cs.princeton.edu/download.html)
- **SHREC11 non-rigid** (30 classes x 20 watertight meshes): arranged as `data/shrec11/<class>/{train,test}` with a fixed random 10/10 split per class (seed 0), the split size used by MeshCNN and DiffusionNet.

The original experiments stored large caches and runs on an external drive. Configure local paths for your setup. The main benchmark samples 1,024 XYZ points per object regardless of source mesh vertex count. To test resolution, compare 1,024 versus 2,048 sampled points on the same objects, first holding the number of modes fixed and then increasing it. The existing 2,048-point test cache measures robustness to a sampling change, while matched training and testing at each resolution measure the benefit of higher resolution.

## Install

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
git clone --depth 1 https://github.com/nmwsharp/diffusion-net .deps/diffusion-net   # DiffusionNet baseline
python -m pytest tests                                                            # operator checks on a sphere
```

PTv3 and Utonia come from the `point-transformer-v3` package (pure PyTorch, runs on CUDA, MPS and CPU). Utonia weights download from Hugging Face on first use (CC BY-NC 4.0); set `HF_HOME` to choose the cache folder. `--device auto` picks CUDA, then MPS, then CPU.

## Pipeline

```sh
# 1. Cache raw points, spectral coefficients, reconstructions and invariant features.
python prepare.py --root <ModelNet40> --out data/mn40-points                       # robust point-cloud Laplacian
python prepare.py --root data/shrec11 --out data/shrec11-cotan --laplacian cotan  # mesh cotangent Laplacian
# 2. Extra inputs for two baselines.
python utonia_features.py --cache data/mn40-points        # frozen Utonia, mean+max pooled
python diffusion_ops.py --cache data/mn40-points          # DiffusionNet operators
# 3. Train (--model network, --input representation).
python train.py --cache data/mn40-points --out runs/x --model mlp --input all --k 32 --test
# 4. Robustness and latency on another cache's test split.
python prepare.py --root <ModelNet40> --out data/mn40-test-rotate --splits test --perturb rotate
python evaluate.py --run runs/x --cache data/mn40-test-rotate
# 5. Whole grid (resumable) and the report tables and figures.
python experiments.py --only E1 E2 E3 E4 E5 E6 E6eval E8
python analyze.py          # results/summary.md and figures
```

**Laplacians.** ModelNet40 meshes are triangle soups: in a 60-mesh sample, the median mesh had 240 disconnected pieces (maximum 39,472) and 62 to 150k vertices. A mesh Laplacian then has one zero mode per piece. The main cache therefore builds the Sharp-Crane robust Laplacian on the 1,024 sampled surface points (`--laplacian points`). The raw, coefficient and reconstruction inputs then describe exactly the same points. `points-graph` keeps the same neighbors with unit weights (connectivity only, as in Karni-Gotsman). `graph`, `cotan` and `robust` build on the mesh vertices, for clean meshes such as SHREC11.

**Representations** (PLAN.md, section 6): `raw` points (R0), `recon` low-pass reconstruction with k modes (R1), `coeff` k x 3 coefficients (R2), `dna` log eigenvalues and `heat` log heat trace (R3), `hks` pooled heat kernel signature (R4), `energy` band energies (R5), `invariant` = R3+R4+R5 and `all` = R2+R3+R4+R5 (R6), `tokens` one token per mode, `utonia` frozen features. Geometric Laplacians use unit area, so eigenvalues follow `lam_j ~ 4 pi j` for every shape. Heat times and band edges are derived from that, so they are the same for every shape.

**Models** (`models.py`): `mlp` (3 x 256, LayerNorm, dropout 0.2), `linear` probe, `tokens` (spectral token transformer, 4 x 128), `pointnet` (the original shared MLP + max pool), `pointnet2` (SSG), `dgcnn` (k = 20), `transformer` (points as tokens, 6 x 256, 8 heads, SDPA), `ptv3` (PTv3 encoder trained from scratch, xyz features, 2 cm grid, patch 128), `diffusionnet` (reference implementation on the point cloud, xyz input, 4 x 128). Training uses AdamW with warmup and cosine decay. Point inputs get random scaling in [2/3, 3/2] and a shift in [-0.2, 0.2]. The checkpoint with the best validation mean class accuracy is kept.

## Published and pretrained comparisons

Use Point-MAE as a published ModelNet40 classification reference. Record pretraining, input point count, vote protocol, and evaluation differences. A local modern comparison could use frozen Utonia Tiny features, pooled by object with a trained linear head on the same split. Report feature extraction and probe training costs separately and check pretraining data for overlap. The rubric asks for meaningful ablations and a comparison with state-of-the-art or other course methods. It does not name a specific encoder. [Point-MAE paper](https://arxiv.org/abs/2203.06604) · [Utonia repository](https://github.com/Pointcept/Utonia)

For the final submission, put the code in one ZIP and add the command that regenerates each report table and figure to this README. The current run commands generate the underlying metrics and caches. Keep dataset archives and model weights out of the submission.

## Transfer the repository

From this directory, `git bundle create spectral-mesh.bundle --all` packages committed history for offline transfer. Copy that bundle to the workstation and run `git clone spectral-mesh.bundle spectral-mesh`. Download datasets and install dependencies on the workstation separately.
