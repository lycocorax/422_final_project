# Spectral mesh classification

## Todo
- try using spectral energy signatures? as well as concat basis + coefficients?
- binary classification (e.g. rough vs jagged) using transformer on experiemental version ( basis + coefficients (flatten & concat) ) vs baseline, which is transformer on raw data (3 * number of points)
- try using modelnet or transformer
- compare using k = large and small
- compare training wall time & classification success rate



Can a small set of mesh Laplacian coefficients retain enough geometry for classification while lowering the input size or training cost?

Progress and preliminary results: [REPORT.md](REPORT.md). Research plan: [PLAN.md](PLAN.md).

## Data

- **ModelNet40** (main benchmark): the original OFF archive with its official splits, `<root>/<class>/{train,test}/*.off`. `prepare.py` skips macOS `._*` files. [Princeton ModelNet downloads](https://modelnet.cs.princeton.edu/download.html)
- **SHREC11 non-rigid** (30 classes x 20 watertight meshes): arranged as `data/shrec11/<class>/{train,test}` with a fixed random 10/10 split per class (seed 0), the split size used by MeshCNN and DiffusionNet.

`data` and `runs` are symlinks to an external drive; caches and runs are large.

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
