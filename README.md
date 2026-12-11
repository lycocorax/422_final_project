# Point-cloud classification with spectral encoders

Given a point cloud of one object, predict its class. We want to measure which shape cues survive Laplacian-based processing and whether spectral models offer a useful trade-off between classification accuracy, model size, and training time.

## Repository status

The experimental pipeline from `origin/spectral-experiments` (`1de57ce`) is integrated into local `main`. See [REPORT.md](REPORT.md) for the single-seed results and [PLAN.md](PLAN.md) for the broader experiment grid. Caches and runs live outside Git and need to be recovered or rebuilt.

## Target models

The current experiment plan lives in this README on branch `train`. `PLAN.md` contains the older, broader grid and `REPORT.md` contains historical preliminary runs. Current timing changes and the `coeff-dna` input require the updated files from this branch. Full CUDA smoke tests remain pending on the workstation.

Use the same ModelNet40 objects and 1,024 sampled points per object. The main spectral paths build operators on those points. Utonia's current extraction code also uses sampled surface normals from the source mesh. Disclose this extra input and its pretrained weights in the comparison.

| Input family | Model | Training route |
| --- | --- | --- |
| XYZ | Frozen Utonia encoder with a trainable linear classification head | `--model linear --input utonia` after running `utonia_features.py` |
| XYZ | PointNet-style shared MLP with max pooling | `--model pointnet --input raw` |
| Point-cloud Laplacian | DiffusionNet using XYZ and cached diffusion operators | `--model diffusionnet --input diffusion` after running `diffusion_ops.py` |
| Point-cloud Laplacian | Spectral MLP | `--model mlp --input coeff` and `--model mlp --input coeff-dna` |

All four predict the same 40 ModelNet40 categories. PointNet learns from an `N x 3` XYZ array. Utonia consumes XYZ, one normal vector per point, and zero placeholder colors, then produces a frozen mean-and-max-pooled embedding whose linear head learns the classes. DiffusionNet learns from XYZ using mass weights, eigenpairs and gradient operators computed on those same points. The MLP learns from a flattened `3k` or `4k` feature vector. Each model produces 40 class scores, and argmax gives the predicted label.

The cache's normals are unit vectors perpendicular to the source triangle at each sampled point. `prepare.py` computes them from the triangle-edge cross product and saves them as `arrays/normal.npy`. They provide local surface orientation. A point-only deployment would need to estimate normals from neighboring points and include that estimation cost. The current Utonia benchmark uses the saved mesh normals, so report that input advantage.

Compare accuracy on identical object splits and inference latency at a clearly stated input boundary. For training, Utonia measures adaptation cost with pretrained weights already available, including feature extraction and head fitting. Its original encoder pretraining cost is outside this measurement. PointNet, DiffusionNet and the spectral MLP are trained from scratch. Show pretraining status and trainable versus frozen parameter counts beside the timings. Use the scratch-trained models for conclusions about learning efficiency from scratch, and Utonia for the practical accuracy and adaptation-cost reference.

Use the first `k` positive Laplacian modes. Each mode contributes three XYZ projection coefficients, computed as `??MX`, where `M` contains point weights. The coefficient vector has `3k` entries. Appending the associated log eigenvalues gives `4k` entries and lets the model associate projection strength with spectral frequency. At `k = 32`, these inputs have 96 and 128 values. Flattened eigenvectors would contribute `Nk` entries tied to point order. Coefficients summarize geometry in each mode and can still change with pose, eigenvector sign, or rotations within nearly repeated eigenspaces.

| Input | Meaning |
| --- | --- |
| `coeff` | Signed XYZ projections onto the retained modes. |
| `coeff-dna` | The same projections plus one log eigenvalue per mode. Missing modes are zero-padded. |
| `coeff-dna-hks-energy` | `coeff-dna` plus pooled HKS and band energy. Uses the cached geometric summaries. |
| `dna` | ShapeDNA, the sorted log eigenvalues alone. |
| `heat` | Log heat trace at several diffusion times, summarizing decay over the spectrum. |
| `hks` | Per-point heat kernel signatures summarized by their weighted mean, standard deviation and max at each diffusion time. |
| `energy` | Squared XYZ projection magnitudes aggregated across frequency bands. |
| `invariant` | ShapeDNA, heat trace, pooled HKS and band energy. |
| `all` | Coefficients concatenated with the invariant summaries. |

## Experiment checklist

Include `coeff-dna-hks-energy` as the third MLP variant, using the same split, training seeds and budget as `coeff` and `coeff-dna`. This tests adding HKS and energy together. The existing `all` input additionally includes heat trace. With the default 16 heat times and 16 energy bands, the new input has `4k + 64` values, or 96 at `k = 8`.

The team reports that `k = 8` performed best in its sweep. Use it as the leading candidate and include it in the augmented-input comparison. Record the winning input variant, validation metric, split seed, training budget and artifact path before treating it as the selected configuration. The augmented input still needs validation because adding summaries may change the preferred mode count. Coefficient and DNA inputs can select any positive `k` up to the cache's largest stored mode count, including 8 from a cache prepared with `--k 16 32 64`. Reconstructions require an explicitly prepared mode count.

```sh
python train.py --cache data/mn40-points --out runs/main-coeff-dna-hks-energy-k8-s42 --model mlp --input coeff-dna-hks-energy --k 8 --epochs 100 --seed 42 --split-seed 42 --device cuda
```

An existing geometric point-cloud cache already has HKS and energy, so it can be reused. These summaries use the largest mode budget in that cache. A sweep of `--k` on a shared cache varies the coefficient and DNA prefixes while holding the cached summaries fixed. State that budget in the report. To vary every component's mode budget together, prepare a separate cache with a single `--k` value per budget. End-to-end timing for the new input recomputes the summaries at the cache's largest budget to match training.

- [ ] **ModelNet40 accuracy.** Share object IDs, point samples, split seed, and training precision. Start with augmentation off for all routes. Select configurations on validation and evaluate finalists on the official test set. Report overall and mean per-class accuracy, plus mean and standard deviation across training seeds where available. Label Utonia as pretrained and frozen, and record checkpoint provenance and any known data overlap.
- [ ] **Mode sweep.** Sweep `k = 16, 32, 64` on validation for both MLP inputs, then compare finalists on test. Use separate DiffusionNet operator caches if sweeping its mode count, since it reads the count from its operator cache. Compare `dna`, `hks`, `invariant` and `all` as secondary diagnostics if time permits. The cached heat, HKS and energy summaries depend on the largest mode count used during cache preparation, so rebuild those summaries per budget for a true mode sweep on them.
- [ ] **Shape cues.** Plot accuracy against `k` for both MLP inputs. Compare per-class changes and confusion matrices. Show paired raw and low-pass reconstructions for representative classes where the models differ, and use those examples to form hypotheses about coarse shape and fine details.
- [ ] **Mesh versus connectivity.** On shared clean SHREC11 meshes, compare `--laplacian cotan` with `--laplacian graph` using the same vertices, faces, splits, `k` and MLP architecture. Start with `coeff` on both; `coeff-dna` also works on both. Disclose the different mass and normalization conventions. For a ModelNet40 point-cloud comparison, compare `points` with `points-graph` on identical XYZ samples. Those are two separate comparisons.
- [ ] **Optional extensions.** Try the point transformer or learning a cotangent operator from point clouds after the core benchmark is complete.

## Secondary benchmark on SHREC11

### Full SHREC ablation runner

`run_shrec.py` runs PointNet, frozen Utonia plus linear head, DiffusionNet, and 31 MLP feature configurations per training seed. The MLP grid takes every subset of DNA, heat trace, HKS and band energy, with coefficient inclusion as a second factor. It includes 15 matched pairs and the coefficient-only reference. The empty input is omitted because a classifier needs an input feature. Architecture width and depth stay fixed, while parameter counts vary with feature dimension.

Use a fresh single-budget cache so all summaries and coefficients use the same spectral budget. The default is `k = 8`, which is a starting choice for SHREC and still requires SHREC validation. DiffusionNet uses its separate operator budget, 128 by default. Organize SHREC first, activate the environment and clone the DiffusionNet dependency, then run:

```sh
CUDA_VISIBLE_DEVICES=0 python run_shrec.py --prepare --dry-run
CUDA_VISIBLE_DEVICES=0 python run_shrec.py --prepare
# Add further training seeds using the existing cache.
CUDA_VISIBLE_DEVICES=0 python run_shrec.py --seeds 43 44
# Measure validation inference with the other GPU idle.
CUDA_VISIBLE_DEVICES=0 python run_shrec.py --seeds 42 43 44 --evaluate
```

All runs use 200 epochs, split seed 42, augmentation off and fresh output directories under `runs/shrec-e200-ablation`. Completed runs with matching configurations are skipped. Interrupted runs require inspection or a new output root. Use `--prepare` once, since it rebuilds Utonia and DiffusionNet artifacts. Validation remains the selection split, and official test evaluation is a later step after configurations are fixed. Thirty-four runs are launched per seed, or 102 runs across three seeds. Keep the per-run metrics, cache manifest and split file with the results.

After extracting the original numbered OFF meshes and downloading the category file, organize them once. This copies the source files, uses a fixed seed-0 10/10 split per class, and saves `split.json`. Choose a fresh output directory.

```sh
python organize_shrec.py --raw data/shrec11-raw --categories data/shrec11-download/categories.txt --out data/shrec11 --seed 0
```

Add a 200-epoch `invariant` MLP run to the SHREC comparison. This concatenates log eigenvalues (DNA), log heat trace, pooled HKS and band energy. The squared coefficient energies retain geometric information while removing dependence on XYZ-axis orientation. Numerical basis ambiguity and discretization can still affect the features, so measure rotation stability empirically.

```sh
CUDA_VISIBLE_DEVICES=0 python train.py --cache data/shrec11-points --out runs/shrec-e200-invariant-k8-s42 --model mlp --input invariant --k 8 --epochs 200 --seed 42 --split-seed 42 --device cuda
```

In this command, `k = 8` selects the DNA prefix. Heat trace, HKS and band energy retain the mode budget used to prepare the cache, typically 64 for the commands below. Record both budgets. Cached validation and test evaluation support this input. The `--end-to-end` inference timer supports `invariant` for point-cloud geometric caches and recomputes the summaries at the cache mode budget.

Use the 600-shape, 30-class SHREC11 nonrigid subset for a separate classification experiment. Arrange OFF files as `data/shrec11/<class>/{train,test}/*.off`, with a recorded fixed 10/10 object split per class. The trainer reserves one of the ten training objects per class for validation, giving 270 training, 30 validation and 300 test objects. Models must be trained anew for these 30 labels. The raw archive needs conversion into this directory layout before preparation.

Start with a shared point-cloud cache and the same four pipelines. Include a `--model mlp --input invariant` control when assessing rotation stability. Signed XYZ coefficients retain pose dependence, even when concatenated with invariant features. DiffusionNet currently receives XYZ, so rotation invariance is also an empirical question for it.

```sh
python prepare.py --root data/shrec11 --out data/shrec11-points --laplacian points --points 1024 --k 8 16 32 64 --workers 4
python utonia_features.py --cache data/shrec11-points --device cuda
python diffusion_ops.py --cache data/shrec11-points --workers 4
```

Repeat the ModelNet40 training commands with this cache and fresh SHREC11 output names. Select mode counts on SHREC11 validation independently of ModelNet40. With only one validation object per class, report split sensitivity if compute permits.

SHREC11 tests nonrigid pose variation. To measure rigid rotation robustness directly, evaluate each fixed checkpoint on the same held-out objects before and after several seeded SO(3) rotations. Rotate sampled points and normals together, keep point indices fixed, and rebuild spectral inputs or embeddings from the rotated data. Report accuracy drop and prediction agreement. The existing `prepare.py --perturb rotate` rotates meshes before sampling, so point samples can change too. A strictly paired point-rotation cache utility remains to be implemented.

For a separate mesh operator study, prepare `cotan` and `graph` caches from the same clean mesh split and compare the MLP inputs at matched budgets. Keep this mesh-input experiment labeled separately from the point-cloud benchmark.

## Timing measurements

`evaluate.py --end-to-end` records both batch-one inference measurements on the same sampled objects. In the evaluation JSON, `end_to_end_latency.median_seconds` and `p95_seconds` include online preprocessing, device transfer and prediction. `end_to_end_latency.without_preprocessing` records forward execution and class prediction on prepared device inputs. The `preprocessing` and `transfer` fields record those components separately. The older `latency.forward_seconds_batch1` and `forward_seconds_batch32` remain available as repeated forward-only measurements on a cached batch. Component medians need not sum to the total median.

- [ ] **Training cost.** Record preprocessing, fit wall time, and total as separate columns. For PointNet, count only its required input preparation. For Utonia, include normals and frozen feature extraction plus head fitting. For DiffusionNet, include building its operators and eigendecomposition plus fitting. For the spectral MLP, include Laplacian construction, eigendecomposition, and feature assembly plus fitting. Report representative from-scratch totals and label any cache reuse. The shared preparation cache also computes extra features and reconstructions, so its whole wall time is a pipeline cost and can overstate what a particular model needs. Use the same input boundary and split scope for all rows. If preparation includes the held-out split, label that cost separately from training-split preparation.
- [ ] **Inference latency.** Run `evaluate.py --latency --end-to-end` on selected runs. It times batch-one prediction from sampled XYZ in host memory, including required operators or feature extraction, device transfer, and prediction. Utonia's input also includes precomputed normals. The benchmark excludes sampling, normal generation, disk I/O, and weight loading. It records median and p95 across the same seeded sample of objects. Use one GPU with the other idle.
- [ ] **Track timing components.** `metrics.json` records `fit_wall_seconds` (cache loading, setup, training, validation and checkpoint I/O through the selected checkpoint's validation) and `training_seconds` (summed training loops). Add the required preprocessing wall time for from-scratch totals. Read the shared preparation wall time in `manifest.json`, additional DiffusionNet operator time in `diffusion_ops/timing.json`, and frozen Utonia extraction time in `arrays/utonia_<preset>.json`. Use external wall-clock timing around preparation commands if reporting exact process totals including startup and all output writes.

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

Verify CUDA with `python -c "import torch; print(torch.cuda.get_device_name(0))"`. Smoke-test all routes on a separate cache prepared with `--limit-per-class 3 --points 1024 --k 32`, passing `--epochs 1` and distinct output paths to training. Use the same frozen Utonia preset for smoke and benchmark runs. DiffusionNet needs the checkout under `.deps/diffusion-net`, and Utonia downloads weights on first use. Inspect preparation failure counts before launching full runs.

From the repository root with the Python environment activated, create the shared cache with the first command below. It samples and normalizes points from each OFF mesh, stores their normals, builds the point-cloud Laplacian, and caches eigenvalues, coefficients, reconstructions and auxiliary summaries. `manifest.json` records object IDs, labels, official splits, failures and preparation timings. Existing caches are reusable only when their point count, operator, mode budgets and sampling configuration match the experiment. Use a fresh output directory when changing preparation settings or recovering an interrupted build. A smoke cache is prepared with:

```sh
python prepare.py --root data/ModelNet40 --out data/mn40-smoke --points 1024 --k 32 --limit-per-class 3 --workers 4
```

Run Utonia extraction and DiffusionNet operator preparation on that smoke cache too, then use the training commands below with `--cache data/mn40-smoke --epochs 1` and new output names. After those runs pass, build the full cache once. Preparation and operator construction use CPU workers. Pin training or Utonia extraction to a GPU with `CUDA_VISIBLE_DEVICES=0` or `CUDA_VISIBLE_DEVICES=1`.

```sh
# 1. Cache raw points, spectral coefficients, reconstructions and invariant features.
python prepare.py --root data/ModelNet40 --out data/mn40-points --k 16 32 64
# 2. Extra inputs for two baselines.
python utonia_features.py --cache data/mn40-points --device cuda
python diffusion_ops.py --cache data/mn40-points          # DiffusionNet operators
# 3. Train on the shared split. These commands leave the official test set unused.
python train.py --cache data/mn40-points --out runs/pointnet-raw --model pointnet --input raw --no-augment --device cuda
python train.py --cache data/mn40-points --out runs/utonia-linear --model linear --input utonia --device cuda
python train.py --cache data/mn40-points --out runs/diffusionnet --model diffusionnet --input diffusion --device cuda
python train.py --cache data/mn40-points --out runs/mlp-coeff32 --model mlp --input coeff --k 32 --device cuda
python train.py --cache data/mn40-points --out runs/mlp-coeff-dna32 --model mlp --input coeff-dna --k 32 --device cuda
# 4. Recheck a checkpoint on validation and smoke-test both timers.
python evaluate.py --run runs/mlp-coeff-dna32 --cache data/mn40-points --split validation --latency --end-to-end --device cuda
# 5. Once configurations are frozen, evaluate selected checkpoints on the official test split.
python evaluate.py --run runs/pointnet-raw runs/utonia-linear runs/diffusionnet runs/mlp-coeff32 runs/mlp-coeff-dna32 --cache data/mn40-points --latency --end-to-end --device cuda
```

**Laplacians.** ModelNet40 meshes are triangle soups: in a 60-mesh sample, the median mesh had 240 disconnected pieces (maximum 39,472) and 62 to 150k vertices. A mesh Laplacian then has one zero mode per piece. The main cache therefore builds the Sharp-Crane robust Laplacian on the 1,024 sampled surface points (`--laplacian points`). The raw, coefficient and reconstruction inputs then describe exactly the same points. `points-graph` keeps the same neighbors with unit weights (connectivity only, as in Karni-Gotsman). `graph`, `cotan` and `robust` build on the mesh vertices, for clean meshes such as SHREC11.

**Representations** (PLAN.md, section 6): `raw` points (R0), `recon` low-pass reconstruction with k modes (R1), `coeff` k x 3 coefficients (R2), `dna` log eigenvalues and `heat` log heat trace (R3), `hks` pooled heat kernel signature (R4), `energy` band energies (R5), `invariant` = R3+R4+R5 and `all` = R2+R3+R4+R5 (R6), `tokens` one token per mode, `utonia` frozen features. Geometric Laplacians use unit area, so eigenvalues follow `lam_j ~ 4 pi j` for every shape. Heat times and band edges are derived from that, so they are the same for every shape.

**Models** (`models.py`): `mlp` (3 x 256, LayerNorm, dropout 0.2), `linear` probe, `tokens` (spectral token transformer, 4 x 128), `pointnet` (the original shared MLP + max pool), `pointnet2` (SSG), `dgcnn` (k = 20), `transformer` (points as tokens, 6 x 256, 8 heads, SDPA), `ptv3` (PTv3 encoder trained from scratch, xyz features, 2 cm grid, patch 128), `diffusionnet` (reference implementation on the point cloud, xyz input, 4 x 128). Training uses AdamW with warmup and cosine decay. Point inputs get random scaling in [2/3, 3/2] and a shift in [-0.2, 0.2]. The checkpoint with the best validation mean class accuracy is kept.

## Published and pretrained comparisons

Use Point-MAE as a published ModelNet40 classification reference. Record pretraining, input point count, vote protocol, and evaluation differences. A local modern comparison could use frozen Utonia Tiny features, pooled by object with a trained linear head on the same split. Report feature extraction and probe training costs separately and check pretraining data for overlap. The rubric asks for meaningful ablations and a comparison with state-of-the-art or other course methods. It does not name a specific encoder. [Point-MAE paper](https://arxiv.org/abs/2203.06604) · [Utonia repository](https://github.com/Pointcept/Utonia)

For the final submission, put the code in one ZIP and add the command that regenerates each report table and figure to this README. The current run commands generate the underlying metrics and caches. Keep dataset archives and model weights out of the submission.

## Explore SHREC confusions and shapes

`visualize_shrec.py` exports an offline HTML viewer with row-normalized confusion matrices, an A-minus-B difference matrix, a draggable confusion graph and rotatable point-cloud examples. An undirected edge counts mistakes in both directions. One mistake gives the longest, thinnest edge. Larger counts give shorter spring targets and thicker lines. Other springs and nearby nodes can affect the final distance. Drag and release a node to let it settle back into its component. Disconnected components have separate areas within the canvas. Click an edge to see the total mistake count and examples in both directions. The threshold filters by the average of the two class-normalized error rates, and the edge limit keeps the most frequent qualifying pairs. Matrix differences use percentage points.

```sh
# Export completed runs while training continues. CPU inference uses two threads.
python visualize_shrec.py --predict --device cpu --cpu-threads 2
# Later, after model selection, explicitly export held-out test predictions.
python visualize_shrec.py --split test --predict --device cpu --out results/shrec-test-viewer.html
```

The run table shows validation and available test accuracy, change in percentage points, and training and inference timing. Use its A and B buttons to select the runs shown in the comparison. Hover over a metric heading or select it for its definition. Pass `--timing-table runs/shrec-e200-ablation/results-table-test.tex` to include the published preparation and batch-one CPU inference timings. The table shows a dash when a metric is unavailable.

The defaults read `runs/shrec-e200-ablation` and `data/shrec11-ablation-k8`. Set `--runs` and `--cache` for other locations. Only completed runs with `metrics.json` are included. Regenerate the viewer as more runs finish. Open `results/shrec-viewer.html` directly in a browser. It embeds its data and uses no external scripts or network requests. Copy that one file to another computer to explore it offline.

With `--predict`, saved checkpoints are evaluated on cached inputs and every displayed object has a true label and a prediction per run. Selecting an error shows actual misclassified objects. Without that flag, the viewer uses recorded confusion matrices and labels the gallery as class examples. All compared runs must use the same class order and validation split seed. The exporter checks prediction matrices against recorded scores and checks class support against the cache. Use the original cache and checkpoints for each experiment.

The 10/10 SHREC split yields one validation shape per class, so validation graphs are coarse and suited to exploration during training. The held-out split has ten shapes per class and gives the graph more opportunities to show repeated mistakes. Use results across multiple training seeds to check whether confusion patterns persist. Shapes use at most 512 display points; prediction uses the full cached model input. The graph and matrix have PNG export buttons. The generated viewer includes per-run predictions and object identifiers, and is a snapshot of completed runs at export time.

## Explore Laplacian eigenvectors

`visualize_eigenvectors.py` exports an offline HTML grid with one row per object and one column per mode. Each point is colored by its eigenvector value on a diverging scale, or by sign to show nodal domains. Modes start at the first nonconstant eigenvector and use the point-cloud Laplacian, eigensolver and sign convention of `prepare.py`, so column `j` is the basis behind cached coefficient row `j`. Each mode is scaled by its largest magnitude. Rotation is synced across objects by default.

```sh
python visualize_eigenvectors.py --cache data/shrec11-ablation-k8 --modes 8 --per-class 2
python visualize_eigenvectors.py --cache data/mn40-points --classes airplane chair --per-class 3 --split test --out results/mn40-eigenvectors.html
```

Caches do not store eigenvectors, so the exporter recomputes them from `raw.npy`. Mesh-Laplacian caches have no point eigenvectors to match, so the viewer shows the robust point-cloud Laplacian of the same samples and says so in its header. Use `--ids` to choose specific manifest objects.

## Transfer the repository

Still pending before the final submission are workstation validation of all four paths and their timers, measured experiment artifacts, exact figure/table regeneration commands for the final results, and confirmation of Utonia pretraining provenance. This README records the current plan and commands. Dataset files, caches, checkpoints, package versions and completed results must accompany the experiment record separately.

From this directory, `git bundle create spectral-mesh.bundle --all` packages committed history for offline transfer. Copy that bundle to the workstation and run `git clone spectral-mesh.bundle spectral-mesh`. Download datasets and install dependencies on the workstation separately.
