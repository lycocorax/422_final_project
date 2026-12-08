# Point-cloud classification with spectral encoders

## Todo
- try using spectral energy signatures? as well as concat basis + coefficients?
- binary classification (e.g. rough vs jagged) using transformer on experiemental version ( basis + coefficients (flatten & concat) ) vs baseline, which is transformer on raw data (3 * number of points)
- try using modelnet or transformer
- compare using k = large and small
- compare training wall time & classification success rate



Can a small set of mesh Laplacian coefficients retain enough geometry for classification while lowering the input size or training cost?
Given a point cloud of one object, predict its class. We want to measure which shape cues survive Laplacian-based processing and whether spectral models offer a useful trade-off between classification accuracy, model size, and training time.

## Repository status

Snapshot from the locally recorded Git refs on Dec. 8, 2026. The remote could not be queried from this workspace.

| Ref | State |
| --- | --- |
| `main` (`3b94f3a`) | Local checkout. `prepare.py` builds a paired ModelNet40 cache from meshes. `train.py` supports raw points and low-pass reconstructions with a PointNet-style classifier, plus a coefficient MLP. |
| `origin/main` (`69e879e`) | Three commits ahead of local `main`. The net change is preliminary TODOs and device wording in the README. |
| `origin/spectral-experiments` (`1de57ce`) | One commit ahead of recorded `origin/main`. Adds point-cloud Laplacians, spectral inputs, more models, evaluation and experiment scripts, operator tests, and draft `PLAN.md` and `REPORT.md`. Use this as the starting point for implementation. |

The experimental branch's report records a full ModelNet40 cache and preliminary single-seed runs. For example, PointNet-style accuracy was 83.5% on raw XYZ and 83.1% on 32-mode reconstructions. These runs motivate the reconstruction control below. The report also records MPS timings and larger sweeps still pending. The caches and runs live outside Git and need to be recovered or rebuilt.

## Target models

All four pipelines take the same fixed-size normalized XYZ point cloud and produce class logits and a predicted label. Use ModelNet40's OFF meshes as a source of sampled points, with no mesh connectivity at model input time. Build Laplacians from those same sampled points using the experimental branch's robust point-cloud operator.

| Model | Input to the network | Implementation status on `spectral-experiments` |
| --- | --- | --- |
| Raw MLP | Flattened XYZ, length `3N` | Reuse the MLP, add raw XYZ to its allowed input routes, and verify training and evaluation. |
| PointNet | `N × 3` XYZ | Reuse the existing PointNet-style shared MLP and max pooling. |
| Diffusion Transformer | Per-point features with learned spectral heat diffusion | Proposed classification model. Reuse the spectral operators and attention block. Apply learned diffusion to point features, then self-attention and permutation-invariant pooling. Verify an otherwise identical diffusion-off model. |
| Eigenpair MLP | `[eigenvalues, flatten(eigenvectors)]`, length `k + Nk` | Reuse the MLP and eigensolver. Add an input adapter and cache the first `k` positive eigenvectors aligned to the XYZ rows, with the associated eigenvalues and a documented padding rule. Check reuse of the existing DiffusionNet operator cache where the operator, ordering, and precision agree. |

The experimental branch already has a spectral-token transformer over eigenvalues, XYZ projection coefficients and energy, plus separate DiffusionNet and raw-point transformer models. The proposed Diffusion Transformer combines learned diffusion with attention. The eigenpair MLP consumes eigenvectors directly, while the existing coefficient MLP uses their projections of XYZ. At `N = 1024` and `k = 32`, eigenpairs have 32,800 input values versus 3,072 for raw XYZ. Measure actual model size and costs before making compactness claims.

## Implementation checklist

- [ ] Bring the experimental branch's pipeline and this plan into the working branch. Locate the existing caches and run artifacts, then reproduce a small end-to-end run.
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

## Running the local scaffold

The commands below apply to the current local `main` scaffold. In these commands, `--model raw` selects the PointNet-style baseline. The experimental branch uses separate `--model` and `--input` arguments.

## Dataset

Use **ModelNet40** for both the smoke run and main benchmark. Download the original `ModelNet40.zip` OFF archive and extract it under `data/`. Keep its official train/test folders. [Princeton ModelNet downloads](https://modelnet.cs.princeton.edu/download.html)

The expected layout is `data/ModelNet40/<category>/{train,test}/*.off`. The original meshes let us derive both representations from the same object. Using a point-only ModelNet package or ScanObjectNN for spectral inputs would require constructing a new point graph or reconstructing a surface. [PointNet data format](https://github.com/charlesq34/pointnet#usage) · [ScanObjectNN](https://hkust-vgd.github.io/scanobjectnn/)

## Install on the workstation

Use Python 3.11 or 3.12 in a virtual environment. Check the NVIDIA driver with `nvidia-smi` and use the PyTorch selector to choose a compatible CUDA build for Linux. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```sh
python -m venv .venv
source .venv/bin/activate
# Run the CUDA PyTorch install command from the selector here.
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Run with `--device cuda` to catch configuration issues early. Use batch size 32 initially. The smoke run uses three objects per category per official split to exercise the pipeline. Its accuracy has no benchmark interpretation.

```sh
python prepare.py --root data/ModelNet40 --out data/modelnet40-smoke --limit-per-class 3 --points 128 --k 16 32
python train.py --cache data/modelnet40-smoke --out runs/smoke-raw --model raw --epochs 1 --device cuda
python train.py --cache data/modelnet40-smoke --out runs/smoke-coeff --model coeff --k 32 --epochs 1 --device cuda
python train.py --cache data/modelnet40-smoke --out runs/smoke-recon --model recon --k 32 --epochs 1 --device cuda
```

## Run the benchmark

```sh
python prepare.py --root data/ModelNet40 --out data/modelnet40-paired
python train.py --cache data/modelnet40-paired --out runs/raw1024-s42 --model raw --device cuda
python train.py --cache data/modelnet40-paired --out runs/raw32-s42 --model raw --points 32 --device cuda
python train.py --cache data/modelnet40-paired --out runs/coeff32-s42 --model coeff --k 32 --device cuda
python train.py --cache data/modelnet40-paired --out runs/recon32-s42 --model recon --k 32 --device cuda
```

| Run | Classifier input | What it measures |
| --- | --- | --- |
| `raw` | 1,024 XYZ points | Full-input PointNet-style reference |
| `raw --points 32` | 32 XYZ points | Same 96 scalar inputs as the 32-mode coefficients |
| `coeff --k 32` | 32 ordered XYZ coefficient triples | Direct classification with a two-hidden-layer MLP |
| `recon --k 32` | 1,024 sampled XYZ points on a 32-mode reconstruction | Geometry loss at a fixed point count with the same classifier as `raw` |

Run the validation sweep at `k = 16, 32, 64, 128`. Compare full raw, size-matched raw, coefficients and reconstruction. Fix the validation split and vary the training seed, for example 42, 43 and 44. Select configurations on validation, then rerun them with `--test` and fresh output directories. Run directories contain weights and JSON metrics. Set the acceptable accuracy gap before viewing test results. [PointNet architecture reference](https://arxiv.org/abs/1612.00593)

The manifest logs preparation wall time, per-mesh raw and spectral time, failures, topology statistics, and paired surface RMSE. Training metrics include input float count, parameter count, summed training-loop time including host-to-device transfers, per-class accuracy, and confusion matrices. Validation and checkpoint I/O are outside the training timer. Compare timings on the same workstation and include spectral preprocessing for any end-to-end cost claim. Inspect the failure list and class counts before using `--allow-skipped`; that flag limits conclusions to the successfully processed subset. A partial cache from an interrupted preparation needs a fresh output directory.

## Spectral representation

The pipeline removes degenerate faces, welds exact duplicate vertices, centers and scales the geometry, and constructs the unweighted graph Laplacian **L = D − A** from triangular edges. It computes the lowest positive modes and projects XYZ onto the basis. Each coefficient vector is divided by the square root of the mesh's vertex count. The sign convention makes the largest-magnitude coordinate projection positive. Eigenvalue ties and topology changes can still alter or rotate the basis, and very small meshes use zero padding to reach the requested input size. [Karni and Gotsman, Spectral Compression of Mesh Geometry](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Karni00.pdf)

For the course connection, use orthogonal projection and the relationship between SVD and eigendecomposition for a symmetric positive semidefinite matrix. Show that `xᵀLx = Σ_(i,j)∈E (x_i − x_j)²`. This identity explains why low-eigenvalue modes vary slowly across edges and why truncation can remove fine shape details.

Each connected component has a constant mode. Reconstruction restores its mean position and uses the original mesh topology and the same sampled faces and barycentric weights as the raw branch. The coefficient MLP sees only the positive-mode coefficients. A reconstruction-versus-raw comparison measures the effect of low-pass filtering given topology and component offsets. The reconstruction point count and the coefficient float count measure classifier inputs. For a follow-up, test tessellation sensitivity by changing triangulation before recomputing the spectral inputs. If coefficients are unstable, consider the reconstruction branch or aggregated energy across groups of nearly equal eigenvalues.

## Published and pretrained comparisons

Use Point-MAE as a published ModelNet40 classification reference. Record pretraining, input point count, vote protocol, and evaluation differences. A local modern comparison could use frozen Utonia Tiny features, pooled by object with a trained linear head on the same split. Report feature extraction and probe training costs separately and check pretraining data for overlap. The rubric asks for meaningful ablations and a comparison with state-of-the-art or other course methods. It does not name a specific encoder. [Point-MAE paper](https://arxiv.org/abs/2203.06604) · [Utonia repository](https://github.com/Pointcept/Utonia)

For the final submission, put the code in one ZIP and add the command that regenerates each report table and figure to this README. The current run commands generate the underlying metrics and caches. Keep dataset archives and model weights out of the submission.

## Transfer the repository

From this directory, `git bundle create spectral-mesh.bundle --all` packages committed history for offline transfer. Copy that bundle to the workstation and run `git clone spectral-mesh.bundle spectral-mesh`. Download datasets and install dependencies on the workstation separately.
