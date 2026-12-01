# Spectral mesh classification

## Todo
- try using spectral energy signatures? as well as concat basis + coefficients?
- binary classification (e.g. rough vs jagged) using transformer on experiemental version ( basis + coefficients (flatten & concat) ) vs baseline, which is transformer on raw data (3 * number of points)
- try using modelnet or transformer
- compare using k = large and small
- compare training wall time & classification success rate



Can a small set of mesh Laplacian coefficients retain enough geometry for classification while lowering the input size or training cost?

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

Run with `--device cuda` on the RTX 3070 to catch configuration issues early. Use batch size 32 initially. The smoke run uses three objects per category per official split to exercise the pipeline. Its accuracy has no benchmark interpretation.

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
