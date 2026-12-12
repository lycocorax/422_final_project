# Spectral shape classification

This project compares compact Laplacian descriptors with PointNet, DiffusionNet and a frozen Utonia encoder with a linear head on SHREC11 and ModelNet40.

## Results and viewers

Open the standalone [SHREC11 test viewer](results/shrec-test-viewer.html) or [ModelNet40 test viewer](results/modelnet40-test-viewer.html) locally in a browser. The mode selector filters weighted MLP runs at k = 8, 16, 32 and 64. The three references are available at every setting. The unweighted operator control is available at k = 8. The view includes 768 display points per object, test confusion matrices, and timing and input-size definitions. SHREC11 includes per-shape predictions. ModelNet40 shows class examples with recorded confusion matrices.

- [Current test-run summary](results/test-run-summary.csv) contains all 156 displayed runs, including GPU fit and CPU inference timing.
- [Paired Laplacian comparison](results/laplacian-ablation-comparison.csv) records the original matched eight-mode operator control. Its weighted caches were solved at eight modes. The later sweep solves at 64 before truncation.
- [Independent mesh preprocessing benchmark](results/preprocessing-benchmark.csv) measures 120 meshes per dataset for the reported configurations.
- [Research report](spectral_embeddings_report.tex), [result figures](results/slides_img/hypothesis-figures), [sample shapes](results/slides_img/pointcloud-vis), and [eigenvector slides](results/slides_img/eigenvector-vis).
- [ModelNet40 paired rotation diagnostic](results/paired-rotation-modelnet40.csv) evaluates the current checkpoints on a fixed 300-shape validation subset. Its accuracies use that subset.

| Dataset | Best weighted spectral MLP | Held-out accuracy | Frozen Utonia |
|---|---|---:|---:|
| SHREC11 | DNA + heat + HKS, k = 64 | 92.00% | 96.33% |
| ModelNet40 | Coefficients + DNA + HKS, k = 16 | 75.24% | 89.47% |

## Experiment design

Each mesh is normalized and sampled at 1,024 points. SHREC11 uses 270 training, 30 validation and 300 test shapes. ModelNet40 uses 8,858 training, 985 validation and 2,468 test shapes. The MLP grid uses every nonempty combination of coefficients, Shape-DNA, heat trace and pooled HKS. Training uses 200 epochs, training and validation split seed 42, and no augmentation. Checkpoint selection uses validation mean class accuracy.

The weighted sweep computes one 64-mode eigensolve per shape and uses the requested prefix for each descriptor. The unweighted control uses the same neighbor connectivity with binary weights and identity mass. DiffusionNet uses a separate 128-mode basis plus gradient operators. Utonia's reported input size is the pooled embedding passed to its linear head.

CPU inference is batch one and starts from sampled XYZ, with precomputed normals for Utonia. Weighted-sweep training preparation starts from sampled XYZ and includes the shared eigensolve and all descriptor groups. The prep duration is shared across all four mode counts and should be counted once per dataset. Older reference and graph rows use their original cache preparation measurements. PointNet's full-dataset sampling-only wall time was unmeasured, so its training prep and prep-plus-fit are blank.

## Reproduce E0–E3 from a fresh clone

The checked-in [results folder](results) contains the published viewers, tables, figures and [data provenance](results/provenance). It includes the exact train, validation and test mesh IDs, preprocessing sample IDs, source archive checksums, and Utonia weight metadata. The viewers embed sampled preview points. The source meshes, feature caches and checkpoints are separate so the clone stays small and source data can be obtained under the original terms.

Use Python 3.12 and a virtual environment. Install PyTorch with CUDA support for your workstation, then install the listed dependencies and check out DiffusionNet at the revision used for the experiments.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/nmwsharp/diffusion-net .deps/diffusion-net
git -C .deps/diffusion-net checkout b1019b049597711d10259ce28250f7dfc4335a2b
```

Get the original OFF files from [Princeton ModelNet40](https://modelnet.cs.princeton.edu/download.html) and the [NIST SHREC11 archive](https://catalog.data.gov/dataset/shrec11-track-shape-retrieval-on-non-rigid-3d-watertight-meshes). Extract ModelNet40 to `data/ModelNet40/<class>/{train,test}`. The SHREC archive contains two mesh ZIPs. Use `NonRigid/SHREC11_test_database_new.zip` and the `test.cla` classification file in `NonRigid/For_evaluation.zip`. The archive's `NonRigid/data.html` supplies the public password for the mesh ZIP. Then organize the files into the seed-zero 10/10 source split used here:

```sh
python organize_shrec.py --raw /path/to/extracted-off-files --categories /path/to/test.cla --out data/shrec11
```

Prepare, train, evaluate, and export both datasets with one command. The first Utonia run downloads the pinned pretrained weight revision. The default run uses CUDA; `--device cpu` can be used for small checks. Outputs include the two test viewers, summaries, rotation and operator-control CSVs, checkpoints and their numerical caches. Everything created by a rerun goes under the chosen output directory. Use a different `--out` for an independent rerun, or reuse the same directory to resume completed work.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python run_experiments.py --experiments E0 E1 E2 E3 --out runs/my-reproduction
```

| Experiment | What the command runs |
|---|---|
| E0 · H0/H1 | Trains PointNet, DiffusionNet, frozen Utonia with a linear head, and the weighted \(k=8\) DNA + heat trace + HKS MLP. Saves validation and test scores, fit timing, available prep costs, and batch-one CPU inference timing. E3 supplies the broader MLP grid used to choose the best MLP for the published comparisons. |
| E1 · H2 | Evaluates the E0 checkpoints on the original and paired-rotated test objects on both datasets. The rotation preserves point identities, rotates normals, and rebuilds model-specific inputs. A separate command below reproduces the published fixed ModelNet40 validation subset. |
| E2 · H3 | Trains all 15 feature combinations at \(k=8\) with the robust cotangent-weighted point operator and with the unweighted graph on the same neighbors. Both solve natively at eight modes. |
| E3 · H4 | Trains all 15 weighted MLP feature combinations at \(k=8,16,32,64\) from a shared 64-mode solve. When both E2 and E3 are selected, the viewer displays the E3 weighted \(k=8\) entries and the E2 unweighted entries. The E2 CSV preserves the native-eight-mode paired comparison. |

Use `--datasets`, `--models`, or `--features` to work on a subset. For example, this runs a small two-dataset workflow across all four stages. It is a wiring check, and its accuracies use truncated input data.

```sh
python run_experiments.py --out runs/smoke --device cpu --epochs 1 --limit-per-class 2 \
  --models pointnet mlp --features dna-heat-hks --skip-timing
```

Add `--predict` to include per-object predictions in the galleries. Without that flag the views use saved confusion matrices. Open `runs/my-reproduction/shrec11-test-viewer.html` or `runs/my-reproduction/modelnet40-test-viewer.html` locally. Source data can be elsewhere by passing `--shrec-root` and `--modelnet-root`.

### Run your own evaluations

Use any checkpoint directory with its matching cache. Drop `--end-to-end` to evaluate accuracy alone, or use `--split validation` to evaluate the validation split.

```sh
root=runs/my-reproduction
python evaluate.py --run "$root/shrec11/E3/mlp-dna-heat-hks-k64" \
  --cache "$root/shrec11/caches/mode-sweep/cache-k64" --split test \
  --device cpu --cpu-threads 1 --end-to-end --inference-samples 30 --name my-eval
```

To build a separate viewer for your own set of runs, pass the checkpoint tree and the gallery cache explicitly. With `--additional-runs`, each checkpoint is evaluated against the cache recorded in its configuration and the exporter checks that the row identities match.

```sh
python visualize_shrec.py --runs "$root/shrec11/E3" \
  --additional-runs "$root/shrec11/E2/graph" --cache "$root/shrec11/caches/weighted-k8" \
  --out "$root/shrec11-mlp-viewer.html"
```

Run the published H2 protocol using the three ModelNet40 checkpoints below. This samples the same 300 validation objects and tests the same seeded rigid rotations used for the published figure.

```sh
root=runs/my-reproduction/modelnet40
python evaluate_rotation.py --run "$root/E0/pointnet-raw" "$root/E3/mlp-coeff-dna-hks-k16" \
  "$root/E3/mlp-dna-heat-hks-k64" --out runs/my-reproduction/paired-rotation-modelnet40-validation.csv
```

The independent H1 mesh preparation benchmark is available separately:

```sh
python benchmark_preprocessing.py --out runs/my-reproduction/preprocessing \
  --dataset shrec11 data/shrec11 runs/my-reproduction/shrec11/caches/weighted-k8 \
  --dataset modelnet40 data/ModelNet40 runs/my-reproduction/modelnet40/caches/weighted-k8
```

Run `python plot_results.py` to regenerate the five published hypothesis figures. After a full rerun with CPU timing and the paired validation diagnostic, add `--results runs/my-reproduction` to generate the figures from your own rerun. Compile the report with two passes of `pdflatex spectral_embeddings_report.tex`.

### Viewer templates

The two root-level HTML files were templates. They now live under `templates/`, where the exporters load them and embed run and shape data. Open the generated HTMLs instead. To create an eigenvector viewer from an E0 cache:

```sh
python visualize_eigenvectors.py --cache runs/my-reproduction/shrec11/caches/weighted-k8 \
  --classes glasses horse --split test --out runs/my-reproduction/shrec11-eigenvectors.html
```
