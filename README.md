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

## Reproduction

Install `requirements.txt` in an environment with working PyTorch CUDA for training. Put the OFF meshes under `data/ModelNet40/<class>/{train,test}` and `data/shrec11/<class>/{train,test}`. Use `organize_shrec.py` to create the SHREC11 class layout and fixed seed-zero split from its raw meshes and category labels. For DiffusionNet, clone `https://github.com/nmwsharp/diffusion-net` into `.deps/diffusion-net`. Utonia requires pretrained weights.

```sh
python run_shrec.py --prepare --evaluate
python prepare.py --root data/ModelNet40 --out data/mn40-ablation-k8 --points 1024 --k 8 --workers 4
python run_modelnet_ablation.py
```

The ModelNet40 runner reuses existing PointNet, Utonia and DiffusionNet checkpoints and their cache under `runs/e200-*` and `data/mn40-points`. Use `--help` for runner options. The graph comparison expects dedicated `data/shrec11-graph-k8` and `data/mn40-graph-k8` caches built with `prepare.py --points 1024 --k 8 --laplacian points-graph`, then runs with `python run_graph_ablation.py shrec11 modelnet40`. The earlier runners can also train extra descriptor variants that are excluded from the current published figures.

After preparing the base caches, use the mode sweep runner for each dataset:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for dataset in shrec11 modelnet40; do
    python run_mode_ablation.py prepare "$dataset" --k 8 16 32 64
    python run_mode_ablation.py train "$dataset" --k 8 16 32 64
    python run_mode_ablation.py time-prep "$dataset" --k 8 16 32 64
    python run_mode_ablation.py time-inference "$dataset" --k 8 16 32 64
    python run_mode_ablation.py export "$dataset" --k 8 16 32 64
done
```

The export stage updates the checked-in test HTMLs in place, reusing the point previews and compatible baseline results. Run `python plot_results.py` to regenerate the five hypothesis figures from the published CSVs. Compile the report with `pdflatex spectral_embeddings_report.tex` twice to resolve cross-references.

To export a separate eigenvector viewer:

```sh
python visualize_eigenvectors.py --cache data/shrec11-ablation-k8 --classes glasses horse --split test
```

Each column is a positive eigenmode scaled by its maximum absolute value. Use `--ids` to select exact mesh files and `--laplacian points-graph` to inspect the unweighted operator.

Datasets, numerical caches, training environments and checkpoints are stored locally outside Git.
