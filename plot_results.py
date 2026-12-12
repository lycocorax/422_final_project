"""Regenerate the hypothesis figures from published CSVs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

RESULTS = Path(__file__).resolve().parent / "results"
FIGURES = RESULTS / "slides_img" / "hypothesis-figures"
DATASETS = ("SHREC11", "ModelNet40")
MODES = (8, 16, 32, 64)
BASELINES = {"linear": "Utonia", "pointnet": "PointNet", "diffusionnet": "DiffusionNet"}
COLORS = ("#694d8b", "#86ad59", "#607bb3", "#54658f")


def table(results, name):
    with (results / name).open() as file:
        return list(csv.DictReader(file))


def figure(title, columns):
    fig, axes = plt.subplots(1, columns, figsize=(12, 6), layout="constrained", squeeze=False)
    fig.suptitle(title, fontsize=22, fontweight="bold")
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes[0]


def save(fig, name, figures):
    fig.savefig(figures / f"{name}.png", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    results = args.results
    figures = FIGURES if results.resolve() == RESULTS.resolve() else results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rows = table(results, "test-run-summary.csv")
    weighted = {
        (r["dataset"], int(r["k"]), r["input"]): r
        for r in rows if r["laplacian"] == "points"
    }
    baselines = {(r["dataset"], r["model"]): r for r in rows if r["model"] in BASELINES}
    best = {
        d: max((r for key, r in weighted.items() if key[0] == d), key=lambda r: float(r["test_accuracy"]))
        for d in DATASETS
    }
    fig, axes = figure("Held-out accuracy by model", 2)
    for dataset, ax in zip(DATASETS, axes, strict=True):
        values = [float(best[dataset]["test_accuracy"])]
        values.extend(float(baselines[dataset, key]["test_accuracy"]) for key in BASELINES)
        bars = ax.bar(["Best MLP", *BASELINES.values()], values, color=COLORS)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=4)
        ax.set(title=dataset, ylim=(0, 1.08), ylabel="Held-out accuracy")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.25)
    save(fig, "h0-accuracy-vs-utonia", figures)

    dataset = "ModelNet40"
    model_rows = [best[dataset], baselines[dataset, "pointnet"]]
    fig, axes = figure("ModelNet40 MLP and PointNet timing", 2)
    for ax, field, title, unit in zip(
        axes, ("fit_seconds", "cpu_inference_p50_ms"),
        ("Training fit", "CPU inference with online preparation"), ("Seconds", "Milliseconds per shape"),
        strict=True,
    ):
        values = [float(r[field]) for r in model_rows]
        bars = ax.barh([f"Best MLP (k = {best[dataset]['k']})", "PointNet"], values,
                       color=[COLORS[0], COLORS[2]])
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.invert_yaxis()
        ax.set(title=title, xlabel=unit, xlim=(0, max(values) * 1.22))
        ax.grid(axis="x", alpha=.25)
    save(fig, "h1-fit-and-inference", figures)

    rotation_name = ("paired-rotation-modelnet40.csv" if results.resolve() == RESULTS.resolve()
                     else "paired-rotation-modelnet40-validation.csv")
    rotation = table(results, rotation_name)
    fig, (ax,) = figure("ModelNet40 accuracy before and after rotation", 1)
    for i, row in enumerate(rotation):
        offset = (i - 1) * .23
        values = [float(row[key]) for key in ("original_accuracy", "rotated_accuracy")]
        bars = ax.bar([offset, 1 + offset], values, width=.21,
                      label=row["configuration"], color=COLORS[i])
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=4)
    ax.set(xticks=[0, 1], xticklabels=["Original orientation", "Rigid rotation"],
           ylabel="Accuracy on the paired validation subset", ylim=(0, 1.08),
           xlabel=f"{rotation[0]['shapes']} ModelNet40 validation shapes, one seeded rotation per shape")
    ax.legend(frameon=False, ncols=3, loc="upper center")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=.25)
    save(fig, "h2-paired-rotation", figures)

    comparison = table(results, "laplacian-ablation-comparison.csv")
    feature_names = {"coeff": "Coeff.", "dna": "DNA", "heat": "Heat", "hks": "HKS"}
    fig, axes = figure("Original paired Laplacian control at k = 8", 2)
    for dataset, ax in zip(DATASETS, axes, strict=True):
        paired = sorted((r for r in comparison if r["dataset"] == dataset),
                        key=lambda r: (r["input"].count("-"), r["input"]))
        labels = [" + ".join(feature_names[g] for g in r["input"].split("-")) for r in paired]
        for kind, offset, color in (("weighted", -.18, COLORS[0]), ("unweighted", .18, "#b86f55")):
            ax.barh([i + offset for i in range(len(paired))],
                    [float(r[f"{kind}_test_accuracy"]) for r in paired], height=.32,
                    color=color, label=kind.title())
        ax.set(title=dataset, xlabel="Held-out accuracy", xlim=(0, 1),
               yticks=range(len(labels)), yticklabels=labels)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", alpha=.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="outside lower center", ncols=2)
    save(fig, "h3-paired-laplacian", figures)

    fig, (ax,) = figure("Held-out accuracy across spectral mode counts", 1)
    curves = [
        ("SHREC11", "dna-heat-hks", "DNA + heat + HKS", "-"),
        ("ModelNet40", "dna-heat-hks", "DNA + heat + HKS", "-"),
        ("ModelNet40", "coeff-dna", "Coefficients + DNA", "--"),
    ]
    for i, (dataset, feature, label, style) in enumerate(curves):
        score = [float(weighted[dataset, k, feature]["test_accuracy"]) for k in MODES]
        ax.plot(range(len(MODES)), score, style, marker="o", linewidth=2.5,
                color=COLORS[i], label=f"{dataset} · {label}")
    ax.set(xlabel="Retained positive modes (k)", ylabel="Held-out accuracy", ylim=(.50, 1.02),
           xticks=range(len(MODES)), xticklabels=MODES)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    save(fig, "h4-mode-count", figures)


if __name__ == "__main__":
    main()
