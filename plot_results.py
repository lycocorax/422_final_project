"""Regenerate the accuracy, timing and mode-count figures from published CSVs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

RESULTS = Path(__file__).resolve().parent / "results"
FIGURES = RESULTS / "hypothesis-figures"
DATASETS = ("SHREC11", "ModelNet40")
MODES = (8, 16, 32, 64)
BASELINES = {"linear": "Utonia", "pointnet": "PointNet", "diffusionnet": "DiffusionNet"}
COLORS = ("#694d8b", "#86ad59", "#607bb3", "#54658f")


def table(name):
    with (RESULTS / name).open() as file:
        return list(csv.DictReader(file))


def figure(title, columns):
    fig, axes = plt.subplots(1, columns, figsize=(12, 6), layout="constrained", squeeze=False)
    fig.suptitle(title, fontsize=22, fontweight="bold")
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes[0]


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=240)
    plt.close(fig)


def main():
    rows = table("test-run-summary.csv")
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
    save(fig, "h0-accuracy-vs-utonia")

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
    save(fig, "h1-fit-and-inference")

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
    save(fig, "h4-mode-count")


if __name__ == "__main__":
    main()
