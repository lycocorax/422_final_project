"""Collect run metrics into results/summary.md and figures (PLAN.md, section 9)."""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

RUNS, OUT = Path("runs"), Path("results")
NAME = re.compile(r"^(?P<cache>.+?)-(?P<model>mlp|linear|tokens|pointnet2|pointnet|dgcnn|transformer|ptv3|diffusionnet)"
                  r"-(?P<input>[a-z]+)(?:-k(?P<k>\d+))?(?:-f(?P<f>[\d.]+))?-s(?P<seed>\d+)$")


def load_runs():
    rows = []
    for path in sorted(RUNS.glob("*/metrics.json")):
        m = NAME.match(path.parent.name)
        if not m:
            continue
        r = json.loads(path.read_text())
        test = r.get("test", {})
        rows.append({
            "run": path.parent.name, "cache": m["cache"], "model": m["model"], "input": m["input"],
            "k": int(m["k"]) if m["k"] else None, "fraction": float(m["f"]) if m["f"] else 1.0,
            "seed": int(m["seed"]), "acc": test.get("accuracy"), "macc": test.get("mean_class_accuracy"),
            "val_macc": r["validation"]["mean_class_accuracy"], "params": r["parameters"],
            "inputs": r["float_inputs"], "train_s": r["training_seconds"], "epochs": r["config"]["epochs"],
            "best_epoch": r["best_epoch"], "per_class": test.get("per_class_accuracy"),
        })
    return pd.DataFrame(rows)


def label(row):
    k = f" k={int(row.k)}" if pd.notna(row.k) else ""
    return f"{row.model}:{row.input}{k}"


def summarize(df, keys):
    g = df.groupby(keys, dropna=False)
    out = g.agg(acc=("acc", "mean"), acc_sd=("acc", "std"), macc=("macc", "mean"), seeds=("seed", "nunique"),
                params=("params", "first"), inputs=("inputs", "first"), train_s=("train_s", "mean"),
                epochs=("epochs", "first")).reset_index()
    return out


def fmt(t):
    t = t.copy()
    for c in ("acc", "macc"):
        t[c] = (100 * t[c]).round(2)
    t["acc_sd"] = (100 * t["acc_sd"]).round(2)
    t["train_s"] = t["train_s"].round(0)
    return t.to_markdown(index=False)


def geometry_table(cache):
    """Per-object shape properties from the cached raw points (test split)."""
    manifest = json.loads((cache / "manifest.json").read_text())
    raw = np.load(cache / "arrays" / "raw.npy", mmap_mode="r")
    rows = []
    for r in manifest["records"]:
        if r["split"] != "test":
            continue
        p = np.array(raw[r["index"]], dtype=np.float64)
        p = p - p.mean(0)
        evals, evecs = np.linalg.eigh(np.cov(p.T))
        s = np.sqrt(np.maximum(evals[::-1], 1e-12))  # principal extents, largest first
        q = p @ evecs[:, ::-1]
        # Mirror symmetry: mean distance from each point to the nearest point of its mirror
        # image across the best principal plane, relative to the largest extent.
        from scipy.spatial import cKDTree
        tree = cKDTree(q)
        sym = min(tree.query(q * np.where(np.arange(3) == a, -1, 1))[0].mean() for a in range(3)) / s[0]
        rows.append({"label": r["label"], "elongation": s[0] / s[1], "flatness": s[1] / s[2],
                     "asymmetry": sym, "vertices": r["vertices"]})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    df = load_runs()
    if df.empty:
        print("no runs")
        return
    df["label"] = df.apply(label, axis=1)
    md = ["# Results\n", f"{len(df)} runs. Accuracy is overall test accuracy (%), mean over seeds; "
          "macc is mean per-class accuracy. train_s is summed training-loop time on this machine.\n"]

    main_df = df[(df.cache == "mn40-points") & (df.fraction == 1.0) & (df.k.isna() | (df.k == 32))]
    md += ["## E1 main comparison (ModelNet40, k = 32)\n", fmt(summarize(main_df, ["model", "input", "k"])
                                                             .sort_values("acc", ascending=False)), "\n"]

    sweep = df[(df.cache == "mn40-points") & (df.fraction == 1.0) & df.k.notna()]
    if sweep.k.nunique() > 1:
        t = summarize(sweep, ["model", "input", "k"])
        md += ["## E2 k sweep\n", fmt(t), "\n"]
        manifest = json.loads(Path("data/mn40-points/manifest.json").read_text())
        rmse = {int(k): np.mean([r["reconstruction_rmse"][k] for r in manifest["records"]])
                for k in manifest["records"][0]["reconstruction_rmse"]}
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for (m, i), g in t.groupby(["model", "input"]):
            ax[0].errorbar(g.k, 100 * g.acc, yerr=100 * g.acc_sd.fillna(0), marker="o", label=f"{m}:{i}", capsize=2)
        ax[0].set(xscale="log", xlabel="k (modes)", ylabel="test accuracy (%)", title="Accuracy vs k")
        ax[0].set_xticks(sorted(t.k.unique()), [str(int(k)) for k in sorted(t.k.unique())])
        ax[0].legend(fontsize=7)
        ax[1].plot(list(rmse), list(rmse.values()), marker="o")
        ax[1].set(xscale="log", xlabel="k (modes)", ylabel="RMSE (unit-sphere units)", title="Reconstruction error")
        fig.tight_layout()
        fig.savefig(OUT / "e2_k_sweep.png", dpi=150)
        md.append("![k sweep](e2_k_sweep.png)\n")

    e3 = df[(df.cache == "mn40-points") & (df.model == "mlp") & (df.fraction == 1.0) & (df.k == 32)]
    md += ["## E3 feature ablation (MLP, k = 32)\n", fmt(summarize(e3, ["input"]).sort_values("acc")), "\n"]

    e4 = df[df.cache.isin(["mn40-points", "mn40-points-graph", "shrec11-cotan", "shrec11-graph", "shrec11-points"])
            & (df.fraction == 1.0) & (df.k.isna() | df.k.isin([16, 32]))]
    md += ["## E4 Laplacian ablation and SHREC11\n", fmt(summarize(e4, ["cache", "model", "input", "k"])), "\n"]

    e5 = df[(df.cache == "mn40-points") & (df.k.isna() | (df.k == 32))]
    e5 = e5[e5.groupby("label").fraction.transform("nunique") > 1]
    if not e5.empty:
        t = summarize(e5, ["model", "input", "fraction"])
        md += ["## E5 data efficiency\n", fmt(t), "\n"]
        fig, ax = plt.subplots(figsize=(6, 4))
        for (m, i), g in t.groupby(["model", "input"]):
            ax.errorbar(g.fraction, 100 * g.acc, yerr=100 * g.acc_sd.fillna(0), marker="o", label=f"{m}:{i}", capsize=2)
        ax.set(xscale="log", xlabel="fraction of training set", ylabel="test accuracy (%)", title="Data efficiency")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(OUT / "e5_data_efficiency.png", dpi=150)
        md.append("![data efficiency](e5_data_efficiency.png)\n")

    evals = []
    for path in RUNS.glob("*/eval-mn40-test-*.json"):
        r = json.loads(path.read_text())
        evals.append({"run": path.parent.name, "perturbation": path.stem.replace("eval-mn40-test-", ""),
                      "acc": r["test"]["accuracy"]})
    if evals:
        ev = pd.DataFrame(evals).pivot(index="run", columns="perturbation", values="acc")
        clean = df.set_index("run").acc
        ev.insert(0, "clean", clean.reindex(ev.index))
        md += ["## E6 robustness (test accuracy %, models trained on clean aligned data, seed 42)\n",
               (100 * ev).round(1).to_markdown(), "\n"]

    # E7: which classes gain from the spectral representation.
    spec = main_df[(main_df.model == "mlp") & (main_df.input == "all")]
    raw = main_df[(main_df.model == "pointnet") & (main_df.input == "raw")]
    if len(spec) and len(raw):
        geo = geometry_table(Path("data/mn40-points"))
        manifest = json.loads(Path("data/mn40-points/manifest.json").read_text())
        per = pd.DataFrame({"class": manifest["classes"],
                            "spectral": np.nanmean(np.stack(spec.per_class.to_list()), 0),
                            "raw": np.nanmean(np.stack(raw.per_class.to_list()), 0)})
        per["gain"] = per.spectral - per.raw
        props = geo.groupby("label")[["elongation", "flatness", "asymmetry"]].median()
        per = per.join(props, how="left")
        lines = []
        for c in ("elongation", "flatness", "asymmetry"):
            rho, p = spearmanr(per[c], per.gain)
            lines.append(f"| {c} | {rho:+.2f} | {p:.3f} |")
        md += ["## E7 per-class gain of mlp:all over pointnet:raw vs class geometry\n",
               "Spearman correlation over the 40 classes between the class median property and the "
               "accuracy gain.\n", "| property | rho | p |", "|---|---|---|", *lines, "",
               per.sort_values("gain").round(3).to_markdown(index=False), "\n"]
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
        for a, c in zip(ax, ("elongation", "flatness", "asymmetry"), strict=True):
            a.scatter(per[c], 100 * per.gain, s=12)
            for _, r in per.iterrows():
                a.annotate(r["class"], (r[c], 100 * r.gain), fontsize=5)
            a.set(xlabel=f"class median {c}", ylabel="accuracy gain (points)")
        fig.tight_layout()
        fig.savefig(OUT / "e7_class_geometry.png", dpi=150)
        md.append("![class geometry](e7_class_geometry.png)\n")

    # E8: cost accounting.
    cost_path = Path("data/mn40-cost/manifest.json")
    lat = []
    for path in RUNS.glob("*/eval-mn40-points.json"):
        r = json.loads(path.read_text())
        if "latency" in r:
            lat.append({"run": path.parent.name, "ms_per_object_b1": 1e3 * r["latency"]["forward_seconds_batch1"],
                        "ms_per_object_b32": 1e3 * r["latency"]["forward_seconds_batch32"]})
    md.append("## E8 cost\n")
    if cost_path.exists():
        cm = json.loads(cost_path.read_text())
        rec = pd.DataFrame(cm["records"])
        md += ["Single-process preprocessing per mesh (median, ms; 200 test meshes):\n",
               f"| load mesh | sample 1024 points | spectral (Laplacian, 129 eigenpairs, features, recon) |\n"
               f"|---|---|---|\n| {1e3 * rec.load_seconds.median():.1f} | {1e3 * rec.sample_seconds.median():.1f} "
               f"| {1e3 * rec.spectral_seconds.median():.1f} |\n"]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.scatter(rec.vertices, 1e3 * rec.load_seconds, s=6, label="load mesh")
        ax.scatter(rec.vertices, 1e3 * rec.spectral_seconds, s=6, label="spectral")
        ax.set(xscale="log", yscale="log", xlabel="mesh vertices", ylabel="ms per mesh")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "e8_preprocess.png", dpi=150)
        md.append("![preprocessing](e8_preprocess.png)\n")
    if lat:
        lt = pd.DataFrame(lat).merge(df[["run", "params", "train_s", "acc"]], on="run")
        md += ["Inference (forward only, MPS) and training cost:\n", lt.round(3).to_markdown(index=False), "\n"]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(lt.train_s / 60, 100 * lt.acc)
        for _, r in lt.iterrows():
            ax.annotate(r.run.replace("mn40-points-", "").replace("-s42", ""), (r.train_s / 60, 100 * r.acc), fontsize=6)
        ax.set(xscale="log", xlabel="training time (min)", ylabel="test accuracy (%)", title="Accuracy vs training cost")
        fig.tight_layout()
        fig.savefig(OUT / "e8_pareto.png", dpi=150)
        md.append("![pareto](e8_pareto.png)\n")
    (OUT / "summary.md").write_text("\n".join(md))
    df.drop(columns=["per_class"]).to_csv(OUT / "runs.csv", index=False)
    print(f"wrote {OUT / 'summary.md'} ({len(df)} runs)")


if __name__ == "__main__":
    main()
