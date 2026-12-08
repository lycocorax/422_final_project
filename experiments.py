"""Run the experiment grid of PLAN.md, section 9 (E1-E8), resumably.

Each job is one command. A training job is skipped when its run directory already
has metrics.json; an evaluation job when its eval file exists. Use --only to pick
experiments and --dry-run to print the commands.

    python experiments.py --only E1 E3 --dry-run
"""

import argparse
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
MN = Path("data/mn40-points")
MN_GRAPH = Path("data/mn40-points-graph")
SHREC = {lap: Path(f"data/shrec11-{lap}") for lap in ("cotan", "graph", "points")}
RUNS = Path("runs")
SEEDS = (42, 43, 44)
KS = (8, 16, 32, 64, 128)
FRACTIONS = (0.01, 0.05, 0.1)
# Epoch budgets: spectral vector/token models are cheap; point networks are sized to the
# MPS time budget (README, "Experiments on Apple silicon").
EPOCHS = {"mlp": 200, "linear": 200, "tokens": 200, "pointnet": 100, "pointnet2": 40, "dgcnn": 40,
          "transformer": 40, "ptv3": 30, "diffusionnet": 30}
HEAVY = ("pointnet2", "dgcnn", "transformer", "ptv3", "diffusionnet")
PERTURBED = {  # name: prepare.py arguments for the ModelNet40 test split
    "rotate": ["--perturb", "rotate"], "noise01": ["--perturb", "noise:0.01"],
    "noise02": ["--perturb", "noise:0.02"], "holes20": ["--perturb", "holes:0.2"],
    "holes35": ["--perturb", "holes:0.35"], "resample": ["--seed", "7"],
    "points512": ["--points", "512"], "points2048": ["--points", "2048"],
}


def run_name(cache, model, inp, k=None, seed=42, fraction=1.0):
    parts = [cache.name, model, inp]
    if k is not None and inp not in ("raw", "utonia", "diffusion"):
        parts.append(f"k{k}")
    if fraction < 1:
        parts.append(f"f{fraction:g}")
    parts.append(f"s{seed}")
    return RUNS / "-".join(parts)


def train_job(cache, model, inp, k=32, seed=42, fraction=1.0, epochs=None, extra=()):
    out = run_name(cache, model, inp, k, seed, fraction)
    epochs = epochs or EPOCHS[model]
    cmd = [PY, "train.py", "--cache", str(cache), "--out", str(out), "--model", model, "--input", inp,
           "--k", str(k), "--seed", str(seed), "--epochs", str(epochs), "--test", *extra]
    if fraction < 1:
        cmd += ["--train-fraction", str(fraction)]
    if model in ("transformer", "ptv3", "tokens"):
        cmd += ["--weight-decay", "0.05", "--lr", "5e-4"]
    if model in HEAVY or model == "pointnet":
        cmd += ["--amp"]
    if model in ("mlp", "linear", "tokens"):
        cmd += ["--batch-size", "128"]  # tiny models: larger batches keep MPS busy
    job = {"cmd": cmd, "done": out / "metrics.json", "kind": "gpu"}
    if inp == "utonia":
        job["needs"] = cache / "arrays" / "utonia_utonia.npy"
    elif inp == "diffusion":
        job["needs"] = cache / "diffusion_ops" / "timing.json"
    else:
        job["needs"] = cache / "manifest.json"
    return job


def prep_job(root, out, *args):
    return {"cmd": [PY, "prepare.py", "--root", str(root), "--out", str(out), *args], "done": out / "manifest.json",
            "kind": "cpu"}


def features_jobs(cache):
    return [{"cmd": [PY, "utonia_features.py", "--cache", str(cache)], "done": cache / "arrays" / "utonia_utonia.npy",
             "kind": "gpu", "needs": cache / "manifest.json"},
            {"cmd": [PY, "diffusion_ops.py", "--cache", str(cache)], "done": cache / "diffusion_ops" / "timing.json",
             "kind": "cpu", "needs": cache / "manifest.json"}]


def e1():
    jobs = features_jobs(MN)
    for seed in SEEDS:
        jobs += [train_job(MN, "mlp", i, 32, seed) for i in ("coeff", "invariant", "all")]
        jobs += [train_job(MN, "tokens", "tokens", 32, seed), train_job(MN, "linear", "utonia", seed=seed),
                 train_job(MN, "pointnet", "raw", seed=seed), train_job(MN, "pointnet", "recon", 32, seed)]
    return jobs


def e1_heavy():
    jobs = features_jobs(MN)
    jobs += [train_job(MN, "diffusionnet", "diffusion")]
    jobs += [train_job(MN, m, "raw") for m in ("pointnet2", "dgcnn", "ptv3", "transformer")]
    return jobs + [train_job(MN, "dgcnn", "recon", 32)]


def e2():
    jobs = []
    for k in KS:
        for seed in SEEDS:
            jobs += [train_job(MN, "mlp", i, k, seed) for i in ("coeff", "dna", "all")]
        jobs += [train_job(MN, "tokens", "tokens", k), train_job(MN, "pointnet", "recon", k)]
    return jobs


def e3():
    return [train_job(MN, "mlp", i, 32, seed) for seed in SEEDS
            for i in ("coeff", "dna", "heat", "hks", "energy", "invariant", "all")]


def e4():
    jobs = [prep_job("/Volumes/Extreme SSD/archive/ModelNet40", MN_GRAPH, "--laplacian", "points-graph")]
    for seed in SEEDS:
        jobs += [train_job(c, "mlp", "coeff", 32, seed) for c in (MN, MN_GRAPH)]
        jobs += [train_job(c, "tokens", "tokens", 32, seed) for c in (MN, MN_GRAPH)]
        jobs += [train_job(c, "pointnet", "recon", 16, seed) for c in (MN, MN_GRAPH)]
    for lap, cache in SHREC.items():
        jobs.append(prep_job("data/shrec11", cache, "--laplacian", lap))
    jobs += features_jobs(SHREC["points"])
    for seed in SEEDS:
        for cache in SHREC.values():
            jobs += [train_job(cache, "mlp", "coeff", 32, seed), train_job(cache, "tokens", "tokens", 32, seed)]
        for cache in (SHREC["cotan"], SHREC["points"]):
            jobs += [train_job(cache, "mlp", i, 32, seed) for i in ("invariant", "dna", "hks", "all")]
        jobs += [train_job(SHREC["points"], "pointnet", "raw", seed=seed, epochs=200),
                 train_job(SHREC["points"], "linear", "utonia", seed=seed)]
    jobs += [train_job(SHREC["points"], m, "raw", epochs=100) for m in ("dgcnn", "transformer", "pointnet2", "ptv3")]
    jobs.append(train_job(SHREC["points"], "diffusionnet", "diffusion", epochs=100))
    return jobs


def e5():
    jobs = []
    for f in FRACTIONS:
        for seed in SEEDS:
            jobs += [train_job(MN, "mlp", i, 32, seed, f) for i in ("coeff", "invariant", "all")]
            jobs += [train_job(MN, "tokens", "tokens", 32, seed, f), train_job(MN, "linear", "utonia", seed=seed, fraction=f),
                     train_job(MN, "pointnet", "raw", seed=seed, fraction=f, epochs=200)]
        jobs.append(train_job(MN, "dgcnn", "raw", fraction=f, epochs=round(min(200, 40 / f ** 0.5))))
    return jobs


def e6():
    jobs = []
    for name, args in PERTURBED.items():
        out = Path(f"data/mn40-test-{name}")
        jobs.append(prep_job("/Volumes/Extreme SSD/archive/ModelNet40", out, "--splits", "test", *args))
    return jobs


def e6_eval():
    runs = [run_name(MN, "mlp", i, 32) for i in ("coeff", "invariant", "all")]
    runs += [run_name(MN, "tokens", "tokens", 32), run_name(MN, "linear", "utonia"),
             run_name(MN, "pointnet", "raw"), run_name(MN, "pointnet", "recon", 32)]
    runs += [run_name(MN, m, "raw") for m in ("pointnet2", "dgcnn", "transformer", "ptv3")]
    runs += [run_name(MN, "diffusionnet", "diffusion"), run_name(MN, "dgcnn", "recon", 32)]
    jobs = []
    for name in PERTURBED:
        cache = Path(f"data/mn40-test-{name}")
        jobs += features_jobs(cache)
        for run in runs:
            jobs.append({"cmd": [PY, "evaluate.py", "--run", str(run), "--cache", str(cache)],
                         "done": run / f"eval-{cache.name}.json", "kind": "gpu",
                         "needs": [run / "metrics.json", cache / "manifest.json", cache / "arrays" / "utonia_utonia.npy",
                                   cache / "diffusion_ops" / "timing.json"]})
    return jobs


def e8():
    jobs = [prep_job("/Volumes/Extreme SSD/archive/ModelNet40", Path("data/mn40-cost"),
                     "--limit-per-class", "5", "--splits", "test", "--workers", "1")]
    for job in e1() + e1_heavy():
        if "train.py" not in job["cmd"]:
            continue
        run = Path(job["cmd"][job["cmd"].index("--out") + 1])
        if run.name.endswith("s42"):
            jobs.append({"cmd": [PY, "evaluate.py", "--run", str(run), "--cache", str(MN), "--latency"],
                         "done": run / f"eval-{MN.name}.json", "kind": "gpu", "needs": run / "metrics.json"})
    return jobs


EXPERIMENTS = {"E1": e1, "E1heavy": e1_heavy, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6, "E6eval": e6_eval, "E8": e8}


def needs_met(job):
    needs = job.get("needs", [])
    needs = needs if isinstance(needs, list) else [needs]
    return all(Path(n).exists() for n in needs)


def log_path(job):
    done = Path(job["done"])
    parts = [x for x in done.parent.parts[-2:] if x not in ("data", "runs", "arrays")]
    return Path("logs") / f"{'--'.join(parts)}--{done.stem}.log"


def main(cli):
    jobs, seen = [], set()
    for name in cli.only:
        for job in EXPERIMENTS[name]():
            key = str(job["done"])
            if key not in seen and cli.kind in ("all", job["kind"]):
                seen.add(key)
                jobs.append(job)
    todo = [j for j in jobs if not Path(j["done"]).exists()]
    print(f"{len(jobs)} {cli.kind} jobs, {len(todo)} to run", flush=True)
    if cli.dry_run:
        for job in todo:
            print(shlex.join(job["cmd"]))
        return
    failed, idle_since = set(), time.time()
    while True:
        pending = [j for j in todo if not Path(j["done"]).exists() and str(j["done"]) not in failed]
        ready = [j for j in pending if needs_met(j)]
        if not pending:
            break
        if not ready:
            # Inputs come from the other queue (e.g. caches made by the CPU runner); wait for them.
            if time.time() - idle_since > cli.wait_hours * 3600:
                print(f"giving up on {len(pending)} jobs with missing inputs", flush=True)
                break
            time.sleep(60)
            continue
        job = ready[0]
        log = log_path(job)
        if "train.py" in job["cmd"][1]:
            out = Path(job["cmd"][job["cmd"].index("--out") + 1])
            if out.exists():  # a run interrupted earlier: train.py refuses existing directories
                shutil.rmtree(out)
        print(f"[{len(todo) - len(pending) + 1}/{len(todo)}] {time.strftime('%H:%M:%S')} {shlex.join(job['cmd'])}",
              flush=True)
        with open(log, "w") as f:
            code = subprocess.run(job["cmd"], stdout=f, stderr=subprocess.STDOUT).returncode
        idle_since = time.time()
        if code or not Path(job["done"]).exists():
            failed.add(str(job["done"]))
            print(f"    failed with exit code {code}; see {log}", flush=True)
    print(f"finished; {len(failed)} failed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--kind", choices=["all", "cpu", "gpu"], default="all",
                        help="run only CPU jobs (caches, operators) or GPU jobs (training, features, evaluation)")
    parser.add_argument("--wait-hours", type=float, default=6.0, help="how long to wait for missing inputs")
    main(parser.parse_args())
