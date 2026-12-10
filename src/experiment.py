"""Certified Bias Controllers for MoE Load Balancing — experiment runner.

Layer A: controller simulation on frozen router-score distributions
         (relay limit cycles, ISS certificate predictability).
Layer B: end-to-end MoE-MLP training on FashionMNIST (sklearn digits fallback)
         (controller behavior under real router drift).

Writes results/metrics.json:
  {"meta": ..., "runs": [Layer-B runs], "sim": [Layer-A runs],
   "ablation_scores": {...}, "sim_scores": {...}}

Usage:
  .venv/Scripts/python.exe src/experiment.py --layer all --seeds 5
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"

# ---- constants frozen in results/experimental_protocol.md ----
M = 8                # experts
TOP_K = 2            # routed experts per token
BATCH = 256          # tokens per controller step (A) / minibatch (B)
T_STEPS = 2000       # controller steps, Layer A
N_SCORES = 20000     # frozen router-score draws, Layer A
ETA_SIGN = 0.05      # sign controller default step
ETA_PHI = 0.05       # phi-balancing re-implementation step
EMA_BETA = 0.9       # load EMA for sign/phi baselines
DEADZONE = 0.03      # certified controller dead zone (load units, ~1 sigma batch noise)
ETA_MAX = 1.0        # certified max step (< 2/L, L = 1 sector bound)
KAPPA = 0.5          # disturbance-shrinkage coefficient
W_EMA = 0.95         # disturbance EMA
CAP_VAR_A = 0.5      # unequal-capacity amplitude, Layer A
CAP_VAR_B = 0.4      # unequal-capacity amplitude, Layer B
EPOCHS = 5
TRAIN_SUBSET = 20000
HIDDEN = 128
LR = 1e-3
SEEDS = (0, 1, 2, 3, 4)


def peak_mem_mb() -> float:
    """Peak memory of this process in MB (Windows: psutil peak_wset; else ru_maxrss)."""
    try:
        import psutil

        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None) or mi.rss
        return round(peak / 1e6, 2)
    except Exception:
        pass
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
    except Exception:
        return 0.0


def topk_load(scores: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Per-expert token fraction for a bias vector (sums to TOP_K)."""
    s = scores + bias
    top = np.argpartition(-s, TOP_K - 1, axis=1)[:, :TOP_K]
    counts = np.bincount(top.ravel(), minlength=M).astype(np.float64)
    return counts / len(scores)


def make_scores(rng: np.random.Generator) -> np.ndarray:
    """Frozen router scores calibrated so dense (unbiased) load CV is in [0.5, 1.5]."""
    s = None
    for tau in (0.3, 0.6, 1.0, 1.5, 2.0):
        mu = rng.normal(0.0, tau, size=M)
        s = rng.normal(size=(N_SCORES, M)) + mu
        dense = topk_load(s, np.zeros(M))
        cv = dense.std() / dense.mean()
        if 0.5 <= cv <= 1.5:
            return s
    return s


def capacity_vector(seed: int, var: float) -> np.ndarray:
    """Deterministic per-seed unequal capacity targets (sums to TOP_K)."""
    rng = np.random.default_rng(seed + 777)
    w = 1.0 + var * rng.uniform(-1.0, 1.0, size=M)
    w = np.maximum(w, 0.2)
    return w / w.sum() * TOP_K


def new_state(c: np.ndarray) -> dict:
    return {"l_ema": c.copy(), "w_hat": 0.0, "alpha_hat": 1.0, "prev": None, "pred": None}


def apply_controller(kind, b, l_hat, c, st, eta, deadzone, adaptive, probe=None):
    """One controller step. Returns (new_bias, certified_bound_or_None).

    kind: zero | sign | phi | certified
    """
    if st["prev"] is not None:
        pred = st["pred"] if st["pred"] is not None else np.zeros(M)
        st["w_hat"] = W_EMA * st["w_hat"] + (1 - W_EMA) * float(
            np.linalg.norm((l_hat - st["prev"]) - pred)
        )
    st["prev"] = l_hat.copy()
    bound = None
    if kind == "zero":
        pass
    elif kind == "sign":
        st["l_ema"] = EMA_BETA * st["l_ema"] + (1 - EMA_BETA) * l_hat
        b = b - eta * np.sign(st["l_ema"] - c)
    elif kind == "phi":
        st["l_ema"] = EMA_BETA * st["l_ema"] + (1 - EMA_BETA) * l_hat
        b = b - eta * (np.log(st["l_ema"] + 1e-8) - np.log(c + 1e-8))
    elif kind == "certified":
        u = np.clip(l_hat - c, -deadzone, deadzone) if deadzone > 0 else (l_hat - c)
        nu = float(np.linalg.norm(u))
        eta_t = (
            ETA_MAX / (1.0 + KAPPA * st["w_hat"] / (nu + 1e-6))
            if adaptive
            else ETA_MAX
        )
        if probe is not None:
            # FD probes: curvature margin along descent direction + predictable load change
            h = 1e-2
            l_p = topk_load(probe, b - h * u)
            l_m = topk_load(probe, b + h * u)
            if nu > 1e-9:
                a_dir = float(((l_m - l_p) @ u) / (2.0 * h * nu * nu))
                st["alpha_hat"] = 0.95 * st["alpha_hat"] + 0.05 * max(a_dir, 1e-3)
            st["pred"] = (eta_t / (2.0 * h)) * (l_p - l_m)
        b = b - eta_t * u
        bound = st["w_hat"] / max(st["alpha_hat"], 1e-3)
    else:
        raise ValueError(f"unknown controller kind: {kind}")
    b = b - b.mean()  # keep bias in the all-ones-orthogonal slice
    return b, bound


def imb_stats(traj) -> dict:
    a = np.asarray(traj, dtype=np.float64)
    tail = a[-max(1, len(a) // 2):]
    last = a[-250:] if len(a) >= 250 else a
    return {
        "final_imbalance": round(float(np.mean(last)), 6),
        "steady_amp": round(float(np.percentile(tail, 95) - np.percentile(tail, 5)), 6),
    }


# ---------------- Layer A: controller simulation ----------------

def run_layer_a(kind: str, cond: str, seed: int, **kw) -> dict:
    rng = np.random.default_rng(seed)
    S = make_scores(rng)
    probe_S = S[:4096]  # frozen FD-probe subsample (Layer A)
    c = capacity_vector(seed, CAP_VAR_A) if kw.get("unequal_cap") else np.full(M, TOP_K / M)
    b = np.zeros(M)
    st = new_state(c)
    traj, cert, brange = [], [], []
    t0 = time.perf_counter()
    for _ in range(T_STEPS):
        idx = rng.integers(0, N_SCORES, size=BATCH)
        batch = S[idx]
        l_hat = topk_load(batch, b)
        b, bound = apply_controller(
            kind, b, l_hat, c, st,
            kw.get("eta", ETA_SIGN), kw.get("deadzone", DEADZONE),
            kw.get("adaptive", True), probe_S,
        )
        traj.append(float(l_hat.max() / l_hat.mean()))
        cert.append(bound)
        brange.append(float(b.max() - b.min()))
    latency = time.perf_counter() - t0

    l_big = topk_load(S, b)  # dense full-population load at final bias
    p = l_big / l_big.sum()
    out = {
        "layer": "A",
        "condition": cond,
        "seed": seed,
        "kind": kind,
        **kw,
        "trajectory": [round(float(x), 6) for x in traj],
        "certified_bound_traj": [None if x is None else round(float(x), 6) for x in cert],
        **imb_stats(traj),
        "bias_chatter": round(float(np.percentile(np.asarray(brange)[len(brange) // 2:], 95) - np.percentile(np.asarray(brange)[len(brange) // 2:], 5)), 6),
        "final_err_inf": round(float(np.max(np.abs(l_big - c))), 6),
        "final_cv": round(float(l_big.std() / l_big.mean()), 6),
        "final_entropy": round(float(-(p * np.log(p + 1e-12)).sum()), 6),
        "latency_s": round(latency, 3),
        "peak_mem_mb": peak_mem_mb(),
    }
    cb = [x for x in cert[-250:] if x is not None]
    if cb:
        out["certified_bound"] = round(float(np.mean(cb)), 6)
        out["bound_ratio"] = round(out["certified_bound"] / max(out["final_err_inf"], 1e-9), 4)
    return out


# ---------------- Layer B: end-to-end MoE training ----------------

def get_dataset():
    """FashionMNIST (torchvision) with sklearn digits fallback. Returns (name, Xtr, ytr, Xte, yte)."""
    try:
        from torchvision import datasets, transforms

        root = str(DATA_DIR / "fmnist")
        tr = datasets.FashionMNIST(root, download=True, transform=transforms.ToTensor())
        te = datasets.FashionMNIST(root, download=False, transform=transforms.ToTensor())
        Xtr = tr.data.reshape(len(tr), -1)[:TRAIN_SUBSET].numpy().astype(np.float32) / 255.0
        ytr = tr.targets.numpy()[:TRAIN_SUBSET]
        Xte = te.data.reshape(len(te), -1).numpy().astype(np.float32) / 255.0
        yte = te.targets.numpy()
        return "fashionmnist", Xtr, ytr, Xte, yte
    except Exception as exc:  # offline fallback
        print(f"[dataset] FashionMNIST unavailable ({exc!r}); falling back to sklearn digits")
        from sklearn.datasets import load_digits

        d = load_digits()
        X = d.data.reshape(len(d), -1).astype(np.float32) / 16.0
        y = d.target.astype(np.int64)
        perm = np.random.default_rng(0).permutation(len(X))
        cut = int(0.8 * len(X))
        return "sklearn_digits", X[perm[:cut]], y[perm[:cut]], X[perm[cut:]], y[perm[cut:]]


def run_layer_b(kind: str, cond: str, seed: int, data, **kw) -> dict:
    import torch
    import torch.nn as nn

    name, Xtr, ytr, Xte, yte = data
    torch.manual_seed(seed)
    d_in = Xtr.shape[1]

    class MoEMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Linear(d_in, HIDDEN)
            self.router = nn.Linear(d_in, M)
            self.experts = nn.ModuleList(
                nn.Sequential(nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN))
                for _ in range(M)
            )
            self.head = nn.Linear(HIDDEN, 10)

        def forward(self, x, bias):
            h = torch.relu(self.trunk(x))
            logits = self.router(x) + bias
            topv, topi = torch.topk(logits, TOP_K, dim=-1)
            g = torch.softmax(topv, dim=-1)
            gg = torch.zeros_like(logits)
            gg.scatter_add_(1, topi, g)
            out = torch.zeros_like(h)
            for e in range(M):
                out = out + gg[:, e : e + 1] * self.experts[e](h)
            return self.head(h + out)

    model = MoEMLP()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.CrossEntropyLoss()
    c_np = capacity_vector(seed, CAP_VAR_B) if kw.get("unequal_cap") else np.full(M, TOP_K / M)
    bias = torch.zeros(M, requires_grad=False)
    st = new_state(c_np)
    Xtr_t = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(ytr).long()
    n = len(ytr_t)

    traj = []
    t0 = time.perf_counter()
    model.train()
    for ep in range(EPOCHS):
        g = torch.Generator().manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, BATCH):
            idx = perm[i : i + BATCH]
            xb, yb = Xtr_t[idx], ytr_t[idx]
            opt.zero_grad()
            logits = model(xb, bias)
            loss = lossf(logits, yb)
            loss.backward()
            opt.step()
            with torch.no_grad():
                lg = model.router(xb) + bias
                topi = torch.topk(lg, TOP_K, dim=-1).indices
                counts = torch.bincount(topi.reshape(-1), minlength=M).float() / len(idx)
                l_hat = counts.numpy()
                batch_scores = (xb @ model.router.weight.T).numpy()
                b_np, _ = apply_controller(
                    kind, bias.numpy(), l_hat, c_np, st,
                    kw.get("eta", ETA_SIGN), kw.get("deadzone", DEADZONE),
                    kw.get("adaptive", True), batch_scores,
                )
                bias.copy_(torch.from_numpy(b_np))
                traj.append(float(l_hat.max() / l_hat.mean()))

    model.eval()
    Xte_t = torch.from_numpy(Xte)
    yte_t = torch.from_numpy(yte).long()
    correct = 0
    loss_sum = 0.0
    with torch.no_grad():
        for i in range(0, len(yte_t), 2048):
            lb = model(Xte_t[i : i + 2048], bias)
            loss_sum += float(lossf(lb, yte_t[i : i + 2048])) * len(lb)
            correct += int((lb.argmax(1) == yte_t[i : i + 2048]).sum())
    latency = time.perf_counter() - t0

    l_last = st["prev"]
    p = l_last / l_last.sum()
    out = {
        "layer": "B",
        "condition": cond,
        "seed": seed,
        "dataset": name,
        "kind": kind,
        **kw,
        "trajectory": [round(float(x), 6) for x in traj],
        **imb_stats(traj),
        "final_cv": round(float(l_last.std() / l_last.mean()), 6),
        "final_entropy": round(float(-(p * np.log(p + 1e-12)).sum()), 6),
        "final_acc": round(correct / len(yte_t), 6),
        "final_loss": round(loss_sum / len(yte_t), 6),
        "latency_s": round(latency, 3),
        "peak_mem_mb": peak_mem_mb(),
    }
    return out


# ---------------- conditions & aggregation ----------------

BASE_CONDITIONS = [
    ("uniform_bias_zero", "zero", {}),
    ("sign_baseline", "sign", {"eta": ETA_SIGN}),
    ("phi_balancing", "phi", {"eta": ETA_PHI}),
    ("certified_pid", "certified", {"deadzone": DEADZONE, "adaptive": True}),
    ("certified_no_deadzone", "certified", {"deadzone": 0.0, "adaptive": True}),
    ("certified_fixed_step", "certified", {"deadzone": DEADZONE, "adaptive": False}),
    (
        "certified_unequal_capacity",
        "certified",
        {"deadzone": DEADZONE, "adaptive": True, "unequal_cap": True},
    ),
]
LAYER_A_CONDITIONS = BASE_CONDITIONS + [
    ("sign_eta0.01", "sign", {"eta": 0.01}),
    ("sign_eta0.2", "sign", {"eta": 0.2}),
    ("sign_baseline_unequal_capacity", "sign", {"eta": ETA_SIGN, "unequal_cap": True}),
]


def summarize(runs, acc=True):
    conds: dict = {}
    for r in runs:
        conds.setdefault(r["condition"], []).append(r)
    out = {}
    for cond, rs in conds.items():
        row = {
            "n_seeds": len(rs),
            "steady_amp_mean": round(float(np.mean([r["steady_amp"] for r in rs])), 6),
            "steady_amp_sd": round(float(np.std([r["steady_amp"] for r in rs])), 6),
            "final_imbalance_mean": round(float(np.mean([r["final_imbalance"] for r in rs])), 6),
            "final_imbalance_sd": round(float(np.std([r["final_imbalance"] for r in rs])), 6),
            "latency_s_mean": round(float(np.mean([r["latency_s"] for r in rs])), 3),
        }
        if acc:
            row["final_acc_mean"] = round(float(np.mean([r["final_acc"] for r in rs])), 6)
            row["final_acc_sd"] = round(float(np.std([r["final_acc"] for r in rs])), 6)
            row["final_loss_mean"] = round(float(np.mean([r["final_loss"] for r in rs])), 6)
        else:
            br = [r["bound_ratio"] for r in rs if r.get("bound_ratio") is not None]
            if br:
                row["bound_ratio_mean"] = round(float(np.mean(br)), 4)
            ei = [r["final_err_inf"] for r in rs]
            row["final_err_inf_mean"] = round(float(np.mean(ei)), 6)
        out[cond] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", choices=["all", "A", "B"], default="all")
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--out", default=str(RESULTS_DIR / "metrics.json"))
    args = ap.parse_args()

    import torch

    torch.set_num_threads(6)
    seeds = SEEDS[: max(1, args.seeds)]

    data = get_dataset() if args.layer in ("all", "B") else None
    if data:
        print(f"[dataset] {data[0]}: train {data[1].shape}, test {data[3].shape}")

    sim, runs = [], []
    t_start = time.perf_counter()
    if args.layer in ("all", "A"):
        for cond, kind, kw in LAYER_A_CONDITIONS:
            for seed in seeds:
                r = run_layer_a(kind, cond, seed, **kw)
                sim.append(r)
                print(f"[A] {cond} seed={seed} imb={r['final_imbalance']:.3f} "
                      f"amp={r['steady_amp']:.3f} latency={r['latency_s']}s")
    if args.layer in ("all", "B"):
        for cond, kind, kw in BASE_CONDITIONS:
            for seed in seeds:
                r = run_layer_b(kind, cond, seed, data, **kw)
                runs.append(r)
                print(f"[B] {cond} seed={seed} acc={r['final_acc']:.4f} "
                      f"loss={r['final_loss']:.4f} imb={r['final_imbalance']:.3f} "
                      f"latency={r['latency_s']}s")

    metrics = {
        "meta": {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "dataset": data[0] if data else None,
            "M": M,
            "top_k": TOP_K,
            "batch": BATCH,
            "T_steps_layerA": T_STEPS,
            "N_scores_layerA": N_SCORES,
            "deadzone": DEADZONE,
            "eta_max": ETA_MAX,
            "kappa": KAPPA,
            "epochs_B": EPOCHS,
            "train_subset_B": TRAIN_SUBSET,
            "hidden_B": HIDDEN,
            "lr_B": LR,
            "seeds": list(seeds),
            "hardware": "CPU-only (RTX 3060 occupied by a foreign process); torch threads=6",
            "protocol": "results/experimental_protocol.md",
            "total_wall_s": round(time.perf_counter() - t_start, 1),
        },
        "runs": runs,
        "sim": sim,
        "ablation_scores": summarize(runs) if runs else {},
        "sim_scores": summarize(sim, acc=False) if sim else {},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, allow_nan=False, separators=(",", ":"))
    print(f"[done] wrote {args.out}: {len(runs)} layer-B runs, {len(sim)} layer-A runs, "
          f"total {metrics['meta']['total_wall_s']}s")


if __name__ == "__main__":
    main()
