"""Generate paper figures (G6) from results/metrics.json + layout audit.

Outputs (each must be >= 10 KB):
  paper/figures/fig1_architecture.{pdf,png}
  paper/figures/fig2_training_dynamics.{pdf,png}
  paper/figures/fig3_ablation_tradeoffs.{pdf,png}
  paper/figures/fig4_error_and_distribution.{pdf,png}
  results/layout_audit.json  {overlapping_labels, clipped_axes, ...}

Layout audit (honest, measured on the final canvas):
  - collects every text artist (titles, axis labels, tick labels, annotations,
    legend entries, fig.text) and computes window extents at fig.dpi
  - overlapping_labels: pairs of text extents intersecting by > 2 px in BOTH dims
  - clipped_axes: texts or axes whose extent falls outside the figure canvas
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "paper", "figures")
RES = os.path.join(ROOT, "results")
MIN_BYTES = 10 * 1024

# family palette (consistent across figures)
COLORS = {
    "uniform_bias_zero": "#8d8d8d",
    "sign_eta0.01": "#f4a261",
    "sign_baseline": "#e07b39",
    "sign_eta0.2": "#9e2a2b",
    "sign_baseline_unequal_capacity": "#bc6c25",
    "phi_balancing": "#2a9d8f",
    "certified_pid": "#2a6f97",
    "certified_no_deadzone": "#577590",
    "certified_fixed_step": "#277da1",
    "certified_unequal_capacity": "#1d3557",
}
SHORT = {
    "uniform_bias_zero": "zero",
    "sign_eta0.01": "sign .01",
    "sign_baseline": "sign .05",
    "sign_eta0.2": "sign .2",
    "sign_baseline_unequal_capacity": "sign !=cap",
    "phi_balancing": "phi",
    "certified_pid": "cert pid",
    "certified_no_deadzone": "cert no-dz",
    "certified_fixed_step": "cert fixed",
    "certified_unequal_capacity": "cert !=cap",
}


def load():
    with open(os.path.join(RES, "metrics.json"), encoding="utf-8") as f:
        return json.load(f)


def by_seed(runs, cond):
    rs = sorted((r for r in runs if r["condition"] == cond), key=lambda r: r["seed"])
    assert len(rs) >= 3, f"{cond}: only {len(rs)} seeds"
    for r in rs:
        tr = np.asarray(r["trajectory"], dtype=float)
        assert np.all(np.isfinite(tr)), f"{cond}/seed{r['seed']}: non-finite trajectory"
    return rs


def mean_sd(vals):
    a = np.asarray(vals, dtype=float)
    assert np.all(np.isfinite(a))
    return a.mean(), a.std()


def band(ax, x, mean, sd, color, label, lw=1.4):
    ax.plot(x, mean, color=color, lw=lw, label=label)
    ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.18, lw=0)


# ---------------------------------------------------------------- layout audit
def audit_figure(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fb = fig.bbox
    texts = []  # (ext, owner, text)

    def add(t, owner):
        if t is None:
            return
        if not t.get_visible():
            return
        s = t.get_text()
        if not s or not s.strip():
            return
        ext = t.get_window_extent(renderer=renderer)
        if ext.width <= 0 or ext.height <= 0:
            return
        texts.append((ext, owner, s))

    for ax in fig.axes:
        owner = id(ax)
        add(ax.title, owner)
        add(ax.xaxis.label, owner)
        add(ax.yaxis.label, owner)
        if ax.axison:
            for t in ax.get_xticklabels() + ax.get_yticklabels():
                add(t, owner)
        for t in ax.texts:
            add(t, owner)
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                add(t, owner)
    for t in fig.texts:
        add(t, -1)

    clipped = 0
    for ext, _, s in texts:
        if ext.x0 < -0.5 or ext.y0 < -0.5 or ext.x1 > fb.width + 0.5 or ext.y1 > fb.height + 0.5:
            clipped += 1
            print(f"  [clip:{name}] {s[:44]!r} ext=({ext.x0:.0f},{ext.y0:.0f},{ext.x1:.0f},{ext.y1:.0f}) canvas=({fb.width:.0f}x{fb.height:.0f})")
    for ax in fig.axes:
        ab = ax.get_window_extent(renderer=renderer)
        if ab.x0 < -0.5 or ab.y0 < -0.5 or ab.x1 > fb.width + 0.5 or ab.y1 > fb.height + 0.5:
            clipped += 1
            print(f"  [clip:{name}] <axes bbox> ext=({ab.x0:.0f},{ab.y0:.0f},{ab.x1:.0f},{ab.y1:.0f})")

    overlaps = 0
    n = len(texts)
    for i in range(n):
        ei = texts[i][0]
        for j in range(i + 1, n):
            ej = texts[j][0]
            w = min(ei.x1, ej.x1) - max(ei.x0, ej.x0)
            h = min(ei.y1, ej.y1) - max(ei.y0, ej.y0)
            if w > 2.0 and h > 2.0:
                overlaps += 1
                print(f"  [overlap:{name}] {texts[i][2][:40]!r} X {texts[j][2][:40]!r} ({w:.1f}x{h:.1f}px)")
    return {"texts": n, "overlaps": overlaps, "clipped": clipped}


def save(fig, name):
    pdf = os.path.join(FIG_DIR, f"{name}.pdf")
    png = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    plt.close(fig)
    for f in (pdf, png):
        sz = os.path.getsize(f)
        assert sz >= MIN_BYTES, f"{name}: {os.path.basename(f)} only {sz} bytes (<10KB)"
    return {"pdf_bytes": os.path.getsize(pdf), "png_bytes": os.path.getsize(png)}


# ---------------------------------------------------------------- fig 1
def box(ax, x, y, w, h, text, fs=8.0, fc="#eef3f8", ec="#33475b"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.006,rounding_size=0.015",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color="#16222e", linespacing=1.35)


def arrow(ax, p0, p1, **kw):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9,
                                 lw=1.0, color="#33475b", shrinkA=1, shrinkB=1, **kw))


def fig1(d):
    meta = d["meta"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    for ax in (a1, a2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ---- panel A: Layer A controller loop
    a1.set_title("Layer A — controller simulation (frozen scores)", fontsize=10)
    box(a1, 0.28, 0.855, 0.44, 0.115, r"Frozen router scores  $S \in \mathbb{R}^{20\mathrm{k}\times 8}$")
    box(a1, 0.28, 0.700, 0.44, 0.100, r"Minibatch  $B = 256$")
    box(a1, 0.28, 0.545, 0.44, 0.105, r"$\hat{\ell}_t$ = top-$k$ load of batch at bias $b$")
    box(a1, 0.28, 0.335, 0.44, 0.155,
        "Controller $u_t$:  sign / $\\varphi$ / certified\n"
        r"($\hat{w}$ residual EMA  ·  $\hat{\alpha}$ FD probes)", fs=7.6)
    box(a1, 0.28, 0.160, 0.44, 0.100, r"$b \leftarrow b - \eta\, u_t$   (slice-projected)")
    box(a1, 0.015, 0.160, 0.215, 0.100,
        r"Dense $\ell(b)$ on all 20k" "\n" r"$\rightarrow$ imbalance, CV, entropy", fs=7.6)
    arrow(a1, (0.50, 0.855), (0.50, 0.802))
    arrow(a1, (0.50, 0.700), (0.50, 0.652))
    arrow(a1, (0.50, 0.545), (0.50, 0.492))
    arrow(a1, (0.50, 0.335), (0.50, 0.262))
    arrow(a1, (0.278, 0.210), (0.232, 0.210))
    arrow(a1, (0.725, 0.210), (0.725, 0.593),
          connectionstyle="arc3,rad=0.30")
    a1.text(0.905, 0.40, "next\nstep", fontsize=7.5, ha="center", va="center", color="#33475b")

    # ---- panel B: Layer B MoE dataflow
    a2.set_title("Layer B — end-to-end MoE training (FashionMNIST, CPU)", fontsize=10)
    box(a2, 0.015, 0.700, 0.140, 0.100, r"Input $x \in \mathbb{R}^{784}$", fs=7.6)
    box(a2, 0.200, 0.620, 0.170, 0.200, "Trunk\nLinear 784→128\n+ ReLU → $h$", fs=7.6)
    box(a2, 0.415, 0.800, 0.190, 0.120, "Router\nLinear 784→8 + bias $b$", fs=7.6)
    box(a2, 0.655, 0.800, 0.170, 0.120, "top-2 selection\n+ softmax gates $g$", fs=7.6)
    box(a2, 0.655, 0.500, 0.190, 0.190, "8 expert MLPs\n128→128→128\n(dense eval)", fs=7.6)
    box(a2, 0.415, 0.485, 0.190, 0.115, "Bias controller\nper-batch $\\hat{\\ell}$ → $b$", fs=7.6, fc="#fdf1e3")
    box(a2, 0.345, 0.280, 0.235, 0.120, r"head($h + \sum_e g_e\, e_e(h)$)" "\n" "Linear 128→10", fs=7.6)
    box(a2, 0.655, 0.240, 0.260, 0.115, r"CE loss · Adam $10^{-3}$" "\n" r"5 epochs × 79 batches", fs=7.6)
    arrow(a2, (0.155, 0.750), (0.198, 0.750))
    arrow(a2, (0.085, 0.802), (0.413, 0.870))
    arrow(a2, (0.372, 0.700), (0.653, 0.600))
    arrow(a2, (0.285, 0.618), (0.418, 0.402))
    arrow(a2, (0.607, 0.860), (0.653, 0.860))
    arrow(a2, (0.740, 0.798), (0.740, 0.692))
    arrow(a2, (0.660, 0.530), (0.582, 0.402))
    arrow(a2, (0.582, 0.320), (0.653, 0.300))
    arrow(a2, (0.510, 0.602), (0.510, 0.798))
    arrow(a2, (0.565, 0.798), (0.565, 0.602), linestyle="--")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.06, wspace=0.02)
    fig.text(0.5, 0.015,
             f"protocol: M={meta['M']}, top-k={meta['top_k']}, batch={meta['batch']}, "
             f"deadzone δ={meta['deadzone']}, η_max={meta['eta_max']}, κ={meta['kappa']}, "
             f"hidden={meta['hidden_B']}, lr={meta['lr_B']}, epochs={meta['epochs_B']}, seeds={meta['seeds']}",
             ha="center", va="bottom", fontsize=7.0, color="#445566")
    return fig, "fig1_architecture"


# ---------------------------------------------------------------- fig 2
def fig2(d):
    sim, runs = d["sim"], d["runs"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    fig.subplots_adjust(left=0.075, right=0.97, top=0.88, bottom=0.115, wspace=0.22)

    # (a) Layer B training dynamics
    conds_b = ["uniform_bias_zero", "sign_baseline", "phi_balancing",
               "certified_pid", "certified_unequal_capacity"]
    for c in conds_b:
        rs = by_seed(runs, c)
        tr = np.array([r["trajectory"] for r in rs])          # (seeds, steps)
        x = np.arange(tr.shape[1])
        m, s = tr.mean(0), tr.std(0)
        band(a1, x, m, s, COLORS[c], SHORT[c])
    a1.set_xlabel("training step (batch)")
    a1.set_ylabel(r"imbalance  $\max_i \ell_i / \mathrm{mean}_i \ell_i$")
    a1.set_title("(a) Layer B: imbalance during training (mean±sd, 5 seeds)", fontsize=9.5)
    a1.legend(fontsize=7.5, loc="upper right", framealpha=0.92)
    a1.grid(alpha=0.25, lw=0.5)
    a1.set_xlim(0, 400)
    a1.set_xticks([0, 100, 200, 300, 400])
    a1.set_ylim(1.0, 4.2)
    a1.set_yticks([1, 2, 3, 4])
    a1.minorticks_off()

    # (b) Layer A steady-state cycling
    conds_a = ["sign_eta0.2", "sign_baseline", "certified_pid"]
    for c in conds_a:
        rs = by_seed(sim, c)
        tr = np.array([r["trajectory"] for r in rs])
        x = np.arange(tr.shape[1])
        m, s = tr.mean(0), tr.std(0)
        band(a2, x, m, s, COLORS[c], SHORT[c])
    a2.set_xlabel("controller step")
    a2.set_ylabel(r"imbalance  $\max_i \hat{\ell}_i / \mathrm{mean}_i \hat{\ell}_i$")
    a2.set_title("(b) Layer A: steady-state cycling (mean±sd, 5 seeds)", fontsize=9.5)
    a2.legend(fontsize=7.5, loc="lower right", framealpha=0.92)
    a2.grid(alpha=0.25, lw=0.5)
    a2.set_xlim(0, 2000)
    a2.set_xticks([0, 500, 1000, 1500, 2000])
    a2.set_ylim(0.9, 2.6)
    a2.set_yticks([1.0, 1.5, 2.0, 2.5])
    a2.minorticks_off()
    return fig, "fig2_training_dynamics"


# ---------------------------------------------------------------- fig 3
def fig3(d):
    sim = d["sim"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    fig.subplots_adjust(left=0.075, right=0.91, top=0.88, bottom=0.115, wspace=0.24)

    # (a) tradeoff scatter: steady amplitude vs dense load error
    conds = sorted({r["condition"] for r in sim})
    amp_m, amp_s, err_m, err_s = [], [], [], []
    for c in conds:
        rs = by_seed(sim, c)
        am, asd = mean_sd([r["steady_amp"] for r in rs])
        em, esd = mean_sd([r["final_err_inf"] for r in rs])
        amp_m.append(am); amp_s.append(asd); err_m.append(em); err_s.append(esd)
    for i, c in enumerate(conds):
        a1.errorbar(amp_m[i], err_m[i], xerr=amp_s[i], yerr=err_s[i], fmt="o",
                    color=COLORS[c], ms=5, lw=0.9, capsize=2, label=SHORT[c])
    a1.set_xlabel("steady-state amplitude (p95−p5 of imbalance)")
    a1.set_ylabel(r"final dense load error  $\|\ell - c\|_\infty$  (log)")
    a1.set_yscale("log")
    a1.set_title("(a) Layer A: amplitude vs load-error tradeoff (mean±sd)", fontsize=9.5)
    a1.legend(fontsize=6.8, loc="upper left", framealpha=0.92, ncol=1)
    a1.grid(alpha=0.25, lw=0.5, which="both")
    a1.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6])
    a1.set_yticks([0.01, 0.05, 0.1, 0.2])
    a1.minorticks_off()

    # (b) sign relay: error & bias chatter vs eta
    etas = [0.01, 0.05, 0.2]
    eta_conds = ["sign_eta0.01", "sign_baseline", "sign_eta0.2"]
    em, es, cm, cs = [], [], [], []
    for c in eta_conds:
        rs = by_seed(sim, c)
        a, b_ = mean_sd([r["final_err_inf"] for r in rs])
        cc, cd = mean_sd([r["bias_chatter"] for r in rs])
        em.append(a); es.append(b_); cm.append(cc); cs.append(cd)
    a2.errorbar(etas, em, yerr=es, fmt="o-", color="#d1495b", ms=5, lw=1.3,
                capsize=3, label=r"load error $\|\ell-c\|_\infty$")
    a2b = a2.twinx()
    a2b.errorbar(etas, cm, yerr=cs, fmt="s--", color="#2a6f97", ms=5, lw=1.3,
                 capsize=3, label="bias chatter (p95−p5)")
    a2b.set_yscale("log")
    a2b.set_ylabel("bias chatter (log)", color="#2a6f97")
    a2b.tick_params(axis="y", colors="#2a6f97")
    a2b.set_yticks([0.2, 0.5, 1.0])
    a2b.minorticks_off()
    a2b.tick_params(axis="x", bottom=False, labelbottom=False)
    a2.set_xscale("log")
    a2.set_xticks(etas)
    a2.set_xticklabels([f"{e:g}" for e in etas])
    a2.set_yticks([0.02, 0.06, 0.10, 0.14])
    a2.minorticks_off()
    a2.set_xlabel("bias step size η (sign controller)")
    a2.set_ylabel(r"load error  $\|\ell-c\|_\infty$")
    a2.set_title(r"(b) sign relay: load error and bias chatter grow with $\eta$ (H1)", fontsize=9.5)
    h1, l1 = a2.get_legend_handles_labels()
    h2, l2 = a2b.get_legend_handles_labels()
    a2.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left", framealpha=0.92)
    a2.grid(alpha=0.25, lw=0.5, which="both")
    return fig, "fig3_ablation_tradeoffs"


# ---------------------------------------------------------------- fig 4
def fig4(d):
    sim = d["sim"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.2),
                                 gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.subplots_adjust(left=0.115, right=0.985, top=0.88, bottom=0.13, wspace=0.24)

    # (a) horizontal bars: final dense load error per Layer-A condition
    conds = sorted({r["condition"] for r in sim})
    rows = []
    for c in conds:
        rs = by_seed(sim, c)
        m, s = mean_sd([r["final_err_inf"] for r in rs])
        rows.append((c, m, s))
    rows.sort(key=lambda t: t[1])
    ypos = np.arange(len(rows))
    a1.barh(ypos, [r[1] for r in rows], xerr=[r[2] for r in rows],
            color=[COLORS[r[0]] for r in rows], error_kw=dict(lw=0.8, capsize=2))
    a1.set_yticks(ypos)
    a1.set_yticklabels([SHORT[r[0]] for r in rows], fontsize=7.5)
    a1.set_xlabel(r"final dense load error  $\|\ell-c\|_\infty$  (mean±sd, 5 seeds)")
    a1.set_title("(a) Layer A: load error by condition", fontsize=9.5)
    a1.grid(alpha=0.25, lw=0.5, axis="x")
    a1.invert_yaxis()
    a1.set_xlim(0, 0.45)
    a1.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    a1.minorticks_off()

    # (b) certificate: bound vs measured (log) for certified variants
    cert_conds = ["certified_pid", "certified_no_deadzone",
                  "certified_fixed_step", "certified_unequal_capacity"]
    bm, em, ratios = [], [], []
    for c in cert_conds:
        rs = by_seed(sim, c)
        bounds = [r["certified_bound"] for r in rs]
        errs = [r["final_err_inf"] for r in rs]
        b, _ = mean_sd(bounds); e, _ = mean_sd(errs)
        bm.append(b); em.append(e)
        ratios.append(sum(bb / ee for bb, ee in zip(bounds, errs)) / len(errs))
    xpos = np.arange(len(cert_conds))
    w = 0.36
    a2.bar(xpos - w / 2, bm, width=w, color="#1d3557", label="certified bound ŵ/α̂")
    a2.bar(xpos + w / 2, em, width=w, color="#e07b39", label="measured ‖ℓ−c‖∞")
    a2.set_yscale("log")
    a2.set_ylim(0.005, 1.0)
    a2.set_yticks([0.01, 0.1, 1.0])
    a2.set_xticks(xpos)
    a2.set_xticklabels([SHORT[c] for c in cert_conds], fontsize=8)
    a2.set_ylabel("magnitude (log scale)")
    a2.set_title("(b) certificate is valid but loose (H3 refuted)", fontsize=9.5)
    a2.legend(fontsize=7.5, loc="upper left", framealpha=0.92)
    a2.grid(alpha=0.25, lw=0.5, axis="y", which="both")
    a2.minorticks_off()
    for i, rt in enumerate(ratios):
        a2.text(i + w / 2, em[i] * 1.3, f"×{rt:.0f}", ha="center",
                va="bottom", fontsize=7.5, color="#445566")
    return fig, "fig4_error_and_distribution"


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    d = load()
    audit = {"overlapping_labels": 0, "clipped_axes": 0, "figures": {},
             "method": ("matplotlib window extents at fig.dpi=100; overlap = extents "
                        "intersecting >2px in both dims; clipped = text/axes extent "
                        "outside figure canvas (0.5px tolerance)")}
    total_overlaps = total_clipped = 0
    for builder in (fig1, fig2, fig3, fig4):
        fig, name = builder(d)
        res = audit_figure(fig, name)
        audit["figures"][name] = res
        total_overlaps += res["overlaps"]
        total_clipped += res["clipped"]
        sizes = save(fig, name)
        audit["figures"][name].update(sizes)
        print(f"[fig] {name}: texts={res['texts']} overlaps={res['overlaps']} "
              f"clipped={res['clipped']} pdf={sizes['pdf_bytes']//1024}KB png={sizes['png_bytes']//1024}KB")
    audit["overlapping_labels"] = total_overlaps
    audit["clipped_axes"] = total_clipped
    with open(os.path.join(RES, "layout_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=1)
    assert total_overlaps == 0, f"layout audit: {total_overlaps} overlapping labels"
    assert total_clipped == 0, f"layout audit: {total_clipped} clipped axes/labels"
    print("[audit] clean: 0 overlaps, 0 clipped -> results/layout_audit.json")


if __name__ == "__main__":
    sys.exit(main())