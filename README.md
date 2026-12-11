# Certified Bias Controllers for Load Balancing in Mixture-of-Experts

Autonomous cross-domain research mission (R2): discover a hypothesis through the
Lacuna research graph, pre-register falsification tests, run deterministic
multi-seed experiments, generate pure-code figures, write and compile a LaTeX
paper, and gate every artifact with nine automated checks.

**Headline:** MoE load balancing cast as a convex-dual control problem; an
ISS-certified dead-zone PI controller is tested against the deployed sign relay
and a φ-balancing re-implementation under falsification tests frozen before any
run. One hypothesis survives, one passes its pre-registered test but fails its
strict form, one is falsified — all reported honestly.

| Hypothesis | Verdict |
|---|---|
| **H1** — sign-relay limit cycle monotone in step size η | **Supported** (monotone; exponents ≈0.59 error, ≈0.53 chatter over 20× η — sublinear vs strict Θ(η)) |
| **H2** — certified controller beats both baselines | **Pre-registered test passes** (5/5 paired seeds, −0.14 pt accuracy) — but strict form **not supported** (ties φ-balancing) |
| **H3** — predicted bound within 2× of measured error | **Falsified** (valid on 20/20 seeds, loose by 14.7–37.5×, mean 24.1×) |

## Figures

![Layer A controller simulation and Layer B MoE training architecture](paper/figures/fig1_architecture.png)
*Fig 1 — Two experimental layers: controller simulation on frozen router scores (A) and end-to-end MoE training (B).*

![Training and steady-state dynamics](paper/figures/fig2_training_dynamics.png)
*Fig 2 — Layer B imbalance trajectories (a) and Layer A steady-state cycling: the η=0.2 relay limit-cycles, the certified controller settles (b).*

![Trade-offs and the η sweep](paper/figures/fig3_ablation_tradeoffs.png)
*Fig 3 — Amplitude vs error Pareto view (a) and the sign relay's monotone error/chatter growth with η (b, H1).*

![Load error and bound validity](paper/figures/fig4_error_and_distribution.png)
*Fig 4 — Final load error per condition (a) and the certified bound vs measured steady-state error per controller variant (b, H3: valid but ~24× loose).*

## Reproduce

```bash
bash reproduce.sh        # ~4 min CPU: experiments -> figures -> paper -> all 9 gates
```

Manual steps:

```bash
python -m pip install -r requirements.txt
python src/experiment.py              # 35 Layer-B + 50 Layer-A runs -> results/metrics.json
python scripts/generate_figures.py   # 4 figures + layout audit
pdflatex -interaction=nonstopmode -output-directory=paper paper/main.tex   # x2
python scripts/verify.py G1          # ... through G9
```

Fashion-MNIST downloads automatically via torchvision (cached in `data/fmnist/`,
gitignored). Determinism: across two independent full re-runs every scientific
metric was bit-identical; only wall-clock latency varied (the first run's full
record is bundled as `results/metrics_run1.json` — the two files differ only in
`latency_s`).

## Results (excerpt)

Layer A — controller simulation (mean±sd, 5 seeds; err = final ‖ℓ−c‖∞):

| Condition | err | steady amp | bound ratio |
|---|---|---|---|
| Uniform (b≡0) | 0.2812±0.0715 | 0.3752±0.0312 | — |
| Sign relay (η=0.05) | 0.0465±0.0192 | 0.2969±0.0000 | — |
| φ-balancing | 0.0093±0.0036 | 0.1969±0.0077 | — |
| **Cert-PI (ours)** | 0.0131±0.0025 | 0.1939±0.0075 | 26.19 |
| Cert, no dead zone | 0.0152±0.0021 | 0.1939±0.0075 | 23.01 |
| Cert, fixed step | 0.0162±0.0033 | 0.2002±0.0059 | 21.54 |
| Cert, ≠capacities | 0.0143±0.0054 | 0.3595±0.0441 | 25.62 |

Layer B — end-to-end Fashion-MNIST training (mean±sd, 5 seeds):

| Condition | accuracy | steady amp | imbalance |
|---|---|---|---|
| Uniform (b≡0) | 0.8542±0.0051 | 0.2106±0.1490 | 3.7825±0.1695 |
| Sign relay | 0.8613±0.0045 | 0.3319±0.0276 | 1.2683±0.0182 |
| φ-balancing | 0.8563±0.0063 | 0.4513±0.0832 | 1.4408±0.0566 |
| **Cert-PI (ours)** | 0.8599±0.0054 | 0.6350±0.2080 | 1.7661±0.2941 |
| Cert, no dead zone | 0.8604±0.0082 | 0.2806±0.0252 | 1.2366±0.0077 |

Full tables, ablations and cost analysis: `paper/main.pdf` (Tables 1–2).

## Repository layout

```
src/experiment.py            # both experimental layers, deterministic seeds
scripts/generate_figures.py  # 4 pure-code figures + programmatic layout audit
scripts/verify.py            # the 9 gates (G1..G9)
results/experimental_protocol.md  # pre-registered hypotheses + falsification tests
results/metrics.json         # all 85 run records + per-condition summaries
results/metrics_run1.json    # first-run record; determinism diff vs metrics.json: latency_s only
results/layout_audit.json    # figure overlap/clip audit (0/0)
data/lacuna/                 # discovery provenance: hypotheses, verified sources, raw MCP JSON
data/lacuna/digest.md        # human-readable discovery digest
paper/main.tex, paper/main.pdf, paper/figures/   # manuscript + figures
GATES.md                     # gate definitions + evidence
```

## Gates

| Gate | Checks | Status |
|---|---|---|
| G1 | 8 required packages import in .venv | PASS |
| G2 | pdflatex + bibtex runnable | PASS |
| G3 | Lacuna provenance: ≥5 hypotheses, ≥3 verified sources, ≥2 resources | PASS |
| G4 | Protocol pre-registered with required sections | PASS |
| G5 | metrics.json: ≥3 conditions × ≥3 seeds, finite values, memory recorded | PASS |
| G6 | 4 figures (pdf+png ≥10KB), audit clean | PASS |
| G7 | main.pdf ≥40KB, log clean, all figures included | PASS |
| G8 | README/requirements/CITATION/reproduce.sh, git repo committed & clean | PASS |
| G9 | Manuscript: no AI-process tells; figures newer than generator | PASS |

## Provenance

- **Discovery:** Lacuna MCP (`search_lacuna`, `get_paper`); hypothesis digest
  `data/lacuna/digest.md`; machine-readable records and raw responses under
  `data/lacuna/`. The MoE×control bridge is an alien-space direction
  (coherent but cognitively unavailable, per Artiles et al. 2026).
- **Pre-registration:** `results/experimental_protocol.md` frozen before any
  experiment; falsification criteria quoted verbatim in the paper (§3.4).
- **Citations:** eight papers verified via Lacuna `get_paper` (arXiv/DOI where
  they exist); S9 (Fashion-MNIST) is a standard dataset citation with no
  Lacuna-linked record (see `dataset_note` in `data/lacuna/proposals_and_sources.json`).
  Bibliography: `paper/main.tex`.

## License

MIT — see `CITATION.cff`.
