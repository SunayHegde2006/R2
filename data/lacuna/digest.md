# Lacuna Discovery Digest (Phase 1)

Generated 2026-12-10. Raw MCP responses: `data/lacuna/raw/`. Machine-readable trail: `data/lacuna/proposals_and_sources.json`.

## Searches run (8, search_type=hypothesis, limit=15)
training dynamics / test-time compute / sparse routing MoE / state-space models / neuro-symbolic verification / continual learning / calibration / OOD generalization. Total hypothesis pool: 2,437+ matches; 8 queries saved as `hyp_*.json`.

## Six full views inspected (`hypfull_*.json`, `get_hypothesis --view full`)
| score | id | title | verdict |
|---|---|---|---|
| 178 | 1b55ae8b368df195 | Certified Bias Controllers for MoE Load Balancing | **SELECTED** |
| 163 | d74c0ae56594e2c5 | Load Balancing as a Noise Channel in Self-Training MoE | backup; needs pseudo-label loop, heavier |
| 135 | 9aac97821119145b | Chance-Corrected Agreement for Adaptive Test-Time Compute | rejected for empirical phase: needs LLM reasoning chains, not runnable locally in minutes |
| 135 | 648e10473199e762 | Segment-Routed Experts for Vision SSM | rejected: Vision-Mamba-scale compute too heavy for occupied 12GB GPU / CPU-only budget |
| 123 | 2c96f8394fdce400 | Duration-Insensitive Plasticity for Continual Learning | strong backup (queueing theory x CL); simpler dynamics, less crisp certificate |
| 96 | fa26824f7e7f7dd2 | Event-Clocked Diagonal SSM | backup; spiking-SSM infra heavy |

## Selected hypothesis (1b55ae8b368df195)
**Certified Bias Controllers for Mixture-of-Experts Load Balancing.** Bridges sparse MoE routing x discrete-time feedback control / Lyapunov (ISS) certification.

Core math: bias balancing is feedback on a convex dual plant. Loads are the gradient of a convex function, `l(b) = grad F(b)`, `F(b) = E_x[sum of k largest entries of s(x)+b]`. The deployed aux-loss-free rule `b <- b - eta*sign(l_hat - c)` (Wang et al.) is a **relay controller**, which limit-cycles at amplitude ~eta instead of converging. Proposal: synthesize a controller with an input-to-state stability certificate `V(e_{t+1}) - V(e_t) <= -alpha(||e_t||) + sigma(||w_t||)` on the bias error `e` (projected off the all-ones direction), treating router drift + batch noise as bounded disturbance `w`. Payoff: certified worst-case imbalance before training, including **unequal expert capacities** (gap left open by phi-Balancing).

## Verified source papers (8, `paper_*.json` + `paper_meta.json`)
1. **Auxiliary-Loss-Free Load Balancing Strategy for MoE** — Wang, Gao, Zhao, Sun, Dai (2025) — art_66a7c9b5470298c636820b90b50985e4 — the relay baseline to certify.
2. **phi-Balancing for MoE Training** — Chen, Li, Wang, Liao, Li, Liang et al. (2026) — art_9d42315864c224ca1628291bfd789533 — convex duality + mirror descent; main novelty threat; leaves unequal capacities open.
3. **Dissipativity Theory for Nesterov's Accelerated Method** — Hu & Lessard (2017) — art_d08a95b489137077d984091af9f37010 — LMI/sector-bound certification of gradient algorithms; fits `l = grad F`.
4. **Formal Synthesis of Lyapunov Neural Networks** — Abate, Ahmed, Giacobbe, Peruffo (2021), DOI 10.1109/lcsys.2020.3005328 — art_3cdeb59b7ee82c3023a6230ec72b38f8 — CEGIS Lyapunov synthesis.
5. **Rethinking Convergence in MoE Training: The Role of Routing Sparsity** — Zhu, Shi, Wei, Wang, Zhou, Zhang (2026) — art_8b0220af429d93b06d77b6925f2b8aa1 — router-as-noise context.
6. **Stable-MoE: Lyapunov-based Token Routing (edge)** — Shi, Ou, Wei, Zhu, Wang, Chen (2025), arXiv:2512.06784 — art_b2b3615bfdbbd289a44d14aea502e42e — drift-plus-penalty queue control; shares vocabulary, different object.
7. **Lacuna: A Research Map for ML Problem Formulation** (2026) — Weiss, Hernandez, Mkhinini, Li, Pal, Larochelle et al. — resolves mandated citation **arXiv:2606.26246** — art_8b2f3a69915130cd3360673609b785b6.
8. **The Alien Space of Science: Sampling Coherent but Cognitively Unavailable Research Directions** (2026) — Artiles, Weiss, Brinkmann, Rahwan, Schölkopf, Pal et al. — resolves mandated citation **arXiv:2603.01092** — art_49c55e74a96879e152bca9992bb89c89 — 16,068 papers -> 273 idea atoms; coherence model. (Motivates this mission's "cognitively unavailable cross-domain" framing.)

## Directions & resources verified
- Direction 12391 "Load Balancing for Sparse Mixture of Experts" (`direction_12391.json`) — the hypothesis's home cluster.
- Direction 12390 "Mitigating Expert Collapse in Sparse Mixture of Experts".
- Resource: ylecun/mnist (HF dataset) — https://huggingface.co/datasets/ylecun/mnist.
- Resource: google-research/vmoe (GitHub codebase) — https://github.com/google-research/vmoe.
- No Lacuna-linked FashionMNIST record found; experiment uses torchvision FashionMNIST (mission-permitted source), sklearn digits as offline fallback.

## Hardware calibration (Phase 0)
Windows 11, Ryzen 5 7600 (6C/12T), 31 GB RAM, RTX 3060 12GB **88% occupied by a foreign process (10.6/12.3 GB, 78% util)** -> CPU-only torch 2.15.0+cpu chosen; experiment sized for minutes/run on CPU. TeX Live 2026 (pdflatex+bibtex). Python 3.13 venv. 39 GB free disk.
