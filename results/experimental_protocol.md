# Experimental Protocol
Certified Bias Controllers for Mixture-of-Experts Load Balancing
Selected Lacuna hypothesis: `1b55ae8b368df195` — https://lacuna.tiptreesystems.com/hypothesis/1b55ae8b368df195
Date: 2026-12-10. Protocol frozen before any experiment runs (no post-hoc metric changes).

**Pre-run clarification (2026-12-10, before the official run).** A single-seed code smoke test (output discarded; the official run re-executes all seeds) exposed two ambiguities, corrected here: (i) δ = 0 in `certified_no_deadzone` means *no* dead zone (u = load error), not zero control action; (ii) the original H1 criterion ("amplitude < 2× noise floor") conflated controlled variation with uncontrolled sampling noise — replaced below by monotonicity-in-η of the dense load error plus the bias-chatter diagnostic. The disturbance estimator removes the predictable control-induced load change, and Layer-A FD probes use a frozen 4,096-row subsample so ŵ and α̂ measure the plant, not batch discretization.

## Hypothesis
**H1 (relay limit cycle).** The deployed auxiliary-loss-free bias update `b_{t+1} = b_t − η·sign(ℓ̂_t − c)` (Wang et al., 2025 [S1]) is a relay feedback controller on a convex dual plant. Relay feedback on this plant does not converge to the capacity target `c`; it settles into a limit cycle whose steady-state load-imbalance amplitude is Θ(η) (proportional to the bias step size).

**H2 (certified improvement).** A dead-zone proportional–integral (PI) controller on the load error, with an adaptive step size derived from an input-to-state-stability (ISS) decrease certificate for `V(e) = ‖e‖²`, achieves strictly smaller steady-state load imbalance than the sign controller and the mirror-descent φ-Balancing re-implementation (Chen et al., 2026 [S2]) at equal or better task loss.

**H3 (bound predictability).** The certificate's predicted ultimate bound `‖e‖_∞ ≤ C·σ(ŵ)/α`, computed online from measured disturbance estimates, predicts the measured steady-state imbalance within a factor ≤ 2 (pre-registered falsification threshold).

Cross-domain bridge: **sparse MoE routing** × **discrete-time nonlinear feedback control** (convex duality, ISS/Lyapunov certification, relay analysis — sectors bounds from dissipativity theory [S3], CEGIS Lyapunov synthesis [S4]). Both mandated cross-citations are discussed: arXiv:2603.01092 (Alien Space of Science) motivates the cognitively-unavailable-atom framing; arXiv:2606.26246 (Lacuna: A Research Map) is the discovery instrument.

**Falsification (pre-registered).**
- H1 refuted if the sign controller's steady-state dense load error (`final_err_inf`) is not monotone increasing in η over {0.01, 0.05, 0.2}, or if the bias-chatter amplitude does not increase in η (controller converges regardless of step size).
- H2 refuted if certified_pid's steady-state imbalance ≥ sign_baseline on ≥5/5 paired seeds, or its task accuracy drops > 1 point vs baselines.
- H3 refuted if bound/measured ratio > 2 on > 20% of seeds.
Mixed or negative results are reported honestly in the paper.

## Formal
**Plant.** Router scores `s(x) ∈ R^M` per token x (M experts, top-k selection). With bias vector `b`, routed experts are `top-k(s(x) + b)`. Expected load `ℓ(b) = E_x[l(x,b)] ∈ R^M` (per-expert expected token fraction; `Σ_i ℓ_i(b) = k` fixed). Key structure: `ℓ(b) = ∇F(b)` with the convex potential `F(b) = E_x[Σ of k largest entries of s(x)+b]` (sum-of-top-k is convex, 1-Lipschitz coordinate-wise; kinks where score gaps close). Load errors live on the affine slice `Σ_i (ℓ_i − c_i) = 0`; we project with `P = I − 11ᵀ/M`.

**Disturbance.** Measured load is stale and noisy: `ℓ̂_t = ℓ(b_{t−1}) + w_t` (one-step router drift + finite-batch sampling noise), with empirical bound `‖w_t‖ ≤ ŵ_t` estimated by EMA of the batch-to-batch load-change residual after subtracting the predictable control-induced component (finite-difference predictor from the same batch/subsample).

**Certified controller (method, C1).** On `e_t = P(b_t − b*)`:
1. Dead-zone output: `u_t = clip(ℓ̂_t − c, −δ, +δ)` coordinate-wise (δ = 0 kills relay chattering only if noise is zero; δ > 0 gives a sector bound `u = φ(e)` with slope ∈ [0,1] in the dead zone).
2. Adaptive step from the certificate: `η_t = η_max / (1 + κ·σ̂_t/(‖u_t‖ + ε))` with κ = 0.5, ε = 1e-6, η_max = 1.0 < 2/L (L = 1 sector bound). The step shrinks when the measured disturbance is large relative to the control action (ISS noise coupling grows with σ̂), stays bounded in (0, η_max], and vanishes inside the dead zone.
3. Update: `b_{t+1} = b_t − η_t·u_t`, kept in the all-ones-orthogonal slice (bias mean fixed; loads are translation-invariant along 1).
4. **Certificate.** `V(e) = ‖e‖²`. Under the sector bound and `η_t ∈ (0, 2/L)`: `V(e_{t+1}) − V(e_t) ≤ −η(2 − ηL)‖e_t‖² + η²σ(‖w_t‖)` (ISS decrease), giving the ultimate bound `‖e‖_∞ ≤ σ(ŵ)/α_slope` with α_slope the strong-convexity margin of F restricted to the slice (measured, not assumed). The experiment logs predicted vs measured bound ratio per seed (H3).

**Baselines.**
- **B1 sign (aux-loss-free)** [S1]: `b ← b − η_s·sign(ℓ̄_ema − c)`, EMA β = 0.9 on loads, η_s = 0.05 default; η_s ∈ {0.01, 0.05, 0.2} swept in the simulation layer to test H1's Θ(η) amplitude law (log–log slope ≈ 1).
- **B2 phi_balancing (re-implementation)** [S2]: mirror descent on moving-average loads with log-barrier potential on the simplex slice: `b ← b − η_φ·(log ℓ̄_ema − log c)`, η_φ = 0.05. Labelled honestly in the paper as re-implemented from the paper's description (source code not linked in Lacuna).

**Experiment layers.**
- **Layer A — controller simulation (primary).** Frozen router-score distribution calibrated so dense (unbiased) load CV ∈ [0.5, 1.5]; M = 8, top-k = 2, N = 20,000 score draws; controller sees minibatch loads `ℓ̂` at B = 256 tokens/step; T = 2,000 controller steps; 5 seeds per condition. Isolates limit-cycle, convergence, and certificate claims from router training.
- **Layer B — end-to-end MoE training.** FashionMNIST (torchvision; sklearn `load_digits` as documented offline fallback), 20,000-train subset; MoE-MLP: trunk `Linear(784→128)` → MoE-FFN (router `Linear(784→8)` + 8 expert MLPs `128→128→128`, top-2) → `Linear(128→10)`; hidden 128 chosen for the CPU budget; expert outputs computed densely and weighted by top-k gates (identical routing accounting to sparse execution); Adam lr 1e-3, batch 256, 5 epochs; bias controller updated per batch on measured batch load (router drift included as real disturbance); 5 seeds; CPU-only, torch threads = 6.

**Metrics (per run).** Imbalance trajectory `imb_t = max_i ℓ_i / mean_i ℓ_i` per step; steady-state amplitude = (p95 − p5) of `imb_t` over last 50% of steps; final load CV and entropy; (B) final test accuracy and loss; wall-clock latency (s); peak memory (MB, psutil); (A) certified bound vs measured steady-state imbalance (ratio). Bias-chatter diagnostic (relay signature): p95 − p5 of (max_i b_i − min_i b_i) over the last 50% of steps. Reference noise floor: `steady_amp` of `uniform_bias_zero` per seed (paired). Statistics: mean ± sd over 5 seeds, paired-by-seed comparisons.

## Baselines
1. `sign_baseline` — aux-loss-free bias update [S1], η_s = 0.05 (+ η sweep {0.01, 0.2} for H1 law only).
2. `phi_balancing` — mirror descent on log-barrier potential, EMA-smoothed loads [S2], re-implementation.
3. `uniform_bias_zero` — b ≡ 0 (no control); sanity reference for the plant's natural imbalance.
Method: `certified_pid` (C1 above). All conditions share identical score draws, batches, seeds, and capacity target c (uniform, `c_i = k/M`), except where ablations state otherwise.

## Ablations
| Condition | Dead zone δ | Adaptive step η_t | Capacity target | Isolates |
|---|---|---|---|---|
| `certified_pid` | yes (δ from noise floor) | yes | uniform | full method |
| `certified_no_deadzone` | no (δ = 0) | yes | uniform | chattering suppression via dead zone |
| `certified_fixed_step` | yes | no (η = η_max const) | uniform | certificate-driven robustness |
| `certified_unequal_capacity` | yes | yes | c ∝ per-expert capacity | coverage gap left open by [S2] |

Three targeted ablations (≥2 required). Equal-effort rule: identical seeds/batches/plant per condition; only the flagged component changes. Comparison arm: `sign_baseline_unequal_capacity` (B1 under the same unequal targets, Layer A only) enables the head-to-head test of the capacity-coverage claim.

## Citations
Verified via Lacuna MCP (`get_paper --view context`), full metadata in `data/lacuna/proposals_and_sources.json`.
- [S1] Wang, Gao, Zhao, Sun, Dai. *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts.* arXiv:2408.15664. Lacuna: art_66a7c9b5470298c636820b90b50985e4.
- [S2] Chen, Li, Wang, Liao, Li, Liang, et al. *φ-Balancing for Mixture-of-Experts Training.* 2026. Lacuna: art_9d42315864c224ca1628291bfd789533.
- [S3] Hu, Lessard. *Dissipativity Theory for Nesterov's Accelerated Method.* arXiv:1703.08611. Lacuna: art_d08a95b489137077d984091af9f37010.
- [S4] Abate, Ahmed, Giacobbe, Peruffo. *Formal Synthesis of Lyapunov Neural Networks.* IEEE Control Systems Letters, DOI 10.1109/lcsys.2020.3005328 (2021). Lacuna: art_3cdeb59b7ee82c3023a6230ec72b38f8.
- [S5] Zhu, Shi, Wei, Wang, Zhou, Zhang. *Rethinking Convergence in MoE Training: The Role of Routing Sparsity.* 2026. Lacuna: art_8b0220af429d93b06d77b6925f2b8aa1.
- [S6] Shi, Ou, Wei, Zhu, Wang, Chen. *Stable-MoE: Lyapunov-based Token Routing for Edge Inference.* arXiv:2512.06784. Lacuna: art_b2b3615bfdbbd289a44d14aea502e42e.
- [S7] Weiss, Hernandez, Mkhinini, Li, Pal, Larochelle, et al. *Lacuna: A Research Map for ML Problem Formulation.* arXiv:2606.26246. Lacuna: art_8b2f3a69915130cd3360673609b785b6. (mandated citation)
- [S8] Artiles, Weiss, Brinkmann, Rahwan, Schölkopf, Pal, et al. *The Alien Space of Science: Sampling Coherent but Cognitively Unavailable Research Directions.* arXiv:2603.01092. Lacuna: art_49c55e74a96879e152bca9992bb89c89. (mandated citation)
- Hypothesis source: Lacuna hypothesis 1b55ae8b368df195; direction clusters 12391 (Load Balancing for Sparse MoE), 12390 (Mitigating Expert Collapse in Sparse MoE).
- Dataset: FashionMNIST (torchvision); fallback sklearn digits. Lacuna-linked resources noted: ylecun/mnist (HF), google-research/vmoe (codebase).
