# 6G PHY Team — 2027 Work Plan

**Spending dB as watts**

A real-time AI uplink receiver on Aerial is the substrate, not the product. The
differentiation is what only Delta can build: a receiver co-designed with its own radio
unit, its own fronthaul and its own power chain — measured in joules per bit, not
decibels.

| | |
|---|---|
| Baseline | `mdx_alan` @ `9dc2d3e` |
| Measured on | 2× RTX 6000 Ada, XLA |
| Targets | DGX Spark GB10 · RTX 4500 Ada |
| Drafted | 2026-08-11 |

Rendered version (private artifact, same content):
<https://claude.ai/code/artifact/8342e5a3-5184-4a2c-97fe-cce6bb3920ab>
Regenerate it by republishing `docs/2027-work-plan.html`.

> **Status of each part.** §0–§4 are grounded in measurements in this repository and are
> ready to execute. §2 bets are proposals with falsifiable 2027 results attached; IB-1
> carries an explicit Q2 go/no-go and IB-5 is scoped as a spike, so neither is committed
> on the strength of this document alone. §5 (ITRI) is a proposal pending the six open
> items in §5.5.

---

## Contents

- [§0 Where we stand, and the four gaps that define the year](#0-where-we-stand)
- [§1 Quantitative objectives](#1-quantitative-objectives)
- [§2 Where the differentiation is](#2-where-the-differentiation-is)
- [§3 Software artifacts to be delivered](#3-software-artifacts-to-be-delivered)
- [§4 Engineering tasks](#4-engineering-tasks)
- [§4.5 How we use Claude Code on this work](#45-how-we-use-claude-code-on-this-work)
- [§5 Collaboration with ITRI](#5-collaboration-with-itri)
- [§6 Timeline and gates](#6-timeline-and-gates)
- [§7 Risks](#7-risks)

---

<a id="0-where-we-stand"></a>

## §0 Where we stand, and the four gaps that define the year

Everything below is anchored on measurements already in the repository, not on
aspiration. The receiver works and the link gains are real: MDX beats classical LS+LMMSE
by roughly **2 dB** at 8 MU-MIMO users across MCS 9/14/19, at 2.7k parameters. Four gaps
separate that from a prototype worth having.

| | Value | Note |
|---|---|---|
| Link gain, MDX vs LS+LMMSE | **2.0 dB** | 16×8 CDL-C, 8 users, TBLER 1e-2, all MCS |
| MDX model size | **2.7 k params** | vs NRX 1088k — 396× smaller, 66× fewer FLOPs |
| Bandwidth actually benchmarked | **4 PRB** | production carrier is 273 PRB — 68× more |
| Gap to perfect CSI, MCS 9 | **2.4 dB** | 9.40 dB vs 7.03 dB at TBLER 1e-2 |

### Gap 1 — bandwidth (scale)

Every accuracy and latency figure in the repo is at `n_size_bwp = 4` (1.44 MHz), batch 8.
A 100 MHz carrier is 273 PRB. The learned estimators cost time proportional to resource
elements, so the naive extrapolation is brutal: the CNN's 0.630 ms/slot becomes ~43 ms/slot,
against a 0.5 ms slot period at 30 kHz SCS. Nothing in the current stack is within two
orders of magnitude of real time at production bandwidth.

Per-slot channel estimation, linearly extrapolated from measured 4-PRB XLA medians
(RTX 6000 Ada, 8 users, 60 reps) to 273 PRB:

| | Per slot | vs 0.5 ms slot |
|---|---|---|
| Slot period @ 30 kHz SCS | 0.50 ms | — |
| LS/lin classical | 10.4 ms | 21× over |
| CNN estimator (FFT) | 43.0 ms | 86× over |
| MDX estimation loop | 39.4 ms | 79× over |
| ARA estimator | ≈379 ms | 758× over |
| **2027 target, ChEst @ 273 PRB / 32R** | **0.15 ms** | within budget |

Extrapolation, not measurement — closing this out is task WS1-1.

### Gap 2 — runtime (port)

The stack is TensorFlow + Sionna + XLA, driven by `sim_ber`. That is a research harness,
not an L1, and the port to ONNX → TensorRT engines invoked from cuPHY is on the critical
path for both platform programs. The target platform is not the obstacle — GB10 runs
Aerial in real time as an AI-RAN base station — but the *framework* is, and the split is
fixed for the year: training stays on the x86 RTX 6000 Ada machines, and nothing but
TensorRT engines ships to the edge box.

The framework constraint is specific and worth stating precisely, because it is easy to
mis-state in either direction: **there is no CUDA TensorFlow wheel for aarch64** — PyPI's
builds are CPU-only, as recorded in `ARA_CDL_RESULTS.md`. That rules out *training* on the
edge box. It says nothing about inference: cuPHY is CUDA C++ and TensorRT has full aarch64
support, which is why real-time Aerial on GB10 is unaffected. The plan's job is to keep
that boundary clean, not to work around a platform limit that does not exist.

### Gap 3 — coupling and trainability (correctness)

Two measured defects undercut the "one model, any configuration" claim exactly where 2027
needs it:

- **MDX's detector is not estimator-agnostic.** Feeding it a CNN channel estimate works at
  MCS 9 (8.90 dB, better than MDX-full's 9.40) but *diverges* at MCS 14/19 — BLER bottoms
  at 2.3e-2 then rises with SNR. Mechanism is identified: MDX's LMMSE learned its
  `no_eff` scaling against its own CHNN output, and the max-log demapper consumes that
  scaling directly. Mixing estimators requires a joint retrain, not a swap.
- **The 8-user fine-tune NaNs.** The backward pass through `md_rx.py cholesky_inverse`
  fails on a near-singular 8-stream covariance. Forward/eval is fine, so today's 16×8
  results come from weights trained at 4R/2-user and transferred. We cannot currently
  fine-tune at the antenna and layer counts we intend to ship. Fix is known: diagonal
  loading in that inverse.

### Gap 4 — differentiation (strategic)

The three gaps above are engineering. This one decides whether the year is worth doing.
Porting an open model, integrating it into Aerial, and evaluating it over the air is a
pipeline that is *already* being automated, and by 2027 an agent will do most of it from a
specification. A plan whose output is "we integrated the published receiver and measured
2 dB" produces a result any competitor reproduces in a quarter — **2 dB over classical
LMMSE is table stakes by 2027, not a claim.**

Delta's defensible position is not the model. It is that Delta builds the radio unit
(AMSBD), the CU/DU platform (AIRBD), the power supply, and the thermal solution — the whole
chain the receiver sits inside. NVIDIA can instrument the GPU. A stack vendor can
instrument the radio. Only Delta can co-design and measure across every boundary at once.
Every bet in §2 is chosen because it *requires* that ownership, and is therefore hard to
copy and hard to automate away.

This changes the plan's shape rather than adding to it: the commodity layer gets automated
as aggressively as possible (§4.5) precisely *because* it is commoditising — that is what
buys the bench time for §2.

### Measurement hygiene is a first-class deliverable

The repo's own READMEs record three convention errors that made sound work look broken or
overstated: mixing in-chain-difference against standalone latency (a 2× discrepancy, which
reverses the MDX-vs-CNN ranking); scoring MDX-CHNN against LS/lin, an estimate it never
consumes, instead of its own LS/nn input; and quoting LMMSE-estimator curves built from
covariance matrices that are gitignored and no longer exist in the checkout. Every 2027
KPI below therefore ships with its measurement convention pinned (§1.3). This is not
bookkeeping — it is what makes the ITRI and platform-program numbers defensible.

---

<a id="1-quantitative-objectives"></a>

## §1 Quantitative objectives

Two reference operating points make every number comparable. **RefCfg-A** is what exists
today; **RefCfg-B** is what 2027 must hit.

| | RefCfg-A — today's benchmark | RefCfg-B — 2027 target |
|---|---|---|
| Bandwidth | 4 PRB / 1.44 MHz | 273 PRB / 100 MHz |
| SCS / slot | 30 kHz / 0.5 ms | 30 kHz / 0.5 ms |
| Rx antennas | 16 | 32 (validated), 64 (stretch) |
| MU layers | 8 × 1 layer | 8 × 1 layer, 16 stretch |
| MCS | 9 / 14 / 19 | 0–27, table 1 |
| DMRS | type 1, length 2, 4 symbols | type 1, length 1 & 2 |
| Channel | CDL-A…E, TDL-A, 0–3 m/s | CDL/TDL + ITRI measured CIR, 0–120 km/h |
| Runtime | TF 2.15 + Sionna 0.18, XLA, `sim_ber` | TensorRT engine inside Aerial cuPHY |
| Precision | fp32 | fp16 / int8 |

### 1.1 Channel estimation — H from Y

Three learned estimators exist in-tree, all residual refinements with zero-initialised
read-out so an untrained network reproduces LS+interp exactly. Measured NMSE is full-grid
(≈71% of the error mass sits at interpolated REs, which is the right choice — the detector
consumes data REs).

| Metric | Best open-source / in-tree today | 2027 objective | How |
|---|---|---|---|
| NMSE gain over LS/lin @ 0 dB, full grid | +6.60 dB (CNN-FFT, 16×8) | ≥ +8.0 dB at 32×8 | Wider SNR-conditioned training, ITRI measured channels, delay-domain prior retained |
| NMSE vs genie-aided LMMSE interpolator | not measured | within 1.5 dB | Regenerate covariance matrices (WS1-4); adds the missing upper reference |
| Link gap to perfect CSI, TBLER 1e-2, MCS 9 | 2.23 dB (CNN+LMMSE) | ≤ 1.0 dB | Joint estimator+detector training (fixes Gap 3) |
| Same, MCS 19 | not reached (BLER floor 2.3e-2) | ≤ 1.5 dB | LLR scaling retrain; per-MCS calibration head |
| int8 quantisation loss | not measured | ≤ 0.2 dB | QAT + per-channel calibration in TensorRT |
| Per-slot latency, RefCfg-B, RTX 6000 Ada class | ≈43 ms (extrapolated) | ≤ 150 µs | Four-lever budget below |
| Per-slot latency on DGX Spark GB10 | not yet measured | ≤ 300 µs | Compute is ample; **memory bandwidth is the binding constraint** (LPDDR5X vs GDDR6), and the repo shows these kernels are HBM-traffic-bound rather than FLOP-bound. C5 measures the real envelope |
| Compute per slot, RefCfg-B | ≈287 GFLOP (extrapolated) | ≤ 10 GFLOP | DMRS-symbol-only, tap truncation, separable convs |
| Parameters | 12.9 k CNN · 305 k ARA | ≤ 30 k | ARA retained as accuracy reference / distillation teacher only |
| Rx antennas validated | 16 | 32 retrain-free, 64 with one fine-tune | Antenna-axis folding already size-agnostic; needs validation, not redesign |
| Concurrent MU layers | 8 | 8 at full rate, 16 demonstrated | Blocked on the cholesky fix (WS2-1) |

#### The latency ask, decomposed

A 287× time reduction is only credible if it is broken into levers with independent
evidence. It is:

| Lever | Factor | GFLOP/slot after | Evidence / risk |
|---|---|---|---|
| Starting point (measured, extrapolated to 273 PRB / 32R) | — | 287 | 17 GFLOP per batch-8 at RefCfg-A, scaled ×68.25 ×2 |
| Infer at DMRS symbols only; interpolate/predict in time | 3.5× | 82 | 4 of 14 symbols carry pilots. Low risk — the time axis is already handled classically in the baselines |
| Delay-domain truncation to first ~16 of 48 taps | 3× | 27 | The FFT variant already shows the delay prior helps (+1.1 dB below 8 dB SNR) at ~1% of cost; truncation is the same prior, exploited |
| Depthwise-separable convs, feature width 32→16 | 3× | 9 | Accuracy risk — must be validated against the ≥+8 dB NMSE target, not assumed |
| fp32 → int8 TensorRT, fused kernels, no TF launch overhead | ≈4× time | 9 | No FLOP change; ~2× from precision, ~2× from removing per-op launch and HBM round-trips (repo already shows standalone-vs-fused is ~2×) |
| **Result** | **≈290×** | **9** | ≈130 µs at 40% utilisation of RTX 6000 Ada int8 — meets the 150 µs target with margin |

> **Decision to take in Q1 — ARA does not go into the prototype.** At 5.55 ms/slot for
> 4 PRB it extrapolates to ~379 ms/slot at RefCfg-B — 760× the slot period — and its 305k
> parameters buy no measured advantage over the 12.9k CNN at 16×8. Keep it as an accuracy
> ceiling and as a distillation teacher; do not spend porting effort on it. This closes a
> line of work, so it needs an explicit call rather than quiet neglect.

### 1.2 Receiver processing — X from Y

| Metric | Today, measured | 2027 objective | How |
|---|---|---|---|
| Gain over LS/lin + LMMSE, TBLER 1e-2, 8 users | 1.26 / 3.25 / 1.10 dB (MCS 9/14/19) | ≥ 2.0 dB at every MCS 0–27 | Retrain at 32R/8-layer once WS2-1 lands |
| Gap to perfect-CSI LMMSE | 2.37 / 1.72 / 2.11 dB | ≤ 1.0 dB (MCS ≤14), ≤ 1.5 dB (MCS >14) | Joint ChEst+detector training; 2-iteration CGNN if budget allows |
| Gain retained after int8 | n/a | ≥ 1.5 dB, loss ≤ 0.2 dB | QAT; keep LMMSE solve in fp32/fp16 |
| Robustness: CFO, timing offset, 120 km/h | 0–3 m/s only | no divergence; ≤ 0.5 dB degradation vs matched | Impairment sweep added to the regression suite |
| Site-specific fine-tune gain, ITRI measured channels | not attempted | ≥ 0.5 dB over CDL-trained weights | ITRI CIR dataset + AODT scenario (§5) |
| Post-LS → LDPC, per slot | 0.37 ms XLA GPU @ RefCfg-A; 344 ms CPU | ≤ 250 µs @ RefCfg-B | TensorRT; LDPC stays in cuPHY, unchanged |
| Total AI-L1 uplink budget per slot | not defined | ≤ 400 µs (ChEst + detector), 1 GPU | Leaves margin inside the 0.5 ms slot for cuPHY's own stages |
| Cell throughput sustained | none — offline only | ≥ 1.2 Gbps peak UL, 100 MHz TDD, 8 layers | RTX 6000 Ada class, 2 carriers/GPU |
| Throughput on GB10 (edge PoC) | n/a | 1 × 100 MHz, 8 layers — full RefCfg-B | GB10 is a proven real-time Aerial platform, so it targets the full configuration; C5 establishes where it actually saturates |
| Parameters / FLOPs | 2.7 k · 6.0 GFLOP @ 16×4 | ≤ 10 k · ≤ 40 GFLOP @ RefCfg-B | FLOP convention must be restated at RefCfg-B (WS1-1) |
| HARQ deadline compliance | not evaluated | 99.99% of slots inside budget, 1-hour soak | Tail latency, not mean — the metric that decides shippability |

**Differentiating metrics — see §2**

| Metric | Today | 2027 objective | How |
|---|---|---|---|
| Energy per correctly-received bit, PA→RU→fronthaul→GPU→cooling | never measured, by anyone | ≥ 25% lower than classical at matched throughput | IB-4. Requires instrumenting the whole chain — the one measurement only Delta can make |
| Uplink fronthaul bits per slot at 32R | raw IQ + eCPRI compression | 4–8× reduction at ≤ 0.2 dB BLER cost | IB-1. Learned RU-side encoder co-trained with the DU receiver |
| Gain from RU-signature conditioning on Delta hardware | RU modelled as ideal | ≥ 0.7 dB over the impairment-blind model | IB-2. Per-unit factory calibration as a model input |
| Transfer penalty on non-Delta hardware | n/a | measured and published — the moat, quantified | IB-2. A number that goes in a bid response |
| Estimator swap penalty, MCS 0–27 | diverges at MCS ≥14 | ≤ 0.2 dB for any calibrated estimator | IB-3. Learned per-RE uncertainty as the module contract |
| Unsupervised recovery on an unseen site | n/a | ≥ 0.5 dB within 1 h of live traffic, no dataset | IB-5. CRC-gated online adaptation |

### 1.3 What open source can do today — and where each stops

| Asset | Status | What it gives us | Where it stops |
|---|---|---|---|
| NVIDIA Neural-Rx (NRX) | open | Standard-compliant neural PUSCH receiver; a documented real-time Aerial demonstration exists | 1088 k params / 397.6 GFLOP at 16×4 — 396× MDX. Too heavy for an edge budget |
| MDX (this repo) | in-tree | 2.7 k params, ≈2 dB over classical at 8 users, size-agnostic across BW/users/MCS | Research runtime only; 8-user fine-tune NaNs; detector not estimator-agnostic |
| pyAerial `channel_estimation` CNN | open | The recipe our 12.9 k delay-domain CNN is ported from; best cost/accuracy in-tree | No MU-MIMO scaling study, no quantisation path, single-cell |
| ARA (Wei et al.) | in-tree | Frequency–space attention; useful accuracy ceiling | 305 k params, 36× LS/lin latency. Not deployable — see §1.1 decision |
| MMNet / OAMPNet2 | in-tree | Detector-only baselines for the comparison matrix | Per-MCS weights (`*_mcs0/1/2_*`) — not configuration-agnostic, so not shippable |
| Sionna 0.18 / 0.19 | open | Link-level truth, CDL/TDL, `sim_ber`; our whole training pipeline | Not real-time, not fronthaul-attached |
| OAI / srsRAN | open | L2/L3 for both test stacks; nFAPI split | No AI PHY; needs integration work against Aerial L1 |
| Aerial cuBB / cuPHY, AODT | licensed | The only credible real-time path; TensorRT hooks; digital-twin scenarios | Not open source. RTX 4500 Ada support position is a live item (§7) |
| DeepRx, SoftBank unified transformer | paper only | Architecture ideas for the 2028 roadmap | No weights, no code |

#### Measurement conventions, pinned

Every KPI above is reported under these rules. They are enforced by the regression harness
(WS1-2), not by convention.

- **Latency is in-chain** — measured as the difference of two compiled pipelines, warmed
  up, with a device sync per repetition, median of ≥60 reps. Standalone per-layer numbers
  may be reported alongside but never in the same ranking table.
- **NMSE is full-grid**, and every learned estimator is scored *against its own front end*
  (LS/nn for MDX-CHNN, LS/lin for CNN) as well as against a common LS/lin reference. Both
  columns ship.
- **BLER tables report the curve minimum and its SNR**, not only SNR-at-target. A minimum
  at mid-SNR is the signature of a diverging curve, and "not reached" hides it.
- **Covariance provenance is recorded.** LMMSE-estimator curves cite the
  `compute_cov_mat.py` run that produced them, including the deliberate UMi statistics
  mismatch, so they are never quoted as an MMSE upper bound.
- **No figure enters a report without a results file in the repo.** See §4.5.

---

<a id="2-where-the-differentiation-is"></a>

## §2 Where the differentiation is

Five bets. Each is selected against one test: *does it require owning the radio unit, the
compute platform and the power chain together?* If a competitor with a third-party RU or a
third-party DU could reproduce it from a paper, it is not a moat — it is a publication, and
it is scheduled as one.

The organising thesis is **IB-4**. A receiver that wins 2 dB has, in Delta's hands, won a
budget it can spend: less UE transmit power, fewer powered antenna branches, less PA
backoff, lower inference precision. Reporting decibels puts Delta on a leaderboard the
incumbents already own. Reporting joules per correctly-received bit creates a leaderboard
where Delta's manufacturing base *is* the advantage.

**Two axes, rated separately.** *Novelty* asks whether the mechanism is new — the thing a
paper or a competition entry rests on. *Moat* asks whether a competitor can copy it — the
thing a bid rests on. They come apart, and collapsing them into one "how good is this bet"
score is how a measurement rig gets sold as an invention. Ratings below are deliberately
unflattering where they should be, and §2.7 records which parts of this plan are explicitly
*not* innovation.

| Bet | Novelty | Moat | Claim | What is actually new vs adjacent literature |
|---|---|---|---|---|
| **IB-1** Task-oriented fronthaul | **med-high** | **highest** | Co-train an RU-side encoder with the DU-side receiver so the fronthaul carries what the receiver needs, not raw IQ | The *method class* is not new — learned CSI feedback compression (CsiNet family) and deep JSCC / goal-oriented coding are active literatures. What is open: the **rate–BLER frontier for uplink fronthaul when the decoder is a neural receiver rather than a reconstruction loss**, at slot rate, in RU FPGA, with standards-compatible fallback. Risk of collapsing to "learned quantiser beats block floating point by 2×", which is incremental |
| **IB-2** RU-signature conditioning | **low** | high | Condition the receiver on a per-unit calibration embedding of Delta's own radio | **Little, as stated.** Impairment-aware learning and per-branch calibration are classic RF engineering; conditioning a network on metadata is standard practice. This is good product engineering with a strong moat, not a technical contribution. The publishable version is narrower and sharper: **few-shot cross-unit generalisation** — adapting to an *unseen* radio from its calibration vector alone, with no retraining. That is a claim about generalisation, and it is falsifiable |
| **IB-3** Uncertainty propagation | **high** | low — copyable once published | Replace the scalar `no_eff` with a learned per-RE estimate covariance that the detector and demapper consume | The only bet defensible as a research contribution without qualification. Narrowing, honestly: uncertainty-aware detection is *not* new (EP/EM detectors, error-propagation analysis in estimation). What is open is **calibrated per-RE uncertainty as an interface contract** that makes estimators plug-replaceable inside a model-driven receiver. That is a narrower claim than "we made the receiver Bayesian", and it is the one the evidence supports |
| **IB-4** Joules per bit | **lowest, as written** | high | Measure energy per correct bit across PA, RU, fronthaul, GPU and cooling, and build the loop that converts receiver gain into power saved | **Nothing, as written — a metric and a rig are instruments, not inventions.** Antenna muting, UE power control, PA backoff and precision scaling are all known. Two real contributions live *inside* it and are called out below: the **margin-allocation control problem** and the **nested-precision receiver**. Still the right organising thesis; just not the answer to "what did you invent" |
| **IB-5** CRC-supervised adaptation | **medium** | medium | Adapt in a live cell with no labelled data: a CRC-passed transport block re-encodes to the exact transmitted symbols, hence a near-exact channel label | Decision-directed estimation is classic and MDX already does data-aided LS in-slot. The free-exact-labels property is genuinely underexploited, but the research content is the problem it creates: **CRC-passed blocks are a biased sample** — see below. Named and addressed, this is a paper; unaddressed, it is a trick |
| **IB-6** Proxy metrics for embedded estimators | **med-high** | low | Establish what a channel estimator inside a learned receiver should actually be scored on, since NMSE demonstrably is not it | Comes straight out of a measured anomaly in this repo, not from a research agenda — see below. Cheapest bet in the portfolio and more clearly novel than IB-2 or IB-4 |

### IB-1 · Task-oriented fronthaul (big swing, Q2 go/no-go)

Fronthaul is the wall that massive MIMO actually hits. 7.2x uplink bandwidth scales with
antenna count, so 32R and 64R are a fronthaul problem before they are a compute problem —
and every vendor pays it in raw IQ plus a fixed, task-blind compression. The receiver,
though, does not need raw IQ. It needs whatever representation maximises post-decoder BLER.
So learn the representation: a small encoder in the RU FPGA, the receiver as the decoder,
co-trained end to end with the BLER objective.

**The seed is already measured.** The delay-domain CNN shows the channel concentrating into
roughly 16 of 48 taps, and that the transform costs ~1% of estimator latency while buying
up to 1.1 dB below 8 dB SNR. A truncated delay-domain representation is already close to
lossless in-tree — that is a compression result hiding in an accuracy experiment, and it is
the natural starting architecture.

> **The objection, and the answer.** A proprietary fronthaul representation breaks the
> multi-vendor promise that O-RAN exists to deliver, and a bid that requires Delta RU *and*
> Delta DU is a narrower bid. Two mitigations, both required before this is funded past the
> Q2 gate: ship it as a *negotiated optional mode* that falls back to standard compression
> when the peer does not advertise it; and take the method to O-RAN WG4 through ITRI (J10)
> so the moat becomes first-mover advantage on a standard rather than a lock-in that
> procurement rejects.

### IB-2 · RU-signature conditioning (fund now)

Every published AI receiver treats the radio as ideal and learns the channel. In reality
the received signal carries the radio's fingerprint: per-branch gain and phase error, I/Q
imbalance, PA nonlinearity, branch-to-branch crosstalk, and the drift of all of it with
temperature — which Delta also controls. A model that is *told* its own radio's calibration
vector can learn the joint hardware-and-channel distribution instead of averaging over an
imagined ideal one.

The commercial consequence is the interesting part. The model becomes better on Delta
hardware specifically, and the *transfer penalty on a competitor's radio is a number Delta
can measure and publish*. That number is the moat, made legible in a bid response. The
technical risk is low: nothing in the repo models impairments at all, so this is greenfield,
and the estimators' zero-initialised read-out means an impairment-conditioning input
degrades gracefully to today's behaviour if it learns nothing.

Dependency: AMSBD must expose per-unit factory calibration data through the M-plane and
agree a schema (extends D3). That is a small firmware ask with a large payoff, and it should
be raised in Q1 while B2 is being designed rather than retrofitted later.

**Do not oversell this one.** Rated *low* novelty above, and that rating is correct:
conditioning a network on hardware metadata is standard practice, and per-branch calibration,
I/Q imbalance and PA nonlinearity are decades-old RF engineering. IB-2 earns its place on the
moat axis, not the novelty axis. There *is* a publishable claim available inside it, and it is
worth aiming at deliberately rather than discovering by accident: **few-shot cross-unit
generalisation** — a conditioning path (FiLM-style modulation, or a hypernetwork over the
calibration vector) that adapts to a radio it has never seen from that unit's calibration data
alone, with no gradient steps. That is a generalisation claim, it is falsifiable, and it is
also the more valuable product behaviour: it means a new RU off the line works well
immediately instead of needing a per-unit training run.

### IB-3 · Uncertainty propagation (fund now)

This one converts the plan's most awkward defect into its most publishable result. The repo
measured that a CNN estimate fed to MDX's detector *beats* MDX at MCS 9 (8.90 vs 9.40 dB)
and then diverges at MCS 14/19, with BLER bottoming at 2.3e-2 and rising with SNR. The
diagnosis is precise: MDX's LMMSE learned a scalar `no_eff` against its own CHNN output,
the max-log demapper consumes that scalar directly, and mis-scaled LLRs cost far more at
64-QAM than at QPSK.

Read that as a finding rather than a bug and it says something real: the receiver works
because the estimator tells the detector how much to trust it — and it breaks because that
channel of communication is a single scalar fitted to one estimator. Widen it. Have every
estimator emit a *calibrated per-RE (and per-layer) uncertainty*, and have the detector and
demapper consume it as their noise model. The coupling defect disappears, modularity comes
for free, and the result is a principled contribution: uncertainty as the interface contract
in a model-driven receiver. Calibration is itself the measurable claim — predicted variance
against realised error, not just BLER.

It also pays for itself twice: this *is* WS2-2, which the plan must do regardless to reach
MCS 0–27.

**State the claim narrowly.** Uncertainty-aware detection is not new — expectation-propagation
and EM-based detectors consume estimate uncertainty, and error propagation from channel
estimation into detection has a long literature. Claiming "we made the receiver Bayesian"
invites an easy dismissal. The defensible claim is the interface: *a calibrated per-RE
uncertainty as the contract between estimation and detection, which makes estimators
plug-replaceable inside a model-driven receiver.* Two consequences follow that a reviewer can
check independently of BLER — the calibration itself (predicted variance against realised
error) and the swap penalty across MCS 0–27.

### IB-4 · Joules per bit — the flagship (organising thesis)

A receiver gain is a currency, and everyone currently banks it as reach. Delta should spend
it, and be the company that measures the exchange rate. Four conversions, all available
because Delta owns the hardware at both ends:

- **UE transmit power.** 2 dB of receiver gain is 2 dB the UE need not transmit — battery
  life on the device side, interference reduction on the network side.
- **Antenna-branch muting.** Power down RF branches when the link can afford it. *The
  enabling property is already measured:* MDX is size-agnostic across receive antennas —
  trained at 4R, it generalises directly to 16R with no retrain. So the receiver already
  tolerates a changing antenna count; what is missing is the RU firmware hook and the
  control policy. This is the cheapest large energy win in the plan.
- **PA backoff and RU thermal envelope.** Delta's own domain, and the largest term in cell
  power.
- **Inference precision and depth as controlled variables.** One set of weights with nested
  precision / early exit, scheduled against SINR headroom and thermal budget: cheap
  inference on easy slots, full depth only when the channel demands it. The §1 four-lever
  latency budget is, read differently, a power budget.

The deliverable that makes this commercially real is **a calibrated end-to-end energy
measurement rig and a published methodology** covering PA, RU, fronthaul, GPU and cooling,
with joules per correctly-received bit as the headline. Whoever defines that measurement
defines the comparison, and a competitor cannot answer it without the hardware chain to
instrument. New metric, new leaderboard — and it is the leaderboard Delta's brand already
sits on.

But be clear about what that is: **the rig is an instrument, not an invention.** Two genuine
technical contributions live inside IB-4, and they are what to put in a paper:

- **The margin-allocation problem.** A receiver's SINR margin can be spent across four
  *coupled* actuators — UE transmit power, number of active antenna branches, PA operating
  point, inference precision — under a hard per-slot deadline and a thermal constraint, where
  the receiver's own accuracy is itself a function of the actions taken. That last clause is
  what makes it interesting and not a standard resource-allocation problem: the constraint
  set moves when you act on it. As far as we know this has not been formulated for AI-RAN.
  The rig is what makes it measurable; the formulation and the policy are the contribution.
- **The nested-precision receiver.** One weight set serving several compute budgets
  (matryoshka-style nested precision, or early exit), with the budget selected per slot from
  channel difficulty, under a hard real-time deadline. Early exit is known in general; a
  receiver that trades accuracy for joules *within a slot deadline*, on one set of weights,
  is an architecture claim worth making.

### IB-5 · CRC-supervised online adaptation (2028, with a Q4 spike)

Site-specific fine-tuning is established in the literature (the ETH and DeepSig references
in-tree). Doing it *online, unlabelled, inside an edge power envelope* is not. The trick is
that a RAN generates its own labels for free: when a transport block passes CRC, re-encoding
and remodulating it recovers the exact transmitted symbols, and therefore a near-exact
channel realisation — a supervised target with no dataset, no annotation and no backhaul.
Gate updates on CRC success, bound them by the thermal headroom IB-4 is already measuring,
and the receiver improves at every site it is installed in.

MDX already forms a data-aided LS estimate from `x_hat` within a slot, so the mechanism
exists; this promotes it from within-slot inference to across-slot learning with a
correctness gate. Scoped as a Q4 spike — the CRC-label harness and an offline proof that the
labels are good enough — with the online loop as a 2028 objective.

**The research content is the problem the labels create, not the labels.** CRC-passed blocks
are a **biased sample**: they are the easy slots — high SINR, favourable channel, low
interference. Adapting only on successes therefore pulls the model *away* from precisely the
regime you most want to improve, and a naive implementation will look like it is working
(loss falling, labels clean) while degrading tail performance. Two routes, and picking
between them on measured evidence is the contribution:

- importance-weight the CRC-passed samples by predicted difficulty, so hard-but-decoded
  slots dominate the gradient;
- extract partial information from *failed* blocks — HARQ retransmission combining gives a
  later-decoded block that retroactively labels the earlier failed transmission, which
  recovers exactly the hard samples the CRC gate discards.

The second is more interesting and is unique to a RAN, because the retransmission protocol
hands you delayed ground truth for the slots you got wrong. The Q4 spike must report the
bias magnitude, not just label accuracy — an offline proof that ignores selection bias proves
the wrong thing.

### IB-6 · What should an embedded estimator be scored on? (fund now, cheapest bet here)

This one is not a research agenda looking for evidence; it is evidence looking for a
research question. `eval_16x8_cdlc/README.md` records the anomaly plainly: **MDX delivers
the best BLER at MCS 14/19 while having the worst estimator NMSE of the three learned
estimators.** The reason is understood — the CHNN is trained end to end, not to minimise
MSE — and the README already draws the right conclusion in one line: "none of this predicts
link performance."

That line is an open problem stated as a footnote. Everyone in this field, including this
repo, evaluates channel estimators by NMSE. If NMSE does not rank estimators the way the
link does, the field is optimising and selecting on the wrong quantity, and the plan's own
§1.1 NMSE targets inherit that flaw. The question: **what is the right proxy metric for a
channel estimator embedded in a learned receiver?** Candidates worth testing, all cheap with
the existing ablation harness:

- error *projected onto the detector's sensitivity* — weight estimation error by how much the
  equaliser output moves, rather than treating all REs equally;
- post-equalisation SINR or LLR-fidelity rather than channel-domain error;
- a rank-correlation criterion: score a candidate metric by how well it reproduces the BLER
  ordering across estimators, MCS and SNR. That makes "is this metric any good" itself
  measurable.

Why it belongs in the portfolio: the marginal cost is close to zero — the estimators, the
ablation receiver and the sweeps all exist, and the anomaly is already measured. Novelty is
med-high because it is a metric-validity result with a concrete counterexample behind it,
which is the kind of finding that gets cited. Moat is low: it is pure publication value, no
hardware entanglement. It also has direct internal utility — if a better proxy exists, WS2-4's
slimming decisions and every estimator comparison in §1.1 should be made against *that*, not
against NMSE.

Rated honestly: this is the bet most likely to produce a paper and least likely to produce a
bid advantage. It is funded because it is nearly free and because it may invalidate a metric
the rest of the plan leans on — which is worth knowing early rather than late.

### 2.6 Portfolio decision, and what pays for it

Five bets on top of six workstreams and two test stacks is over-subscribed. Being explicit
about the sequencing is part of the plan:

| Bet | Decision | Rationale | Gate |
|---|---|---|---|
| IB-3 | fund, Q1–Q2 | Is WS2-2. Must be done to reach MCS 0–27 regardless; the innovation is the framing and the calibration metric, so the marginal cost is close to zero | Q2 |
| IB-2 | fund, Q2–Q3 | Needs calibration data, not new science. Best moat-per-engineer in the portfolio. Only external dependency is an AMSBD firmware ask, raised in Q1 | Q3 |
| IB-4 | fund as flagship, all year | Reframes every other result and is the one claim that is Delta's by construction. The rig is built in Q2 so that Q3/Q4 results are reported in joules from the start, not retrofitted | Q2 rig, Q4 result |
| IB-1 | fund the feasibility study; Q2 go/no-go | Highest ceiling, highest cost, and carries a real interop objection. Q1–Q2 is an offline study on captured IQ; committing AMSBD FPGA effort requires passing the gate *and* an agreed interop strategy | Q2 |
| IB-5 | Q4 spike only | Offline proof that CRC-derived labels are good enough **and quantification of the selection bias**. Online loop deferred to 2028 — it needs a stable L1 first | Q4 |
| IB-6 | fund, Q1–Q2 | Nearly free: the estimators, ablation receiver and sweeps all exist, and the anomaly is already measured. May invalidate a metric §1.1 leans on, which is worth knowing early | Q2 |
| — | **literature check first** | Novelty claims for IB-1, IB-3, IB-5 and IB-6 are currently asserted from recollection, not verified against the venues. A published claim of novelty that turns out to be a re-derivation costs more credibility than the result gains. WS7-10, Q1, before any external claim | Q1 |

What gives, to pay for it:

- **ARA porting** — already cut (§1.1). Retained only as IB-3's calibration reference and a
  distillation teacher.
- **64R / 16-layer** — moves to 2028. 32R validated is enough to prove the scaling claim;
  64R is a demonstration, not a differentiator.
- **AMSBD conformance suite** — narrowed to the clause set AMSBD ranks highest, rather than
  full coverage. This is a scope call AMSBD makes, not us.
- **The commodity layer runs on maximum automation.** Porting, wiring, sweeps, plots,
  drivers, bring-up scripts, log triage — all of §4.5. Not because it is unimportant, but
  because it is exactly the work that is being automated away, and every hour reclaimed
  there funds §2.

> **What we stop claiming.** "≈2 dB over classical LS+LMMSE" is the entry ticket, and by
> 2027 it will be reproducible from a public checkout in a quarter. It stays in the plan as
> a regression target, not as a headline. The claims that go in a bid, a paper or a
> competition entry are the four that a competitor cannot answer without Delta's hardware:
> **joules per correctly-received bit**, **fronthaul bits per slot at matched BLER**,
> **transfer penalty on foreign radios**, and **estimator-swap penalty across MCS 0–27**.

### 2.7 What in this plan is explicitly *not* innovation

Recorded so it never gets presented as such. By volume this is most of §3 and §4, and that is
fine — it is the substrate the bets stand on. It is not the differentiator.

| Item | What it actually is |
|---|---|
| Four-lever estimator slimming (WS2-4) | Competent engineering. DMRS-symbol-only inference, delay-tap truncation and separable convolutions are all established moves |
| Cholesky diagonal loading (WS2-1) | A bug fix. Necessary, not novel |
| TensorRT port and cuPHY plugin (WS3-1/3-2/3-3) | Integration |
| Both test stacks (WS4, WS5) | Integration and test engineering. Valuable to AMSBD and AIRBD; no research content |
| Quantisation-aware training (WS2-5) | Standard practice |
| The energy measurement rig itself (D4) | An instrument. The innovation is the margin-allocation problem it enables, not the rig |
| RU impairment modelling as such (IB-2 base case) | Classic RF engineering. Only the few-shot cross-unit generalisation variant is a claim |
| "≈2 dB over classical" | Table stakes by 2027 |

Two rules follow. Nothing in this table appears in a novelty claim, a paper abstract or a
competition entry. And a literature check (WS7-10) clears IB-1, IB-3 and IB-6 *before* any of
them is described publicly as new — the novelty ratings in §2 are currently asserted from
recollection, which is not evidence.

---

<a id="3-software-artifacts-to-be-delivered"></a>

## §3 Software artifacts to be delivered

Four streams. **A** is the Aerial prototype — the shared technical core. **B** and **C** are
the test stacks the two platform departments need from us. **D** is the infrastructure that
makes A–C defensible.

> **Platform assignment.**
> **AIRBD — edge AI-RAN CU/DU PoC → DGX Spark GB10.** GB10 runs Aerial in real time as an
> AI-RAN base station, so the platform is proven and this is an integration exercise rather
> than a bet. One constraint remains and it is about the *framework*, not the platform:
> there is no CUDA TensorFlow wheel for aarch64, so training happens off-box on the RTX 6000
> Ada machines and GB10 runs TensorRT engines only. Since cuPHY is CUDA C++ and our
> inference path is TensorRT, the two facts do not conflict — but a TF dependency must never
> creep into the deployment path.
> **AMSBD — O-RU end-to-end verification → RTX 4500 Ada workstation.** x86 + PCIe, which is
> what a 7.2x fronthaul NIC and Aerial's DPDK path need. This stack is a *test instrument*:
> correctness, reproducibility and reporting matter more than AI performance, and it does
> not need the full AI receiver to do its job.

### Stream A — Aerial-based MDX prototype

| ID | Artifact | Specification | Acceptance | Due |
|---|---|---|---|---|
| A1 | ONNX export + TensorRT engine builder for the learned estimator and the CGNN core | Deterministic export from TF/Keras; fp32/fp16/int8 engines; shape profiles for 4/52/106/273 PRB × 16/32R × 1–8 layers; versioned engine cache keyed on config hash | Bit-comparable to TF fp32 within 1e-4 NMSE; engine build reproducible from a clean checkout | Q1 |
| A2 | cuPHY channel-estimation plugin | Replaces the classical ChEst stage in the Aerial PUSCH pipeline behind a config flag; C++ wrapper, GPU-resident I/O, no host round-trip; falls back to classical on engine load failure | Runs a full PUSCH slot in cuBB; ≤ 150 µs at RefCfg-B; classical fallback exercised in test | Q2 |
| A3 | MDX detector integration (neural LLR path) | CGNN core + LLR read-out inside cuPHY, feeding the existing LDPC decoder unchanged; per-MCS `no_eff` calibration table | ≥ 2.0 dB over classical in the Aerial loop; HARQ deadline met in 99.99% of slots | Q3 |
| A4 | pyAerial training + data-generation pipeline | Replaces the Sionna-only path for production weights: pyAerial-generated datasets, TFRecord/HDF5 schema, SNR/MCS/velocity stratification, ITRI measured CIR ingestion | Reproduces the Sionna-trained NMSE within 0.3 dB, then exceeds it on measured channels | Q2 |
| A5 | AODT digital-twin scenario for site-specific fine-tune | One indoor and one urban-macro scenario matched to the ITRI test site; exports CIR in the A4 schema | Fine-tuned weights beat CDL-trained by ≥ 0.5 dB on ITRI measured data | Q4 |
| A6 | Model zoo + weight registry | Replaces filename-convention discovery with a manifest: config hash, training provenance, measured KPIs, engine artefacts, git SHA | Any published figure resolves to one manifest entry | Q1 |

### Stream B — test software stack for AMSBD (O-RU end-to-end verification)

| ID | Artifact | Specification | Acceptance | Due |
|---|---|---|---|---|
| B1 | CU/DU test host — fronthaul bring-up | O-RAN 7.2x Cat-A/B C/U-plane termination on RTX 4500 Ada + ConnectX; PTP/SyncE (LLS-C1/C3); TDD pattern config; delay management T2a/Ta3 windows configurable and logged | Sustained C/U-plane with the AMSBD O-RU, zero late-packet events over 1 hour | Q1 |
| B2 | M-plane configurator | NETCONF/YANG client for the O-RU: carrier config, TX power, beam tables, alarm and PM subscription; version-pinned YANG model set | Full config-and-verify cycle from a single declarative file | Q2 |
| B3 | RU conformance test suite | Automated cases: UL noise floor, EVM, per-branch gain/phase imbalance, PRACH detection, TDD switching, C/U timing, throughput/BLER vs attenuation. Each case declares its pass window and its O-RAN/3GPP clause reference | Full suite unattended in ≤ 4 h; machine-readable report per run | Q2–Q3 |
| B4 | IQ capture, replay and golden-vector tooling | Fronthaul-tap capture to file; deterministic replay into the L1 for regression without the RU present; golden vectors for each conformance case | A recorded RU fault reproduces offline, bit-identically | Q3 |
| B5 | Test report generator | One HTML/PDF report per run: pass matrix, measured-vs-window plots, RU firmware and stack SHAs, environment capture | Accepted by AMSBD as verification evidence without manual rework | Q3 |

### Stream C — test software stack for AIRBD (edge AI-RAN CU/DU PoC)

| ID | Artifact | Specification | Acceptance | Due |
|---|---|---|---|---|
| C1 | GB10 platform bring-up guide + provisioning scripts | Reproducible install: driver/CUDA/DOCA stack, cuBB, TensorRT, hugepages, core pinning, isolated CPUs, thermal and power policy. aarch64-specific pitfalls documented (no CUDA TF) | Bare box to running L1 in under a day, from the script | Q1 |
| C2 | End-to-end AI-RAN PoC stack | Aerial L1 (with A2/A3) + OAI or srsRAN L2/L3 over nFAPI; 5GC (open-source core or emulator); COTS-UE and UE-emulator attach; 1 × 100 MHz TDD | Multi-UE attach, sustained UL throughput at target, AI receiver enabled, 24 h soak without restart | Q3 |
| C3 | AI-on/off A–B test harness | Same traffic, same channel emulation, classical vs AI ChEst/detector; captures throughput, BLER, latency tail, GPU utilisation, power | Reproduces the ≥ 2 dB lab gain as a measurable throughput or coverage delta on real hardware | Q3 |
| C4 | KPI telemetry and live dashboard | Per-slot L1 timing histograms, deadline misses, per-UE BLER/MCS, GPU/power; exportable for demos | Deadline-miss rate visible in real time; a demo runs unattended | Q4 |
| C5 | Capacity and stress profile | How many carriers, layers and UEs fit on GB10 and on an RTX 6000 Ada reference, with the failure mode at each limit | Published envelope AIRBD can size hardware against | Q4 |

### Stream D — shared infrastructure

| ID | Artifact | Specification | Due |
|---|---|---|---|
| D1 | Regression and benchmark harness | The repo's first real test suite. Extends `verify_ara_cdl.py`: identity-at-init, weight-transfer hit counts, three-place wiring check, NMSE/BLER/latency goldens with tolerances, convention enforcement from §1.3. Runs nightly on the RTX 6000 Ada box | Q1 |
| D2 | Reference KPI report, auto-generated | One command regenerates every table and figure in §1 from results files, with git SHA and environment stamped in. Becomes the ITRI and platform-review pack | Q2 |
| D3 | Dataset and interface specifications | Versioned schemas: measured-CIR tensor layout and metadata (§5), test-report schema, engine manifest, **RU per-unit calibration vector (IB-2)**. Contracts with ITRI and with both departments | Q1 |
| D4 | **End-to-end energy measurement rig** (IB-4) | Calibrated instrumentation and published methodology for joules per correctly-received bit: PA and RU DC input, fronthaul, GPU board power, cooling. Time-aligned with per-slot L1 telemetry so energy attributes to traffic | Q2 |
| D5 | **Fronthaul IQ corpus** (IB-1) | Captured 7.2x uplink IQ from the AMSBD O-RU across channels, loads and antenna counts — the training set for the learned fronthaul codec, and reusable as B4 replay material | Q2 |

---

<a id="4-engineering-tasks"></a>

## §4 Engineering tasks

Seven workstreams. WS1 and WS2 must land in Q1 — everything else depends on trustworthy
measurement and a trainable model.

### WS1 — Measurement foundation (critical path)

| ID | Task | Exit criterion | Q |
|---|---|---|---|
| WS1-1 | Re-benchmark every estimator and receiver at RefCfg-B bandwidth (52/106/273 PRB) and 16/32R; publish measured — not extrapolated — latency and FLOP tables under one documented counting convention | The §0 latency table replaced by measurements | Q1 |
| WS1-2 | Build D1: regression harness with goldens and tolerances; wire the §1.3 conventions in as assertions | Nightly run, red on a real regression | Q1 |
| WS1-3 | Add curve-minimum reporting and divergence detection to every plot script | No "not reached" without a minimum next to it | Q1 |
| WS1-4 | Regenerate the LMMSE covariance matrices; add a genie-statistics variant as a true MMSE upper bound; record provenance in the manifest | `baseline_lmmse_*` reproducible from a clean checkout | Q1 |
| WS1-5 | Impairment sweep: CFO, timing offset, velocity to 120 km/h, antenna correlation | Robustness rows in §1.2 populated | Q2 |

### WS2 — Model correctness and scale (critical path)

| ID | Task | Exit criterion | Q |
|---|---|---|---|
| WS2-1 | Add diagonal loading to `md_rx.py cholesky_inverse`; make the 8-user fine-tune numerically stable; verify gradients at 8 and 16 layers | 3k-step fine-tune at 16×8 completes without NaN and improves on transferred weights | Q1 |
| WS2-2 | Joint estimator+detector training so the detector is not tied to one front end — **superseded by WS7-1**, the per-RE uncertainty interface is the better version of this fix, so it is done once, there | CNN-fed MDX no longer diverges at MCS 14/19 | Q2 |
| WS2-3 | Train and validate at 32R/8-layer, then 64R/16-layer; confirm or refute the retrain-free scaling claim at each step | §1.1/§1.2 antenna rows met, or the limit documented | Q2 |
| WS2-4 | Slim the estimator per the four-lever budget: DMRS-symbol-only inference, tap truncation, separable convs — each validated against the NMSE target before the next is applied | ≤ 10 GFLOP/slot at RefCfg-B with ≥ +8 dB NMSE | Q2 |
| WS2-5 | Quantisation-aware training; fp16 and int8 variants; distil from ARA where it helps | ≤ 0.2 dB int8 loss | Q3 |
| WS2-6 | Extend MCS coverage to 0–27 and both DMRS lengths | Full-grid KPI table, no gaps | Q3 |

### WS3 — Aerial integration

| ID | Task | Exit criterion | Q |
|---|---|---|---|
| WS3-0 | Confirm the cuBB support position for **RTX 4500 Ada** (the AMSBD test host). GB10 is already proven for real-time Aerial, so it needs a version and configuration baseline rather than a feasibility check | Written support position for the test host; pinned cuBB/driver/TensorRT baseline for GB10 | Q1 |
| WS3-1 | A1 — ONNX export and TensorRT engine builder with shape profiles and an engine cache | fp32 parity within 1e-4 | Q1 |
| WS3-2 | A2 — cuPHY ChEst plugin, GPU-resident, config-flagged, with classical fallback | Full slot in cuBB at ≤ 150 µs | Q2 |
| WS3-3 | A3 — neural detector path into cuPHY ahead of the existing LDPC decoder | ≥ 2 dB in-loop; deadline met | Q3 |
| WS3-4 | A4 — pyAerial data generation and training pipeline; A5 — AODT scenarios | Parity with Sionna, then better on measured data | Q2/Q4 |
| WS3-5 | Tail-latency engineering: pinned cores, hugepages, stream priorities, deadline-miss instrumentation | 99.99% of slots inside budget over 1 h | Q3 |

### WS4 — AMSBD test stack (stream B)

| ID | Task | Exit criterion | Q |
|---|---|---|---|
| WS4-1 | Fronthaul and timing bring-up on RTX 4500 Ada; PTP profile validation; delay-management window calibration against the AMSBD O-RU | 1 h clean C/U-plane | Q1 |
| WS4-2 | M-plane NETCONF/YANG configurator, version-pinned | Declarative config-and-verify | Q2 |
| WS4-3 | Derive the conformance test matrix from the O-RAN WG4 CUS/M-plane specs and the relevant 3GPP RF clauses; each case carries its clause reference and pass window | Matrix reviewed and signed by AMSBD | Q2 |
| WS4-4 | Implement and automate the suite; add IQ capture/replay and golden vectors | Unattended in ≤ 4 h | Q2–Q3 |
| WS4-5 | Report generator; joint debug sessions on the first RU faults found | Reports accepted as verification evidence | Q3 |

### WS5 — AIRBD PoC stack (stream C)

| ID | Task | Exit criterion | Q |
|---|---|---|---|
| WS5-1 | GB10 provisioning scripts and bring-up guide; document the aarch64 constraints so nobody rediscovers them | Bare box to L1 in a day | Q1 |
| WS5-2 | Aerial L1 ↔ OAI/srsRAN L2/L3 over nFAPI; core and UE attach | Multi-UE data session | Q2 |
| WS5-3 | Enable A2/A3 on the PoC; build the AI-on/off A–B harness | Lab gain reproduced as a hardware delta | Q3 |
| WS5-4 | KPI telemetry, dashboard, 24 h soak, capacity envelope | C4 and C5 accepted by AIRBD | Q4 |

### WS6 — Engineering practice

| ID | Task | Exit criterion | Q |
|---|---|---|---|
| WS6-1 | Directory-scoped `CLAUDE.md` for `utils/` and `scripts/` carrying the §1.3 conventions and the three-place wiring rule | Convention errors stop recurring | Q1 |
| WS6-2 | Hooks that mechanically block the repo's known footguns (see §4.5) | Each footgun fails loudly instead of silently | Q1 |
| WS6-3 | Project skills for the recurring workflows: benchmark, new-estimator scaffold, O-RAN test-case draft | Extending `mdx-receiver-eval`, already in-tree | Q1–Q2 |
| WS6-4 | Nightly scheduled regression with a summary report; weekly KPI artifact for reviews | Regressions caught within a day | Q1 |

### WS7 — Innovation bets (§2)

| ID | Task | Exit criterion | Q |
|---|---|---|---|
| WS7-1 | *(IB-3)* Replace scalar `no_eff` with a learned per-RE, per-layer estimate covariance; make detector and demapper consume it; add a calibration metric (predicted variance vs realised error), not just BLER | Any calibrated estimator drives the detector within 0.2 dB at MCS 0–27. Supersedes WS2-2 | Q1–Q2 |
| WS7-2 | *(IB-4)* Build D4, the energy rig: instrument PA/RU DC input, fronthaul, GPU board power and cooling; time-align with per-slot L1 telemetry; publish the methodology | Joules per correctly-received bit measurable end to end, repeatable within 3% | Q2 |
| WS7-3 | *(IB-4)* Gain-to-power conversion policies: UE Tx power reduction, RU antenna-branch muting, PA backoff, and precision/depth scheduling | ≥ 25% energy per bit at matched throughput vs classical | Q3–Q4 |
| WS7-3a | *(IB-4, the contribution)* Formulate margin allocation across the four coupled actuators under the per-slot deadline and thermal constraint, where receiver accuracy is itself a function of the actions; derive and evaluate a policy | Policy beats per-actuator greedy control by a measured margin; formulation written up | Q3–Q4 |
| WS7-3b | *(IB-4, the contribution)* Nested-precision / early-exit receiver: one weight set serving several compute budgets, budget selected per slot from channel difficulty | Accuracy–joules trade curve on one weight set, all points inside the slot deadline | Q3 |
| WS7-4 | *(IB-4)* RU firmware ask to AMSBD: per-branch RF power gating with a bounded settling time, exposed over M-plane | Branch muting controllable from the DU; settling time characterised | Q2 |
| WS7-5 | *(IB-2)* Impairment model + per-unit calibration embedding as a receiver input; train on Delta RU signatures; measure the transfer penalty on foreign hardware | ≥ 0.7 dB over the impairment-blind model; transfer penalty quantified | Q2–Q3 |
| WS7-5a | *(IB-2, the publishable variant)* Few-shot cross-unit generalisation: FiLM-style conditioning or a hypernetwork over the calibration vector, evaluated on a radio held out of training with zero gradient steps | Held-out unit within 0.2 dB of a per-unit-trained model | Q3 |
| WS7-6 | *(IB-2)* Calibration-vector schema into D3; AMSBD firmware exposes factory calibration over M-plane | Schema agreed and delivered by an RU build | Q1–Q2 |
| WS7-7 | *(IB-1)* Capture the D5 fronthaul IQ corpus; offline feasibility study of a co-trained RU encoder / DU receiver against eCPRI compression as baseline | Bits-per-slot vs BLER curve at 16R and 32R. **Q2 go/no-go** | Q1–Q2 |
| WS7-8 | *(IB-1)* If go: RU FPGA encoder with AMSBD, negotiated optional mode with standard-compression fallback, O-RAN WG4 contribution via ITRI | 4–8× fronthaul reduction at ≤ 0.2 dB, interop preserved | Q3–Q4 |
| WS7-9 | *(IB-5)* CRC-gated label harness: re-encode and remodulate passed transport blocks; verify offline that derived channel labels support a useful gradient | Labels within 1 dB of true-channel supervision. Online loop deferred to 2028 | Q4 |
| WS7-9a | *(IB-5, the contribution)* Quantify the CRC selection bias — how far the passed-block distribution departs from the full slot distribution — and evaluate the two corrections: difficulty importance-weighting, and retroactive labelling of failed blocks via HARQ retransmission combining | Bias magnitude reported; a correction that improves tail rather than mean performance | Q4 |
| WS7-10 | **Literature check before any external novelty claim.** Verify IB-1, IB-3 and IB-6 against the actual venues (RAN1/O-RAN contributions, ICC/GLOBECOM/TWC/JSAC, arXiv). Record for each: the closest prior work, and the delta we are claiming | A one-page novelty position per bet, with citations, reviewed by ITRI (§5.1) | Q1 |
| WS7-11 | *(IB-6)* Proxy-metric study: score candidate estimator metrics (detector-sensitivity-weighted error, post-equalisation SINR, LLR fidelity) by rank correlation against BLER ordering across estimators, MCS and SNR | A metric that reproduces BLER ordering better than NMSE, or evidence that none does | Q1–Q2 |

---

<a id="45-how-we-use-claude-code-on-this-work"></a>

## §4.5 How we use Claude Code on this work

The repository already has a project skill, `.claude/skills/mdx-receiver-eval/SKILL.md`,
which encodes the three-place `system`-string wiring rule and the silent-failure traps. That
is the right pattern and the plan extends it: **put the domain knowledge in the harness, not
in the prompt.** The value here is not "AI writes code" — it is that this codebase fails
silently in specific, catalogued ways, and those catalogues can be made executable.

There is a strategic reason to push this hard, which is §0 Gap 4 read constructively.
Porting, wiring, sweeping, plotting, bringing up and triaging is the layer that is being
automated away, and therefore the layer where spending human attention buys the least.
**Automate it to the limit so the reclaimed hours go to §2** — the bets are where
engineer-hours still compound. The split below is deliberate: the delivery workstreams lean
on automation heavily; the innovation workstreams use it for scaffolding and measurement,
and keep the judgement calls human.

### Delivery workstreams

| Task | Mechanism | Why it fits |
|---|---|---|
| WS1-1/1-3 · benchmark re-runs, plot scripts, curve-minimum reporting | Skill `/bench` wrapping the existing `eval_*/` drivers; long sweeps as background Bash with notification on exit | Mechanical, high-volume, already scripted. 20k-step trainings and overnight BLER sweeps should not hold a session open |
| WS1-2 · regression harness | Interactive build from `verify_ara_cdl.py`, then `/code-review high` | The harness is the thing everything else is trusted against — it gets a review pass, not a one-shot |
| WS1-4 · covariance regeneration and provenance | Directly; the skill already documents the `compute_cov_mat.py` prerequisite and the UMi mismatch | Small, well-specified, known trap |
| WS2-1 · cholesky diagonal loading | Plan mode first, then implement, then a gradient-check test in D1 | Numerical fix in a differentiated path — design before editing, and prove it with a test rather than a passing run |
| WS2-4 · estimator slimming | One lever per branch, each with its own NMSE run; `/simplify` after | Three compounding approximations; if applied together, an accuracy loss cannot be attributed |
| WS3-1 · ONNX/TensorRT export scaffold | Interactive, on the RTX 6000 Ada box, with parity assertions written first | Framework-boundary plumbing is exactly where an agent is strong — and the parity test makes it verifiable |
| WS3-2/3-3 · cuPHY plugin | Scaffolding, build glue and error paths with Claude Code; kernel-level timing by hand on hardware | Real-time tuning needs a profiler and the actual device, not inference about them |
| WS4-3 · O-RAN conformance test matrix | Skill `/oran-testcase`: spec clause in, test-case skeleton out (pass window, clause reference, fixture). Human review of every case | Turns a specification-reading task into a reviewable diff. **Drafting only** — see limits below |
| WS4-4/5-2 · bring-up log triage | Point a session at the cuBB / OAI / PTP logs and ask for the first divergence and the failing precondition | Fronthaul and timing failures produce enormous logs with one real cause |
| WS5-1 · provisioning scripts and bring-up docs | Interactive, then re-run the script on a clean box to prove it | Documentation is only correct if it has been replayed |
| WS6-2 · footgun hooks | PreToolUse / pre-commit hooks: reject `-debug` on CPU; reject a commit that edits a `system` branch in fewer than the required files; fail a run whose weight-transfer hit count is 0; refuse an accuracy row produced with missing estimator weights | The repo's four documented silent failures become loud. This is the single highest-leverage item in WS6 |
| WS6-4 · nightly regression, weekly review pack | `/schedule` for the nightly run and summary; Artifact for the weekly KPI page and the ITRI review pack | Removes the manual step where stale figures get re-quoted |

### Innovation workstream — scaffolding and measurement, judgement stays human

| Task | Mechanism | Why it fits |
|---|---|---|
| WS7-1 · uncertainty interface *(IB-3)* | Plan mode for the interface design; then the mechanical part — threading a covariance tensor through estimator, detector and demapper — with agent help; calibration metric written as a test first | The design is the contribution and stays human. The refactor across three files is exactly the mechanical work the existing skill's wiring rule covers |
| WS7-2 · energy rig *(IB-4)* | Telemetry collection, time-alignment and analysis code with Claude Code; instrument selection, calibration and uncertainty budget by hand | A calibration claim that an agent asserted is not a calibration claim. The plumbing around it is fair game |
| WS7-3 · gain-to-power policies *(IB-4)* | Policy search harness and sweep automation; the control-policy structure and the safety limits by hand | Muting antenna branches on a live radio has consequences a sweep script should not be trusted to discover |
| WS7-5 · impairment modelling *(IB-2)* | Impairment simulation code, conditioning-input plumbing, and the transfer-penalty measurement harness | Well-specified numerical modelling against measurable ground truth — strong fit, and the zero-init read-out makes regressions visible |
| WS7-7 · fronthaul study *(IB-1)* | Capture tooling, dataset pipeline, codec training loop and the rate–BLER sweep; architecture choice and the interop strategy by hand | The go/no-go rests on a curve, and getting to the curve fast is what decides whether the gate is informed |
| WS7-9 · CRC label harness *(IB-5)* | Re-encode/remodulate path and the label-quality comparison, built directly | Self-contained, verifiable against true-channel supervision — a clean spike |

### Limits we hold to

- **No number without a results file.** Any KPI in any report must resolve to a results file
  and a git SHA in the repo. Model-generated figures are not evidence — this is the rule
  that prevents the §0 convention errors from recurring in a worse form.
- **Conformance sign-off is human.** Claude Code drafts O-RAN and 3GPP test cases; a named
  engineer verifies each against the spec text and signs the report. Nothing goes to AMSBD
  or ITRI on a drafted-only basis.
- **Real-time performance work is measured, not reasoned about.** Kernel timing, deadline
  misses and thermal behaviour come from the profiler on the target box.
- **Hardware-in-the-loop debugging stays with the engineer at the bench.** Agents triage
  logs; they do not conclude root cause on RF or timing faults.

---

<a id="5-collaboration-with-itri"></a>

## §5 Collaboration with ITRI

> **Status: proposal.** The split below is what the technical plan needs from a
> research-institute partner; it is not yet an agreed scope. The six open items at the end of
> this section must be settled with ITRI before Q1 commitments are made, and the items marked
> *(confirm)* are the ones a different ITRI scope would change.

### 5.1 What each side brings

| Area | 6G PHY team | ITRI |
|---|---|---|
| AI models (ChEst + receiver) | Owns architecture, training, quantisation, KPI measurement | Reviews; contributes algorithm variants for the comparison matrix *(confirm)* |
| Measured channel data | Defines the CIR schema (D3); ingests; fine-tunes; reports gain | Owns channel sounding and the measurement campaign; delivers datasets to schema |
| Aerial / cuPHY integration | Owns end to end | Not involved |
| Test lab, OTA chamber, instruments | Brings the CU/DU test stack and the test matrix | Owns lab, chamber, conformance instruments and their calibration |
| O-RAN / 3GPP conformance interpretation | Implements the cases; runs them | Authoritative reading of the clauses; witnesses and co-signs results *(confirm)* |
| Standardisation liaison | Supplies measured results and contribution text | Leads 3GPP RAN1 / O-RAN WG contributions *(confirm)* |
| Reference O-RU / O-DU for cross-check | Verifies our stack against a second implementation | Provides reference equipment for interoperability *(confirm)* |
| Publication | Drafts; co-authors | Co-authors; joint venue selection |

### 5.2 Joint deliverables

R = responsible, A = accountable, C = consulted, I = informed.

| ID | Deliverable | 6G PHY | ITRI | AMSBD / AIRBD | Due |
|---|---|---|---|---|---|
| J1 | Measured-CIR dataset specification (tensor layout, antenna geometry, calibration and metadata, licence terms) | R | C | I | Q1 |
| J2 | Channel-sounding campaign at the agreed site; dataset release ≥ 2 environments | C | R / A | I | Q2 |
| J3 | Site-specific fine-tune study: gain on measured vs CDL-trained weights | R / A | C | I | Q3 |
| J4 | Conformance test matrix, clause-referenced and co-reviewed | R | A | C | Q2 |
| J5 | O-RU verification campaign in the ITRI lab, witnessed | R | A | C (AMSBD) | Q3 |
| J6 | Interoperability cross-check against ITRI reference equipment | R | C | C | Q3 |
| J7 | Edge AI-RAN PoC demonstration, joint | R | C | A (AIRBD) | Q4 |
| J8 | Joint publication and/or standards contribution on the measured AI-receiver gain | R | R | I | Q4 |
| J9 | *(IB-4)* Independent witnessing and instrumentation of the joules-per-bit measurement; joint publication of the methodology | R | A | C | Q4 |
| J10 | *(IB-1)* O-RAN WG4 contribution on task-oriented fronthaul compression, if the Q2 gate passes | C | R / A | C (AMSBD) | Q4 |

### 5.3 Interfaces that must be contracts, not conventions

Each of these has burned this project once already in its internal form — filename-convention
weight discovery, gitignored covariance matrices, mixed measurement conventions. Across an
organisational boundary the cost is higher, so they ship as versioned specifications (D3):

- **Measured-CIR schema** — tensor layout and index order, SCS and PRB grid, antenna geometry
  and calibration state, UE velocity and trajectory, noise-floor reference, sounding
  bandwidth, timestamp and site metadata, licence and redistribution terms.
- **Test-report schema** — machine-readable pass matrix, measured value and pass window per
  case, clause reference, firmware and stack SHAs, environment capture.
- **Fronthaul profile** — 7.2x category, compression, section types, PTP profile,
  delay-management windows, agreed and pinned before B1 integration.
- **Engine manifest** — which weights, which config hash, which measured KPIs, which git SHA
  produced any result either side quotes.

### 5.4 Cadence

- Weekly 45-minute technical sync, agenda from the auto-generated KPI page (D2).
- Monthly written status against J1–J10 with measured numbers only.
- Quarterly gate review, joint, aligned to §6.
- Shared issue tracker for cross-boundary items; a blocked interface contract escalates
  within one week.

### 5.5 Open items to settle before Q1 commitments

1. Is ITRI's role limited to lab, measurement and standards, or does it include algorithm
   co-development? The plan above assumes the former with an optional contribution to the
   comparison matrix.
2. Data terms for the measured CIR datasets — ownership, redistribution, whether trained
   weights derived from them can ship in a product.
3. Whether ITRI provides reference O-RU/O-DU equipment for J6, and on what timeline.
4. Lab and chamber availability windows for J5 — this is the hardest dependency to
   reschedule and it sets the Q3 gate.
5. Publication and IP terms, including who leads any standards contribution.
6. *(bets)* Whether ITRI will independently instrument and witness the energy measurement
   (J9) — the flagship claim is stronger if Delta is not its only verifier — and whether ITRI
   will carry the WG4 fronthaul contribution (J10).

---

<a id="6-timeline-and-gates"></a>

## §6 Timeline and gates

A gate not met stops the dependent stream rather than being carried.

### Q1 — Trustworthy measurement, trainable model, platform baseline

RefCfg-B benchmarks measured (WS1-1) · nightly regression green (WS1-2) · covariances
regenerated (WS1-4) · 8-user fine-tune stable (WS2-1) · TensorRT parity (WS3-1) · **cuBB
support position confirmed for the AMSBD test host; GB10 version baseline pinned (WS3-0)** ·
fronthaul up with the AMSBD O-RU (WS4-1) · CIR schema agreed with ITRI (J1) · *(bets)*
uncertainty interface designed (WS7-1) · two firmware asks placed with AMSBD: calibration
exposure and branch gating (WS7-4, WS7-6) · **novelty position written for IB-1/IB-3/IB-6
against the literature, before anything is claimed externally (WS7-10)** · proxy-metric study
under way (WS7-11)

### Q2 — Real-time channel estimation; the bets become measurable

cuPHY ChEst plugin at ≤ 150 µs in cuBB (WS3-2) · estimator slimmed to ≤ 10 GFLOP/slot
holding ≥ +8 dB NMSE (WS2-4) · 32R validated (WS2-3) · conformance matrix signed (J4) · ITRI
datasets delivered (J2) · *(bets)* estimator-swap penalty ≤ 0.2 dB across MCS 0–27 (WS7-1) ·
**energy rig calibrated — every result from here is reported in joules (WS7-2)** · **IB-1
go/no-go on measured fronthaul curves (WS7-7)** · proxy-metric result in, and §1.1 estimator
comparisons re-scored against it if it beats NMSE (WS7-11)

### Q3 — Full AI receiver in the loop; both campaigns

Neural detector in cuPHY, ≥ 2 dB in-loop, deadline met 99.99% (WS3-3, WS3-5) · int8 within
0.2 dB (WS2-5) · AMSBD suite unattended in ≤ 4 h and reports accepted (WS4-4/5, J5) · AIRBD
PoC at target UL throughput with AI enabled, 24 h soak (WS5-3) · site-specific gain ≥ 0.5 dB
(J3) · *(bets)* RU-signature gain ≥ 0.7 dB and transfer penalty published (WS7-5) · few-shot
held-out-radio result (WS7-5a) · nested-precision accuracy–joules trade curve (WS7-3b)

### Q4 — Demonstrate, characterise, publish

Joint edge AI-RAN demonstration (J7) · capacity envelope published (C5) · telemetry
dashboard live (C4) · AODT scenarios delivered (A5) · joint publication or standards
contribution submitted (J8) · *(bets)* **≥ 25% energy per bit at matched throughput, measured
end to end (WS7-3)** · margin-allocation policy formulated and beating greedy control
(WS7-3a) · fronthaul reduction demonstrated if IB-1 passed (WS7-8) · CRC-label harness proven
offline **with the selection bias quantified** (WS7-9, WS7-9a)

---

<a id="7-risks"></a>

## §7 Risks

Ranked by how much of the plan they invalidate.

| Risk | Impact | Mitigation |
|---|---|---|
| **The bets are the plan's only real differentiation, and they are the easiest thing to cut when Q3 gets tight** | **severe** — Delivers a year of commodity integration work with nothing defensible at the end: the exact outcome §0 Gap 4 identifies | WS7 items carry named owners and gate criteria of their own, and are reviewed at the same gates as the delivery streams rather than as stretch goals. IB-3 and IB-2 are chosen specifically because they overlap work that must happen anyway, so they survive a squeeze. If capacity fails, the AMSBD conformance scope narrows before WS7 does — and that trade is stated here so it is a decision, not a drift |
| Two firmware asks to AMSBD (calibration exposure, branch gating) are refused or deprioritised | high — IB-2 and half of IB-4 depend on them | Both raised in Q1 while B2's M-plane work is being designed, so they land as part of a build already planned rather than as a special request. IB-2 has an offline fallback: characterise impairments by measurement on a bench RU instead of reading factory calibration — more work per unit, same technical result |
| IB-1's learned fronthaul is rejected on interoperability grounds by procurement or O-RAN | medium — Kills the highest-ceiling bet | Negotiated-optional-mode design with standard-compression fallback from the start; WG4 contribution via ITRI so the method becomes a standard proposal rather than a lock-in. The Q2 gate is where this is decided, before FPGA effort is committed |
| Energy claims are not reproducible outside our own rig | medium — Undermines the flagship claim precisely because Delta both measures and benefits | Publish the methodology and the uncertainty budget with the result; invite ITRI to witness and independently instrument (J9). A measurement only Delta can make is a moat; a measurement only Delta can *verify* is a liability |
| ITRI lab or dataset timing slips | high — Q3 gate depends on J2 and J5 | Settle §5.5 items 2 and 4 in Q1; keep AODT-synthesised scenarios (A5) as a substitute for the fine-tune study so J3 is not fully blocked on J2 |
| Aerial cuBB is not validated on RTX 4500 Ada | medium — Affects the AMSBD test host only; GB10 is a proven real-time Aerial platform, so the AIRBD side is not exposed | WS3-0 in the first weeks, in writing. Fallback is cheap: the AMSBD stack is a test instrument, so it can run on an RTX 6000 Ada host, or on GB10 itself, without changing what it verifies |
| GB10 memory bandwidth, not compute, binds the estimator | medium — Latency target on the PoC platform, not feasibility | The repo already shows these kernels are HBM-traffic-bound rather than FLOP-bound, so optimise for bytes moved: fuse aggressively, keep tensors resident, prefer the delay-domain (truncated) representation which is smaller as well as more accurate. Measure early — C5 in Q2 rather than Q4 |
| No CUDA TensorFlow on aarch64 | confirmed, managed — Training cannot happen on GB10; inference is unaffected | Already designed for: training off-box, TensorRT-only inference. The live risk is dependency creep, so the engine manifest (A6) records that the deployment path contains no framework runtime |
| Estimator slimming costs more accuracy than budgeted | high — The 150 µs target slips or the NMSE target does | Levers applied and validated one at a time (WS2-4); fall back to 52/106 PRB sub-band processing with a documented latency/accuracy trade curve |
| Joint retrain does not decouple detector from front end | high — Forces one fixed estimator+detector pair, losing modularity | Ship the coupled pair as the product and document the constraint; treat modularity as a 2028 objective rather than a 2027 gate |
| Tail latency, not mean, misses the HARQ deadline | high — A stack that is fast on average and unshippable | Instrument deadline misses from Q2, not Q3; WS3-5 is scheduled as engineering work, not as tuning at the end |
| Fronthaul NIC or PTP infrastructure unavailable | medium — Blocks B1 and therefore the whole AMSBD stream | Order in Q1; use IQ replay (B4) to develop the suite without the RU present |
| Two test stacks plus a prototype on one team | medium — Everything slips a quarter | D1/D2/D3 are shared deliberately so B and C differ only at the edges; if headcount forces a choice, WS1–WS3 hold and the AMSBD suite scope narrows to the clause set AMSBD ranks highest |

---

## Provenance

Baselines cited here are measurements in this repository at commit `9dc2d3e`:

- `eval_16x8_cdlc/README.md` — BLER, NMSE, channel-estimation latency, stage ablations,
  CNN FFT/no-FFT comparison, the LS/lin vs LS/nn analysis.
- `ARA_CDL_RESULTS.md` — ARA results and the aarch64 GPU status.
- root `README.md` — FLOPs and parameter counts for MDX vs NRX.

RefCfg-B figures marked *extrapolated* are linear scalings of 4-PRB measurements and are
superseded by WS1-1.
