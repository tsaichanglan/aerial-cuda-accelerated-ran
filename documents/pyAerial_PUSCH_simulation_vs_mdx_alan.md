# PUSCH link simulation: pyAerial `example_pusch_simulation.ipynb` vs. `mdx_alan`

This note covers two things:

1. How [`pyaerial/notebooks/example_pusch_simulation.ipynb`](../pyaerial/notebooks/example_pusch_simulation.ipynb) works, step by step.
2. How it compares with `~/Git/mdx_alan`, a Sionna/TensorFlow PUSCH receiver simulator. Both run PUSCH link-level BLER simulations, but they are built for different purposes.

---

## 1. The pyAerial notebook, step by step

### 1.1 What it does

The notebook runs a single-UE uplink PUSCH link simulation and records BLER against Es/N0. The transmit chain, the channel and the receiver all run on the GPU through pyAerial, which is the Python binding to the production **cuPHY** CUDA kernels. It runs two receivers on the same received slots:

| Case | Factory | What it is |
|---|---|---|
| **Fused** | `PuschRxPipelineFactory` -> `PuschRx` | A single call to `pycuphy.PuschPipeline`, the same fused cuPHY PUSCH pipeline that `cuphydriver` runs in real time. |
| **Separable** | `SeparablePuschRxPipelineFactory` -> `SeparablePuschRx` | The same receiver built from separate pyAerial components (chest, noise/interference estimation, equalizer + soft demapper, de-rate-match, LDPC, CRC). You can replace any one stage. |

### 1.2 Flow diagram

```mermaid
flowchart LR
  subgraph Setup[Setup - once]
    P[Parameters<br/>numerology, MCS, DMRS, channel] --> TXP[PdschTxPipeline<br/>emulates PUSCH Tx]
    P --> RXF[PuschRx - fused]
    P --> RXS[SeparablePuschRx]
    P --> CH[FadingChannel<br/>TDL or CDL, OFDM + AWGN]
  end
  subgraph Loop[For each Es/N0, for each slot]
    TB[random_tb] --> TX[tx_pipeline<br/>LDPC enc, RM, scramble, QAM, DMRS, RE map]
    TX -->|"(3276 sc, 14 sym, Ntx)"| AC[apply_channel<br/>reset, fade, AWGN at snr_db]
    AC -->|"(3276 sc, 14 sym, Nrx)"| R1[Fused PuschRx]
    AC --> R2[Separable PuschRx]
    R1 --> CMP[compare TB with sent TB -> error count]
    R2 --> CMP
    CMP --> MON[SimulationMonitor<br/>BLER curve, live plot]
  end
```

### 1.3 Cell by cell

**Cell 2: imports.** The notebook uses CuPy for GPU arrays and the pyAerial building blocks: `PdschTxPipelineFactory`, `PuschRxPipelineFactory`, `SeparablePuschRxPipelineFactory`, the config dataclasses, the LDPC helpers (`get_mcs`, `get_tb_size`, `random_tb`), `FadingChannel` with `TdlChannelConfig`/`CdlChannelConfig`, and the local helper `simulation_monitor.SimulationMonitor`.

**Cell 4: parameters.**

| Group | Values in the notebook | Notes |
|---|---|---|
| Sweep | `esno_db_range = -7.5 ... 1.5` (1 dB steps), `num_slots = 10000`, `min_num_tb_errors = 250` | A sweep point stops early once 250 TB errors have been counted. |
| Numerology | 14 symbols, FFT 4096, guard (410, 410) -> **3276 subcarriers = 273 PRB**, mu = 1 (30 kHz), 20 slots/frame | |
| Antennas | `num_tx_ant = 1` (UE), `num_rx_ant = 2` (gNB) | 1x2 SIMO, 1 layer |
| Receiver knobs | `enable_pusch_tdi = 1` (time interpolation of equalizer coefficients), `eq_coeff_algo = 1` (MMSE) | Other `eq_coeff_algo` values: 0 = ZF, 2 = MMSE-IRC, 3 = MMSE-IRC with RBLW shrinkage |
| PUSCH | MCS 2, table 0 (QPSK, low rate), all 273 PRB, symbols 2-13, a single DMRS symbol at symbol 2 (`dmrs_max_len = 1`, `add_ln_pos = 0`), 2 CDM groups without data | TB size comes from `get_tb_size`. |
| Channel | 3.5 GHz, `tdl` with profile `A`, 30 ns delay spread, 0.8333 m/s (3 km/h, which gives about 9.7 Hz Doppler) | Switch to `cdl` to get a CDL model with a (1, Nrx/2, 2) gNB array. |

**Cell 6: build the pipelines.**

- **Tx:** PUSCH is emulated with the **PDSCH** Tx chain (`PdschConfig`/`PdschUeConfig`/`PdschCwConfig`). The PUSCH and PDSCH parameters are chosen to match, so the output is a valid CP-OFDM PUSCH waveform without transform precoding.
- **Rx:** `PuschUeConfig` plus `PuschConfig` (one UE group), and `AerialPuschRxConfig` with LDPC launch mode `PUSCH_RX_LDPC_STREAM_SEQUENTIAL`. Both receiver pipelines are created on the same `CudaStream`.
- Static parameters (cell ID, antenna count, algorithm choices) are fixed when the pipeline is created. Per-slot parameters (`slot`, the `config` lists) are passed on every call.

**Cell 8: channel.**

- `FadingChannel` is a GPU 3GPP TR 38.901 TDL/CDL model. It works in the **frequency domain**: OFDM mod/demod and AWGN are built in.
- `apply_channel()` reshapes `(sc, sym, ant)` to `(cell, ue, ant, sym, sc)`, calls `channel(freq_in, tti_idx, snr_db, enable_swap_tx_rx=True)`, and reshapes back. Setting `enable_swap_tx_rx=True` applies the BS-UE channel in the uplink direction, so the gNB antennas are the receivers.

**Cell 10: Monte Carlo loop.**

For each Es/N0 value and each slot:

1. `channel.reset()` draws an **independent channel realization for every slot**. Time variation is therefore only modeled within a slot, not across slots.
2. `random_tb(...)` creates a random TB and copies it to the GPU as a CuPy array in Fortran order.
3. `tx_pipeline(slot, [tb], [pdsch_config])` produces the frequency-domain Tx grid.
4. `apply_channel(tx, esno_db, slot_idx)` applies fading and AWGN. The SNR is passed straight through as **Es/N0 per RE**, with no rate adjustment.
5. Both receivers run on the **same** `rx_tensor`. Each one goes from post-FFT IQ to `tb_crcs, tbs`.
6. A TB counts as an error when the decoded bytes differ from the transmitted TB. The comparison is on the bytes; the CRC flag is not used.
7. `SimulationMonitor` updates the live BLER plot. The inner loop stops once **both** receivers have reached `min_num_tb_errors`.

**Cell 11: timing.** Prints the average wall-clock time per slot for each pipeline.

> **Fixed bug:** the original cell 11 divided the accumulated time by `num_slots * len(esno_db_range)`, which is 100,000 slots. Low-SNR points stop early at 250 errors and run far fewer slots, so the printed per-slot times came out too low. The notebook now counts the slots actually run (`total_slots_run += slot_idx + 1` after each Es/N0 point in cell 10) and divides by that count. Cell 11 has a comment explaining the change. These timings include Python overhead and D2H copies, so they are not cuPHY real-time latency figures.

### 1.4 Inside the receiver (the separable version shows the stages)

From [`separable_pusch_rx.py`](../pyaerial/src/aerial/phy5g/pusch/separable_pusch_rx.py):

```
rx_slot ──► ChannelEstimator.estimate          (ch_est_algo default 1 = multi-stage MMSE with delay est.;
         │                                      0 = MMSE, 3 = LS only)
         ├─► NoiseIntfEstimator.estimate        -> lw_inv (whitening, for IRC), noise_var_pre_eq
         ├─► ChannelEqualizer.equalize          -> MMSE / MMSE-IRC coefficients + equalization + soft demap -> LLRs
         ├─► LdpcDeRateMatch                    (descrambling, de-rate-matching)
         ├─► LdpcDecoder                        (cuPHY LDPC)
         └─► CrcChecker                         -> TBs, TB CRCs
```

The fused `PuschRx` runs the same algorithms inside a single `pycuphy.PuschPipeline` call. It also has optional CFO and time-offset estimation, plus the per-PRG chest and UL beamforming switches. The two receivers should give **the same BLER**. The notebook is really a parity and usage demo: the separable pipeline shows that the individual pyAerial APIs, chained together, reproduce the fused production pipeline.

### 1.5 Why there are two receivers: fused vs. separable

Both receivers run the same cuPHY algorithms. They differ in how those algorithms are packaged. One gives you speed and matches production; the other lets you see and change each step.

**Fused: `PuschRx` ([pusch_rx.py](../pyaerial/src/aerial/phy5g/pusch/pusch_rx.py)), the production receiver**

- It is one call into `pycuphy.PuschPipeline`, the same fused cuPHY PUSCH pipeline that `cuphydriver` runs in the base station.
- **Purpose:** measure the BLER of the exact code that ships, and run as fast as possible. Data stays on the GPU between steps and there is little Python overhead.
- It has the full feature set: CFO correction, time-offset estimation, per-PRG chest, UL beamforming switches and the LDPC launch modes.
- **Limitation:** it is a black box. You only get the TBs and CRCs out. You can't see the channel estimates, noise estimate or LLRs, and you can't replace any step.

**Separable: `SeparablePuschRx` ([separable_pusch_rx.py](../pyaerial/src/aerial/phy5g/pusch/separable_pusch_rx.py)), the research receiver**

- It is a chain of separate pyAerial calls: `ChannelEstimator` -> `NoiseIntfEstimator` -> `ChannelEqualizer` (equalizer + soft demap) -> `LdpcDeRateMatch` -> `LdpcDecoder` -> `CrcChecker`.
- **Purpose:**
  - **Inspect intermediate results.** You can look at the channel estimates, the noise/interference estimate, the equalized symbols and the LLRs. That is useful for debugging, measuring chest MSE, or generating training data.
  - **Replace one step.** You can put your own algorithm or neural network in place of a single block and keep cuPHY for the rest, including cuPHY's LDPC decoder. pyAerial's own ML notebooks work this way: `llrnet_model_training.ipynb` replaces the soft demapper, and `example_neural_receiver.ipynb` replaces chest, noise estimation and equalization.
  - **Learn the API.** It shows how the building blocks fit together.
- **Limitations:**
  - It is slower: one Python call per step, and intermediate results go through GPU memory.
  - Its factory only passes `num_rx_ant`, `enable_pusch_tdi`, `eq_coeff_algo` and the chest settings file. CFO/time-offset correction and the other fused-only options are not wired up.

| | Fused `PuschRx` | Separable `SeparablePuschRx` |
|---|---|---|
| Implementation | One `pycuphy.PuschPipeline` call | A chain of pyAerial component calls |
| Matches production (`cuphydriver`) | Exactly | Same algorithms, built from separate components |
| Speed | Fastest | Slower (per-step Python calls) |
| Intermediate outputs | Only TBs and CRCs | Chest, noise/interference estimate, equalized symbols, LLRs |
| Replacing a step | Not possible | Any one stage |
| Extra features | CFO, time offset, per-PRG chest, UL BF | Not exposed |
| Typical use | BLER and throughput of shipped code | Research, debugging, dataset generation, ML plug-ins |

**Why the notebook runs both on the same slots.** It is a parity check. If the separable chain gives the same BLER as the fused production pipeline, the separate building blocks reproduce production behavior. Then a change you make in the separable version (for example, an OAMP-Net2 equalizer in place of `channel_equalizer`) can be credited to your algorithm, not to differences in the surrounding chain.

**How this connects to `mdx_alan`.** The separable receiver is where an algorithm developed in `mdx_alan` gets tested inside the real cuPHY chain. The fused receiver is the target once the algorithm is integrated into cuPHY itself, as `cuphy_oampnet/` does by adding a cuPHY equalizer component.

### 1.6 Where ML fits in pyAerial

cuPHY kernels are **not differentiable**, so you cannot backpropagate through this receiver. pyAerial's ML workflow is:

1. Generate data, either with `example_simulated_dataset.ipynb` or from captures (the `datalake_*` notebooks).
2. Train **outside** pyAerial, in PyTorch or TF.
3. Replace one stage of the separable receiver with the trained model, run through `algorithms/trt_engine.py` (TensorRT) or `algorithms/torch.py`. Examples: `llrnet_model_training.ipynb` replaces the soft demapper; `example_neural_receiver.ipynb` replaces chest, noise estimation and equalization with an NRX-style network that outputs LLRs.
4. Validate BLER in the real cuPHY chain, export to TensorRT, and deploy in the Aerial SDK.

---

## 2. What `mdx_alan` is

`mdx_alan` is a **research simulator for PUSCH receiver algorithms**, built on **Sionna 0.18 + TensorFlow 2.15**. It was forked from NVIDIA's Neural-Rx (NRX). Everything from bits to TB CRC is a TensorFlow graph, so the whole chain is **differentiable** and can be compiled with XLA. That is what lets you train neural blocks end to end inside the simulator.

### 2.1 Workflow

```mermaid
flowchart LR
  CFG[config/*.cfg<br/>+ system string] --> PAR[Parameters<br/>utils/parameters.py]
  PAR --> TXs[Sionna PUSCHTransmitter<br/>one per MCS, MU-MIMO ports]
  PAR --> CHM[Channel model<br/>TDL / CDL-A..E / UMi / UMa / AWGN / Dataset]
  PAR --> RX{system dispatch<br/>utils/e2e_model.py}
  RX --> MDX[mdx - md_rx.py]
  RX --> NRX[nrx - neural_rx.py]
  RX --> BSL[baseline_* - baseline_rx.py<br/>estimator x detector]
  subgraph E2E[E2E_Model.call batch, ebno_db]
    B[random bits per UE/MCS] --> X[Tx grid x, inactive DMRS masked]
    X --> Y["channel: y, h = channel(x, no)"]
    Y --> R[receiver]
    R -->|training| L[loss: BCE on LLRs + MSE on chest]
    R -->|eval| BH[b_hat, TB CRC]
  end
  L --> TR[train_*.py<br/>training_loop, random SNR per batch]
  BH --> EV[evaluate.py / sim_ber<br/>BER/BLER vs SNR -> results + plot notebooks]
```

- **Config-driven.** A `.cfg` file has `[system]` (BWP, antennas, MCS, DMRS, ports), `[baseline]`, `[neural_receiver]`, `[training]` (schedule, SNR range, velocity range, channel type) and `[evaluation]` sections. `Parameters.re_init()` lets **one trained model** be evaluated on a different channel, bandwidth or number of UEs without rebuilding the graph.
- **The `system` string chooses the receiver.** `baseline_<chest>_<detector>` mixes and matches the two stages:
  - **Channel estimation:** `perf_csi` (genie), `lslin`, `lsnn`, `lmmse` (needs precomputed covariance matrices from `compute_cov_mat.py`), `multistage` (Wiener, cuPHY-style PRB windows), plus learned estimators `ara`, `cnn`, `combcnn`, `chea`, `transformer`, `dct`, and `genie_da`.
  - **Detection / demapping:** `lmmse`, `kbest`, plus the learned detectors `oampnet` (OAMP-Net2) and `mmnet`.
  - **Full neural receivers:** `mdx` (the model-driven receiver this repo contributes) and `nrx`. There are also `hybrid_*` and ablation variants.
- **Training.** `train_neural_rx.py` trains MDX/NRX end to end on BCE over LLRs, optionally with an MSE loss on the channel estimate. `train_ara.py`, `train_cnn.py`, `train_chea.py` and similar scripts train the estimators with **supervised MSE against the true channel `h`**, which the simulator provides. `train_oampnet.py` and `train_mmnet.py` train the detectors. SNR and UE velocity are sampled at random from configured ranges for every batch.
- **Evaluation.** `evaluate.py -methods ... -channel_type_eval ... -snr_db_eval_min/max ...` loads weights by naming convention (`weights/<label>_*`) and runs Sionna Monte Carlo BER/BLER. Results go to the `eval_*` folders, which have driver scripts and plotting notebooks.
- **Moving to cuPHY.** [`cuphy_oampnet/`](../../mdx_alan/cuphy_oampnet) ports the trained OAMP-Net2 detector to a CUDA cuPHY equalizer component. See also [`pusch_oampnet2_equalizer.md`](pusch_oampnet2_equalizer.md).

---

## 3. Side-by-side comparison

| Aspect | pyAerial `example_pusch_simulation.ipynb` | `mdx_alan` |
|---|---|---|
| **Main purpose** | Run and verify the **production cuPHY PUSCH receiver** from Python: BLER of the code that actually runs in the base station, plus a demo of fused vs. separable APIs. | **Design, train and compare** PUSCH receiver algorithms (chest, MIMO detection, demapping, full neural Rx) under many channel and SNR conditions. |
| **Engine** | cuPHY CUDA kernels through pybind (`aerial.pycuphy`), CuPy arrays | Sionna 0.18 + TensorFlow 2.15 (XLA graph) |
| **Differentiable** | No. ML models are trained elsewhere and plugged in through TensorRT or Torch. | Yes, end to end. Gradients reach every trainable block. |
| **Receiver** | Fixed production chain: multi-stage MMSE chest with delay estimation, noise/interference estimation (Lw^-1), MMSE / MMSE-IRC equalizer and soft demap, cuPHY LDPC, CRC. Individual stages can be replaced in the separable version. | Many combinations: LS/LMMSE/multistage/learned chest x LMMSE/K-best/OAMP-Net2/MMNet detection, genie-CSI bounds, MDX/NRX neural receivers. |
| **Channel models** | `FadingChannel`: TDL-A..E and CDL-A..E with one delay spread and one Doppler, reset every slot. | TDL (incl. B100/C300), CDL-A..E (scaled delay/angle), UMi/UMa with random topologies, mixed TDL sets, AWGN, recorded datasets. Velocity drawn from a range. |
| **SNR definition** | Es/N0 per RE, passed straight to the channel | Rate-adjusted Eb/N0 (`ebno = True`, which corrects for pilot overhead) or plain SNR |
| **Scale per run** | One slot per Python call, full 273 PRB, 1 UE, 1 layer, 1x2 | Batched (tens to over a hundred slots per step). Usually a small BWP (e.g. 4 PRB) for training and up to 132/273 PRB for evaluation. MU-MIMO up to 4-8 UEs, 16 Rx antennas, random active DMRS ports. |
| **Error counting** | TB bytes compared directly; stop at 250 TB errors | Sionna `sim_ber`: bit errors plus TB CRC, target number of block errors, max MC iterations |
| **Ground-truth channel** | Not exposed in this notebook | `h` is returned with `y`; used for perfect-CSI baselines and supervised chest training |
| **Timing** | Wall-clock per pipeline (a rough comparison only) | FLOPs and parameter counts (MDX vs. NRX); no real-time latency |
| **Path to deployment** | Direct: the same kernels run in `cuphydriver` | Indirect: the algorithm has to be ported to CUDA/cuPHY or TensorRT (as `cuphy_oampnet/` did) |

### 3.1 Objectives in one line each

- **pyAerial notebook:** *"How does the real cuPHY PUSCH receiver perform on a 3GPP fading channel, and do the composable Python APIs reproduce the fused pipeline?"* It verifies and benchmarks production L1 code.
- **mdx_alan:** *"Which receiver algorithm (classical or neural) gives the best BLER for a given complexity across channel models, SNR, MCS and MIMO sizes, and how do I train it?"* It is an algorithm-research and training sandbox.

### 3.2 Using them together

The two tools fit naturally in sequence:

1. **Explore and train in `mdx_alan`.** Use differentiable training, ground-truth `h` for supervised chest training, and batched sweeps over CDL/TDL/UMi channels, SNR, MCS and MU-MIMO configurations.
2. **Port the winning block to CUDA or TensorRT**, as was done for OAMP-Net2 in `cuphy_oampnet/`.
3. **Check it in pyAerial.** Replace the matching stage in `SeparablePuschRx` (chest -> `channel_estimator`, equalizer/demapper -> `channel_equalizer`) and rerun this notebook's loop. The new block then runs inside the real cuPHY chain, with cuPHY's own LDPC decoder, rate matching and noise estimation.
4. **Integrate it into the fused `PuschRx` / `cuphydriver`** for real-time testing.

**Comparing absolute BLER between the two tools.** The channel implementations, SNR conventions (Es/N0 vs. Eb/N0), LDPC decoders (Sionna BP with a configurable iteration count vs. cuPHY LDPC) and DMRS configurations all differ. Before comparing a new algorithm across the tools, first calibrate a **shared baseline** in both: for example, mdx `baseline_multistage_lmmse` or `baseline_lslin_lmmse` against pyAerial's MMSE receiver, with the same PRB count, DMRS pattern, MCS, channel profile, and SNR converted to the same definition.
