# SRS channel estimation in cuPHY (`srs_chEst`) and UL rank / layer determination

**Scope:**
- the math implemented in `cuPHY/src/cuphy/srs_chEst/srs_chEst.cu` (MMSE path, `srs_chest_algo_type: 0`) and `srsChEstNormalizationKernel`;
- how the UL rank (number of PUSCH layers) is derived from the SRS channel estimate.

Numbers are given for the ATB1.0 configuration: FR1, µ = 1 (30 kHz), 273-PRB carrier, SRS over 272 PRB, comb 2, 1 symbol (l0 = 12), 4 gNB RX antennas, 1 or 2 UE SRS ports.

Related: [`SRS_ATB1.0_OAI_Aerial_analysis.md`](SRS_ATB1.0_OAI_Aerial_analysis.md) (section 6: the cuPHY pipeline; section 7: how OAI decides 2-layer UL), and [`OAI_UECAP_FIX_changes.md`](OAI_UECAP_FIX_changes.md) section 5 (`[SRS-RI]` log).

---

## Summary

- **cuPHY estimates the channel. It does not compute a rank.** The output is:
  - per-PRG channel estimate `H[PRG][gNB ant][UE port]`;
  - per-PRB and wideband SNR;
  - noise energy;
  - time offset (ToA);
  - a cyclic-shift correlation ratio.
  
  Nothing in `srs_chEst` or in the SCF L2 adapter produces an RI.
- **The rank is decided by L2 (OAI).** `nr_srs_ri_computation()` works on the normalized IQ matrix that SRS.indication carries, and the scheduler uses `ul_ri + 1` layers in DCI 0_1.
- **The rank is bounded by the matrix size.** Per PRG, H is N_gNB × N_UE-ports = 4 × N_p. With a 1-port SRS, H is 4×1, so only rank 1 is observable, whatever the radio channel is. Rank 2 needs a 2-port SRS (4×2), which needs a UE capability of ≥ 2 SRS ports and ≥ 2 CB-PUSCH layers, and `pusch_AntennaPorts ≥ 2`.

---

## 1. Signal model

For gNB RX antenna $a$, SRS comb subcarrier $k$ ($k = 0 … M_{sc}$−1, every $K_{TC}$-th subcarrier), SRS symbol $l$:

$$
y_a(k,l) \;=\; \sum_{p=0}^{N_p-1} H_{a,p}(k)\; r_{u,v}(k)\; e^{\,j\alpha_p k} \;+\; n_a(k,l)
$$

| Symbol | Meaning | ATB1.0 value |
|---|---|---|
| `K_TC` (`combSize`) | transmission comb | 2 |
| `M_sc` | SRS sequence length = 272 PRB × 12 / K_TC | 1632 |
| `r_{u,v}(k)` | low-PAPR base sequence (Zadoff–Chu for M_sc ≥ 36) | ZC, N_ZC = 1627 (largest prime < 1632) |
| `u` | sequence group = `sequenceId mod 30` (no hopping) | 40 mod 30 = 10 |
| `α_p = 2π n_cs,p / n_cs,max` | cyclic shift of port p | n_cs,max = 8 (comb 2) |
| `n_cs,p` | `(n_cs + p·n_cs,max/N_p + combIdx·n_cs,max/4) mod n_cs,max` (`portToFoccMap`) | 1 port: {0}; 2 ports: {0, 4} |
| `N_p` | UE SRS ports (`nPortsPerComb`) | 1 (current UE), 2 (target) |

Ports of the same UE share the comb and base sequence. They are separated only by their cyclic shift, i.e. by a linear phase ramp across subcarriers. In the delay domain, the comb-K_TC sequence spans `T = 1/(K_TC·Δf)`: 16.67 µs for comb 2 at 30 kHz. One cyclic-shift step is `T/n_cs,max` = 2.08 µs. N_p ports spaced equally in cyclic shift each get a delay window of `T/N_p`, and a channel whose delay spread (including timing error) fits in that window keeps the ports separable:

| N_p | Cyclic shifts | Delay window per port |
|---|---|---|
| 1 | 0 | 16.67 µs |
| 2 | 0, 4 | 8.33 µs |
| 4 | 0, 2, 4, 6 | 4.17 µs |

---

## 2. Work partition (compute blocks)

`srsChEst::setup()` splits each UE group into compute blocks:

- **Frequency:** `N_PRB_PER_COMP_BLK = 4` PRB per block. That is `nSrsScBlock = 4 × 12 / K_TC = 24` comb subcarriers for comb 2 (12 for comb 4).
- **Antennas:** up to `maxNumAntsPerBlock` (16, or all) RX antennas per block.
- **ATB1.0:** 272 / 4 = **68 blocks**, each with 24 subcarriers × 4 antennas. One CUDA thread block (128 threads) per compute block. Blocks are independent apart from the wideband statistics, which the last block to finish sums up (`ueBlockCntr`).

Inside a block the data are small dense arrays in shared memory:

```
array             index order        size (ATB1.0)   content
sh_rxSrs          [ant][k]           4 x 24          received comb subcarriers after cover removal
sh_Hest           [ant][k][port]     4 x 24 x Np     channel estimate per comb subcarrier and UE port
W_wide, W_narrow  [m][k]             24 x 24         MMSE interpolation filters (from cuPhyChEstCoeffs.h5)
focc              [n_cs][k]          8 x 8           cyclic-shift phase table e^{j 2pi n_cs k / n_cs,max} (FOCC length 8, repeats every 8 sc)
```

- `ant` = gNB RX antenna within the block (0…3 here).
- `k` = comb subcarrier within the block (0…23 = 4 PRB × 6 even subcarriers).
- `port` = UE SRS port (0…Np−1).
- `m` = filter output subcarrier.
- Index order is slowest → fastest: `sh_rxSrs[ant*24 + k]` and `sh_Hest[port + Np*k + Np*24*ant]` in `srsChEstKernelInner()`.

---

## 3. Channel estimation steps (`srsChEstKernelInner`)

### Step 1: load, remove the base sequence, average repetitions

The comb subcarrier `k` of block `b` (start PRB $P_b$) is read from the UL input buffer at:

$$
\text{loadScIdx} = 12\,P_b + K_{TC}\,k + k_{TC}
$$

where $k_{TC}$ is the comb offset. This is where the comb is selected: the buffer holds all 12 subcarriers per PRB (see the analysis md, section 4.1). Then:

$$
z_a(k) \;=\; \frac{1}{R}\sum_{r=0}^{R-1} y_a(k, l_r)\; \overline{c(k)},\qquad
c(k) = r_{u,v}(m)\,e^{\,j\alpha_{\text{common}}k},\quad m = k + 6\,(P_b - P_{\text{hop}})
$$

- `R = nRepPerHop`: symbols per hop, 1 here.
- `α_common = 0`: cyclic shifts are handled per port in Step 2.
- For the ZC case the code computes the phase with integer arithmetic to keep FP precision, where `q` is the ZC root (with the `v` hopping term):

$$
r_{u,v}(m) = e^{-j\pi q\, m(m+1)/N_{ZC}},\quad
\bar q = N_{ZC}\,\frac{u+1}{31},\quad
q = \lfloor \bar q + \tfrac12\rfloor + v\,(-1)^{\lfloor 2\bar q\rfloor}
$$

- M_sc = 6 and 12 use the tables `LOW_PAPR_TABLE_0/1`: `r = e^{jπφ(n)/4}`.

After Step 1: $z_a(k) = \sum_p H_{a,p}(k)\,e^{j\alpha_p k} + \tilde n_a(k)$.

### Step 2: separate ports and filter (wide filter)

For every antenna $a$, port $p$ and output subcarrier $m$ (`srsFilterMultiply`):

$$
\hat H^{(w)}_{a,p}(m) \;=\; \sum_{k=0}^{23} W_w[m,k]\; e^{-j\alpha_p k}\; z_a(k)
$$

This is a matrix product per port, $\hat{\mathbf h}_{a,p} = \mathbf W_w\, \mathrm{diag}(\boldsymbol\phi_p)^{*}\, \mathbf z_a$:

- **De-rotation:** multiplying by $e^{-j\alpha_p k}$ (`conj(focc)`, FOCC length 8 for comb 2) moves port p to delay 0. The other ports land at delay offsets that are multiples of $N_{ZC}/N_p$ and are rejected by the filter.
- **Filtering:** $W$ is a precomputed 24×24 linear MMSE smoother, $W = R_{hh}(R_{hh} + \sigma^2 I)^{-1}$ for an assumed delay-spread profile, loaded from `cuPhyChEstCoeffs.h5`.
  - **Filter bank:** cuPHY stores one *wide* and one *narrow* 24×24 matrix for each supported port count:
    - comb 2: `W_comb2_nPorts{1,2,4,8}_{wide,narrow}`, i.e. 4 port counts × 2 = 8 matrices, each 24×24;
    - comb 4: `W_comb4_nPorts{1,2,4,6,12}_{wide,narrow}`, 12×12.
  - **Per UE group only one pair is used**, chosen at compile time from (combSize, N_p): ATB1.0 uses `W_comb2_nPorts1_*` with 1 port, `W_comb2_nPorts2_*` with 2 ports.
  - **The pair is shared:** the same W multiplies every antenna and every port. Only the de-rotation $e^{-j\alpha_p k}$ differs per port.
  - **Why it depends on N_p:** the delay window per port shrinks with N_p (16.67 / 8.33 / 4.17 µs, §1), so the filter passband must shrink with it.
  - The *wide* filter (Step 2) assumes a wide delay window, robust to an unknown timing offset. The *narrow* filter (Step 5) is applied after delay compensation.

### Step 3: delay (timing offset) estimate

Lag-1 correlation across comb subcarriers, summed over antennas, averaged over the UE's ports:

$$
\rho \;=\; \frac{1}{N_a (K-1) N_p}\sum_{p}\sum_{a}\sum_{k=0}^{K-2} \hat H^{(w)}_{a,p}(k+1)\,\overline{\hat H^{(w)}_{a,p}(k)},
\qquad
\theta = \frac{\arg\rho}{K_{TC}}
$$

Here $K=24$ subcarriers per block. $\theta$ is the phase rotation per subcarrier (rad/subcarrier). A delay $\tau$ gives $\theta = -2\pi \Delta f \tau$.

### Step 5: narrow filter after delay compensation

With `enableDelayOffsetCorrection = 1`, the delay ramp is removed before the second (narrow) filter:

$$
\hat H_{a,p}(m) \;=\; \sum_{k} W_n[m,k]\; e^{-j\alpha_p k}\; e^{-j\theta K_{TC} k}\; z_a(k)
$$

The narrow filter assumes a channel centred at delay 0 with a short delay spread, so it suppresses more noise. Without delay correction the narrow filter is applied to the uncorrected data.

### Step 6: PRG averaging, noise and signal energy

**PRG average (the output H).** `prgSize` is the PRB group size. Internally it is 2 when L2 asks for more than 4, else the L2 value. OAI asks for 1, so there are 272 PRGs.

$$
H_{a,p}[g] \;=\; \frac{1}{6\,\text{prgSize}}\sum_{k\in \text{PRG } g} \hat H_{a,p}(k)\, e^{\,j\theta K_{TC} k}
$$

This is written to `tChEstBuff` (full precision, used by the beamforming weights) and to `tChEstToL2Inner` (sent to L2).

**Reconstruction error → noise.** The estimate is re-modulated and compared with the received comb samples:

$$
e_a(k) = \sum_p e^{j\alpha_p k}\,\hat H_{a,p}(k)\,e^{j\theta K_{TC}k} \;-\; z_a(k),\qquad
\hat\sigma^2 = \beta_{\text{debias}}\, R\,\frac{1}{N_a K}\sum_{a,k}|e_a(k)|^2
$$

- $R$ = `nRepPerHop` is the number of repeated SRS symbols per hop, averaged in Step 1. Averaging $R$ symbols divides the noise variance in $z_a(k)$ by $R$, so multiplying by $R$ gives the noise per received RE. ATB1.0 has $1$ SRS symbol, so $R=1$. Code: `sh_avgNoiseEnergy = noiseEstDebias * nRepPerHop * Σ|e|² / (nRxAntSrs * nSrsScBlock)`.
- $N_a$ = antennas in the block (4), $K$ = comb subcarriers in the block (24).
- $\beta_{\text{debias}}$ (`noisEstDebias_combX_nPortsY`) corrects for the noise that the filter keeps.
- For dense port configurations (4 ports on comb 2, or > 1 port on comb 4), `0.1 % × signal` is subtracted, floored at `1e-6`.

**Signal energy and SNR:**

$$
E_s = \frac{1}{N_a N_p K}\sum_{a,p,k}|\hat H_{a,p}(k)|^2,\qquad
\text{SNR}_{\text{PRB}} = 10\log_{10}\frac{E_{s,\text{PRB}}}{\hat\sigma^2},\qquad
\text{SNR}_{\text{wb}} = 10\log_{10}\frac{\sum_b E_s}{\sum_b \hat\sigma^2}
$$

### Step 7: cyclic-shift correlation (quality indicator)

For each cyclic shift $c = 0 … n_{cs,\max}−1$, project the received comb onto that shift:

$$
C_c = \sum_a \Big|\sum_k z_a(k)\,e^{-j2\pi c k/n_{cs,\max}}\Big|^2
$$

```
widebandCsCorrRatioDb = 10·log10( mean C over shifts in use / mean C over unused shifts )
```

A high ratio means the SRS energy sits on the configured shifts. A low ratio points to:
- a wrong configuration (wrong sequence ID, comb or cyclic shift);
- strong interference;
- a delay spread larger than the cyclic-shift spacing.

### Finalization: time offset

$$
\text{ToA}_{\mu s} = -10^6\,\frac{\arg\big(\sum_b \rho_b\big)}{2\pi\,\Delta f\,K_{TC}},\qquad \Delta f = 2^\mu\cdot 15\text{ kHz}
$$

cuPHY reports this as `toEstMicroSec`. The cuBB SCF L2 adapter (`scf_5g_fapi_phy.cpp`, `ul_ind_ta()`) converts it into two per-UE fields of **SRS.indication** (SCF 222.10.04 Table 3-129, next to Handle, RNTI, srsUsage, reportType and the report TLV):

| SRS.ind field | Conversion | ATB1.0 (µ = 1) |
|---|---|---|
| `TimingAdvanceOffset` (uint16, 0…63) | $T_A = \mathrm{clamp}\big(\mathrm{round}(\text{ToA}_{\mu s}\cdot 1.92\cdot 2^\mu) + 31,\ 0,\ 63\big)$. Unit 16·64·T_c/2^µ (TS 38.213 §4.2); 31 = no adjustment | 1 step = 0.26 µs, range ±8.1 µs |
| `TimingAdvanceOffsetNsec` (int16) | `ToA_µs × 1000`. If NaN: −16800 | ns |

- **Invalid values:** when the SRS order kernel timed out (no SRS U-plane), the adapter sets `TimingAdvanceOffset = 0xFFFF` (and `…Nsec = 0x8000`).
- **OAI on 0xFFFF:** `handle_nr_srs_measurements()` logs `Invalid timing advance offset` and **drops the whole report**, so UL-RI and TPMI are not updated.
- **OAI otherwise:** it reads `timing_advance_offset` (printed as `TA` in the `[SRS-RI]` log). Values near 31 mean the UE timing is aligned.

---

## 4. Normalization to L2 (`srsChEstNormalizationKernel`)

There is one CUDA block per UE. It converts `tChEstToL2Inner` (FP16) into the int16 IQ matrix of SRS.indication (`normalizedIqRepresentation = 1`).

| `srs_chest_tol2_normalization_algo_type` | Operation |
|---|---|
| 0 | constant scaler: `H_L2 = int16(s · H)`, s = `srs_chest_tol2_constant_scaler` |
| **1** (ATB1.0) | per-UE peak normalization: $H_{L2} = \mathrm{int16}\!\left(32768\,H / \max_{g,a,p}|H_{a,p}[g]|\right)$ |

- **PRG down-selection:** when the L2 PRG size is larger than the internal one (`prgSizeRatio > 1`), one internal PRG per L2 PRG is selected (offset `ratio/2 − 1`), not averaged.
- **The scale is common** to all PRGs, antennas and ports of a UE. It preserves the matrix structure: column ratios, singular-value ratios, and therefore the rank. It removes the absolute level, so **the noise power cannot be recovered from the IQ matrix alone**. The SNR is reported separately (the wideband SNR in the report header).
- **FAPI layout** (SCF 222.10.04, Table 3-133): `H[uI*Ng*Np + gI*Np + pI]`, i.e. [UE port][gNB antenna][PRG].
- **ATB1.0 size:** 272 PRG × 4 ant × N_p × 4 B = 4352 B (1 port) or 8704 B (2 ports).

---

## 5. From H to rank (number of UL layers)

### 5.1 Upper bound from the matrix size

For each PRG g, $\mathbf H[g]\in\mathbb C^{N_g\times N_p}$ (rows = gNB antennas, columns = UE SRS ports):

$$
\operatorname{rank}\mathbf H[g] \;\le\; \min(N_g, N_p)
$$

| UE SRS ports N_p | H per PRG | Max observable rank |
|---|---|---|
| 1 (current UE) | 4 × 1 | **1** |
| 2 | 4 × 2 | 2 |
| 4 | 4 × 4 | 4 (OAI caps at 2 because of `pusch_AntennaPorts = 2`) |

The UE transmits port p from its p-th TX chain (codebook usage, TS 38.214 §6.1.1.1). Column p of H is the channel from UE antenna p to all gNB antennas. With one port, the second UE antenna is never sounded, so no algorithm can infer a second layer from SRS.

### 5.2 Effective rank: eigenvalues of the Gram matrix

The useful rank is the number of strong singular values. For N_p = 2, per PRG:

$$
\mathbf G = \mathbf H^H\mathbf H = \begin{bmatrix} a & b\\ b^* & d\end{bmatrix},\quad
a = \sum_{i}|h_{i0}|^2,\; d = \sum_{i}|h_{i1}|^2,\; b = \sum_{i}\overline{h_{i0}}\,h_{i1}
$$

$$
\lambda_{1,2} = \frac{a+d}{2} \pm \sqrt{\Big(\frac{a-d}{2}\Big)^2 + |b|^2}
$$

- λ₁, λ₂ are the squared singular values of H.
- The ratio λ₂/λ₁ (the inverse squared condition number) measures how separable the two streams are:

| λ₂/λ₁ | Interpretation |
|---|---|
| ≈ 0 dB | orthogonal, equal-strength columns: ideal for 2 layers |
| −3 … −10 dB | 2 layers possible if the SNR is high enough |
| < −10 … −15 dB | effectively rank 1 (correlated UE antennas, LOS, or one weak UE TX chain) |

The power imbalance between the UE ports (a vs d) also limits rank 2: with |b| = 0, λ₂/λ₁ = d/a.

**SNR-aware selection (recommended for a scheduler).** With per-PRB SNR ρ and the transmit power split equally across r layers (λ̄ = mean λ):

$$
r^\star = \arg\max_{r\in\{1,2\}} \sum_g \sum_{i=1}^{r}\log_2\!\Big(1 + \frac{\rho_g}{r}\,\frac{\lambda_{i}[g]}{\bar\lambda[g]}\Big)
$$

Rank 2 wins only when $\tfrac{\rho}{2}\lambda_2$ is large enough to pay for halving the power per layer. At 25 dB SNR, rank 2 typically wins when λ₂/λ₁ ≳ −10 dB. At 10 dB SNR the threshold is roughly −3 dB.

### 5.3 What OAI does: `nr_srs_ri_computation()` (`gNB_scheduler_srs.c`)

- **Forced rank 1:** if N_g = 1, N_p = 1, `pusch_Config == NULL` or `maxRank == 1`, then `ul_ri = 0` (1 layer).
- **(N_g, N_p) = (2,2) or (4,2):** only gNB antennas 0 and 1 are used, even with 4 RX antennas.
  - Four PRGs at a time, the real parts and the imaginary parts of the 2×2 sub-matrices are each row-reduced in integer arithmetic (`matrix_rank_128bits`, Gaussian elimination).
  - The two results are added, and the non-zero pivots are counted: `antenna_rank = pivots/4`.
  - `ul_ri` = most frequent value over the 68 four-PRG groups.
- **(2,4) and (4,4)** have their own variants. Any other size hits `AssertFatal`, so a 4-port SRS with 4 RX is handled by the (4,4) branch.
- **TPMI:** `nr_srs_tpmi_estimation()` then picks the TPMI for that rank, maximizing the received power over the codebook. It is implemented for 1 layer only (`ul_ri > 1` → TPMI 0).

**Limitations to keep in mind:**
1. **No noise threshold.** A pivot counts as non-zero whenever the integer result is not exactly 0. With noisy 16-bit IQ, even a rank-1 channel almost never eliminates to exactly 0, so the decision is biased towards full rank whenever 2 ports are configured.
2. **The real and imaginary parts are reduced separately.** That is not the rank of the complex matrix: a complex rank-1 matrix can look like rank 2 in its real and imaginary parts.
3. **Half the antenna information is ignored:** only RX antennas 0 and 1, out of 4.
4. **No use of SNR or of eigenvalue strength.**

So OAI's `UL-RI` is "1 when forced, otherwise most likely 2". It is not a calibrated rank estimate.

### 5.4 Run-time check: the `[SRS-RI]` log

`srs_ri_log()` (`gNB_scheduler_ulsch.c`, tag `SRS_RI_LOG`) computes the eigenvalue ratio of §5.2 for every SRS.indication and prints it next to OAI's decision. Details are in [`OAI_UECAP_FIX_changes.md`](OAI_UECAP_FIX_changes.md) §5.

```
[SRS-RI] f.s RNTI xxxx H 4Rx x 2Tx, 272 PRGs (PRG 1 RB, IQ 16b), TA 31: RX ant pwr dB [..]; port pwr p1/p0 -1.5 dB;
         eig l2/l1 mean -6.2 dB, rank-2 PRGs 230/272 (thr -10 dB) -> SRS est RI 2 | OAI UL-RI 2 (computed), TPMI 0
```

With the current UE (1 SRS port) the line says `H 4Rx x 1Tx ... rank not observable` and `OAI UL-RI 1 (forced 1: UE SRS ports = 1)`. That is the reason for the rank-1 UL in runs 20261126_2 and _3.

---

## 6. 1-port vs 2-port SRS (UE capability n1 vs n2)

The OAI SRS allocation is identical except for the number of ports. The 2 ports **share the same REs**: they are code-multiplexed by cyclic shift, not given more subcarriers or symbols.

| | 1 port (`nrofSRS-Ports ports1`) | 2 ports (`ports2`) |
|---|---|---|
| Comb / offset / symbol / bandwidth / period | comb 2, offset 0, l0 = 12, 1 symbol, C_SRS 61 = 272 PRB, sl160 | **same** |
| REs on air | 272 × 6 = 1632 subcarriers × 1 symbol | **same 1632 REs**. Both ports transmit on them simultaneously |
| Ports (TS 38.211 §6.4.1.4) | 1000 | 1000, 1001 |
| Cyclic shift n_cs | 0 | 0 (port 1000), 4 (port 1001) |
| UE power per port | full | half (−3 dB per port, same total) |
| FAPI SRS PDU `numAntPorts` | 0 (1 port) | 1 (2 ports) |
| cuPHY filter | `W_comb2_nPorts1_{wide,narrow}`, 24×24 | `W_comb2_nPorts2_*`, per-port de-rotation by e^{−jπk} for cs 4 |
| Delay window per port | 16.67 µs | 8.33 µs |
| Per-port estimate SNR | reference | about 3 dB lower (power split) |
| U-plane data received (per RX antenna) | 272 PRB × 12 sc, 1 symbol | **same**: the fronthaul doesn't change |
| SRS.ind channel matrix | 272 PRG × 4 ant × **1** port | 272 PRG × 4 ant × **2** ports |
| Rank observable / OAI PUSCH maxRank | 1 / 1 | 2 / 2 |

**SRS.indication size (codebook, normalized IQ, int16 I + int16 Q = 4 B):**
- **Derivation:** each PRG value is the average of the 6 comb subcarriers of one PRB (`prg_size = 1` from OAI), so the 1632 subcarriers per antenna and port become 272 values.
- **Size:** `9 B header (scf_fapi_norm_ch_iq_matrix_info_t) + numPRGs × N_gNB × N_p × 4 B`

| | Values | Matrix bytes | With header |
|---|---|---|---|
| 1 port | 272 × 4 × 1 = 1088 | 4352 | 4361 |
| 2 ports | 272 × 4 × 2 = 2176 | 8704 | 8713 |
| 4 ports (reference) | 272 × 4 × 4 = 4352 | 17408 | 17417 (= OAI's `channel_matrix[272*2*8*4]` limit) |

The SRS.indication also carries the per-PDU fields (RNTI, handle, TA, usage, report type) and the TLV header (tag, length).

---

## 7. End-to-end summary for ATB1.0

```
RU U-plane (sections 2600/2601, all 12 sc/PRB, sym 12)
  -> order kernel -> UL ST2 buffer [eAxC 0..3][sym][PRB][12]
  -> srsChEstKernel, 68 blocks x (24 comb sc x 4 ant):
       Step 1  z = y * conj(ZC_u=10, N_ZC=1627)                  (comb offset 0, even sc)
       Step 2  H_w = W_wide * conj(e^{j alpha_p k}) z            (ports: cs 0 [,4])
       Step 3  theta = arg(sum H(k+1) H*(k)) / 2                 (delay)
       Step 5  H = W_narrow * conj(e^{j alpha_p k} e^{j 2 theta k}) z
       Step 6  PRG average (prgSize 1 -> 272 PRGs), noise, SNR
       Step 7  cyclic-shift correlation ratio
       Final   wideband SNR, ToA
  -> srsChEstNormalizationKernel: int16, peak = 32768 per UE
  -> SRS.indication (codebook): H[port][ant 0..3][PRG 0..271] + TA
  -> OAI handle_nr_srs_measurements():
       nr_srs_ri_computation()  -> ul_ri (forced 0 when 1 port / maxRank 1)
       nr_srs_tpmi_estimation() -> TPMI
       srs_ri_log()             -> [SRS-RI] eigenvalue-based estimate (log only)
  -> DCI 0_1: nrOfLayers = ul_ri + 1, TPMI
```
