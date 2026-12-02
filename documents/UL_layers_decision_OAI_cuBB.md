# How OAI (L2) and cuBB (L1) decide the number of uplink layers

**System:** ATB1.0. OAI gNB (`oai5g-gnb`) + Aerial cuBB (`aerial-cubb`), Delta 4T4R RU, n79, µ = 1, 273 PRB, codebook-based PUSCH.

Related:
- [`SRS_chEst_rank_estimation.md`](SRS_chEst_rank_estimation.md): SRS channel estimation math and rank theory;
- [`OAI_UECAP_FIX_changes.md`](OAI_UECAP_FIX_changes.md): UE capability parsing and the `[SRS-RI]` log;
- [`SRS_ATB1.0_OAI_Aerial_analysis.md`](SRS_ATB1.0_OAI_Aerial_analysis.md): SRS allocation and fronthaul.

---

## Summary

- **OAI decides the layer count. cuBB only executes it.** OAI picks the layers per PUSCH, signals them to the UE in DCI 0_1 (precoding information + antenna ports), and puts the same value in the FAPI UL_TTI PUSCH PDU (`nrOfLayers`, `dmrsPorts`). cuBB receives exactly that many layers. It never chooses a rank.
- **The decision chain:**
  ```
  UE capability -> RRC caps (maxRank, nrofSRS-Ports) -> SRS -> cuPHY H estimate
    -> OAI RI (+TPMI) -> DCI 0_1 + PUSCH PDU -> cuPHY PUSCH Rx
  ```
  Every stage can cap the result at 1.
- **In the 20261126 runs the cap is the UE.** It reports 1 CB-PUSCH layer and 1 SRS port on n79, so OAI configures `maxRank 1` and a 1-port SRS, and every PUSCH is 1 layer.

---

## 1. The decision chain

| # | Stage | Who | Code | Result (ATB1.0) |
|---|---|---|---|---|
| 1 | UE capability | UE → gNB | `get_ue_ul_mimo_cap()` (`nr_radio_config.c`, `UECAP_FIX`) | n79: `maxNumberMIMO-LayersCB-PUSCH`, `maxNumberSRS-Ports-PerResource` (current UE: 1 / 1) |
| 2 | UL max layers | OAI RRC | `set_ul_max_layers()` = min(UE layers, `pusch_AntennaPorts`) | min(1, 2) = **1** |
| 3 | PUSCH-Config | OAI RRC | `config_pusch()` | `txConfig codebook`, `codebookSubset nonCoherent`, `maxRank` = step 2 |
| 4 | SRS-Config | OAI RRC | `get_srs_resource()` | `nrofSRS-Ports` = min(UE SRS ports, step 2) = **1**, usage codebook, sl160 |
| 5 | DCI format | OAI MAC | `UL_BWP->dci_format` (`gNB_scheduler_primitives.c`) | 0_1 in the UE-specific search space (`formats0_1_And_1_1`). 0_0 in common SS / fallback → always 1 layer |
| 6 | SRS reception and channel estimate | cuBB | order kernel → `srsChEstKernel` → normalization | `H[PRG][4 ant][N_p ports]` in SRS.indication |
| 7 | UL rank | OAI MAC | `nr_srs_ri_computation()` → `srs_feedback.ul_ri` | forced 0 (1 layer) when N_p = 1 or maxRank = 1 |
| 8 | TPMI | OAI MAC | `nr_srs_tpmi_estimation()` | 1 layer: best TPMI. 2 layers: 0 (identity, the only choice for nonCoherent) |
| 9 | Layers per PUSCH | OAI MAC | `get_ul_nrOfLayers()` = 1 for DCI 0_0, else `ul_ri + 1` | used for TBS (`nr_find_nb_rb`), DMRS, MCS |
| 10 | DCI 0_1 fields | OAI MAC | `compute_precoding_information()`, `antenna_ports.val = 0` | TPMI / layer field. Antenna ports 0 → DMRS port 0 (1 layer) or ports 0,1 (2 layers) |
| 11 | FAPI PUSCH PDU | OAI → cuBB | `prepare_pusch_pdu()`: `nrOfLayers`, `dmrs_ports = (1 << nrOfLayers) − 1` | `num_of_layers`, `dmrs_ports` bitmap |
| 12 | PUSCH reception | cuBB | `scf_5g_slot_commands.cpp`: `ue.nUeLayers = num_of_layers`, `ue.dmrsPortBmsk = dmrs_ports` | ChEst per DMRS port, MMSE-IRC 4 RX × N_L, LDPC |

Retransmissions reuse the layer count of the first transmission (`retInfo->nrOfLayers`).

---

## 2. OAI in detail

### 2.1 Static caps (RRC, at UE attach)

```
UL max layers  = min( UE maxNumberMIMO-LayersCB-PUSCH(n79) , pusch_AntennaPorts )   -> PUSCH-Config.maxRank
nrofSRS-Ports  = min( UE maxNumberSRS-Ports-PerResource(n79) , UL max layers )      -> SRS-Resource
```

- `pusch_AntennaPorts = 2` in the gNB conf. It is the gNB's maximum, not what the UE gets.
- With `UECAP_FIX`, the UE values come from the feature set of the band combination that contains n79, not from `featureSetsUplink[0]`.
- These values are fixed until the next RRCReconfiguration.

### 2.2 Dynamic rank (MAC, every SRS report)

`handle_nr_srs_measurements()` runs for each SRS.indication (codebook usage), every 80 ms with sl160:

```
if N_p == 1  or  N_gNB == 1  or  maxRank == 1   ->  ul_ri = 0            (1 layer)
else                                              ul_ri = nr_srs_ri_computation(H)   (0 or 1)
tpmi = nr_srs_tpmi_estimation(H, ul_ri)           (ul_ri > 0 -> TPMI 0)
```

- **Until the first valid report** `ul_ri = 0`, so the first PUSCHs after attach are always 1 layer.
- **Reports that leave UL-RI unchanged:** a null report (`report_type 0`) or `TA = 0xFFFF`.
- **OAI's RI algorithm is crude.** It uses RX antennas 0/1 only, reduces the real and imaginary parts separately, and has no noise threshold, so with a 2-port SRS it most likely returns 2. See `SRS_chEst_rank_estimation.md` §5.3.
- **The `[SRS-RI]` log** prints an eigenvalue-based estimate next to OAI's value.

#### 2.2.1 From a per-PRG SRS report to one rank and one TPMI

The SRS.indication carries H **per PRG** (OAI `prg_size = 1`, so 272 PRGs, one H per PRB). OAI uses every PRG, but it does not schedule per PRG. It reduces the whole band to **one rank and one TPMI**, and rank and TPMI are reduced in different ways:

| Decision | How the PRGs are combined | Code |
|---|---|---|
| **Rank (UL-RI)** | Rank per PRG (or per group of 2–4 PRGs), then a **majority vote** (mode) across the band | `nr_srs_ri_computation()`, `openair2/LAYER2/NR_MAC_gNB/gNB_scheduler_srs.c` |
| **TPMI** | For each codebook entry, apply W to H in every PRG, sum the **power over all PRGs and antennas**, pick the largest | `nr_srs_tpmi_estimation()`, `openair2/LAYER2/NR_MAC_gNB/gNB_scheduler_ulsch.c` |
| **PRB allocation, MCS** | SRS H not used | `pf_ul()` allocates contiguous RBs; MCS comes from the BLER loop |

Both run once per SRS.indication in `handle_nr_srs_measurements()`. The results are kept in `sched_ctrl->srs_feedback.{ul_ri, tpmi}` and used for every PUSCH until the next SRS report.

**Matrix layout.** OAI reads `channel_matrix[uI·Ng·Np + gI·Np + pI]` as `c16_t`, i.e. memory order `[UE port][gNB antenna][PRG]` with PRG varying fastest. Aerial's `tChEstToL2` has dimensions `{prg, ant, port}`, and cuPHY varies the first dimension fastest, so the two orders match.

**Rank: per-PRG Gaussian elimination, then majority vote** (4 RX × 2 ports case):
- Each loop step takes **4 PRGs**, packed as 2×2 matrices using **only RX antennas 0 and 1**; antennas 2 and 3 are ignored.
- `matrix_rank_128bits()` runs integer Gaussian elimination **separately on the real and imaginary parts**, then the results are added.
- The result is "rank 2" only if all 4 pivots are non-zero (`count_pivots / 4`). There is no noise threshold: any non-zero integer counts.
- `antenna_rank[]` holds one value per 4-PRG group (68 groups for 272 PRGs). `ul_ri = most_frequent_ri(...)` takes the mode over the groups.
- The 2×4 and 4×4 cases follow the same pattern with groups of 2 and 1 PRGs.

So rank is decided band-wide by a vote, not by averaging. It ignores SNR, and splitting real and imaginary parts is not a valid complex rank test. The `[SRS-RI]` log (section 5) instead computes the complex 2×2 Gram-matrix eigenvalues per PRG, with a −10 dB threshold and a >50 % vote, and also prints the band-average λ2/λ1.

**TPMI: wideband, chosen by maximum power.** For each TPMI in the allowed set (`get_max_tpmi()`, nonCoherent here):

```
for each PRG p, gNB antenna g:  y[g,p] = Σ_port H[g,port,p] · w[port]     (coherent across UE ports)
P(tpmi)  = calc_power_complex(y over all g, p)                      (power over PRG × antenna)
tpmi_sel = argmax P
```

- **One TPMI for the whole band.** The codebook is applied in each PRG, but the selection metric sums power over all PRGs. That is the right approach for wideband TPMI (one TPMI per DCI 0_1).
- `calc_power_complex()` returns the variance E[x²] − E[x]² of the real and imaginary parts over all PRG × antenna samples, which is roughly the mean power.
- `w` takes the values {0, ±1, ±j} (`nr_h_times_w()`); the 1/√2 codebook scaling is left out because it does not change the argmax.
- **2 layers:** `if (ul_ri > 1) return 0` rejects only 3+ layers (`ul_ri` counts from 0). For 2 layers with nonCoherent 2 ports, `get_max_tpmi()` returns 0, so the search loop does not run (`end_tpmi_loop > 0` is false) and TPMI 0 = (1/√2)·[1 0; 0 1] is used. When the loop runs (coherent subset, or 4 SRS ports), the metric is now the per-layer power Σ_l ‖H·w_l‖² with the W scale applied (`SRS_TPMI_2L`, 2.2.3). Before, both layer columns were summed into one `y` = `H·(w₀ + w₁)`.

**Then** (2.3): `get_ul_nrOfLayers()` returns `ul_ri + 1` for DCI 0_1; `compute_precoding_information()` encodes TPMI and the layer count in the DCI 0_1 "Precoding information and number of layers" field; the PUSCH PDU carries `nrOfLayers` and `dmrs_ports = (1<<L) − 1`. cuBB just follows these values, and the UE applies W.

**Issues worth knowing:**
1. **int16 overflow in TPMI: fixed (`SRS_TPMI_FIX`).** `precoded_channel_matrix_re/im` were `int16_t` and added up `h·w` over the UE ports. Aerial's normalization (algorithm 1) scales the strongest H entry to 32768, so `|h0 + h1|` could exceed int16 and wrap around, corrupting the power metric. It was latent with today's config (`codebookSubset = nonCoherent`: single-weight TPMIs for 1 layer, no search for 2 layers) and would appear with coherent TPMIs, or with 4 SRS ports and 2 layers. Now int32 accumulation and 64-bit power (2.2.2, 2.2.4).
2. **Rank uses only RX 0/1 and needs no noise threshold.** With 4 RX it ignores half of the measurement and can report rank 2 on noise. Use `[SRS-RI]` as the reference.
3. **No frequency-selective use.** The 272-PRG detail only provides more samples for these two wideband decisions. Precoding per sub-band would need TPMI per PRG plus scheduler support, and NR UL codebook PUSCH has only wideband TPMI anyway.

**For the current test UE** (1 SRS port, 1 layer, section 6), both functions exit early (`num_ue_srs_ports == 1`), giving RI 1 and TPMI 0. None of the above has any effect until a 2-port UE is used.

#### 2.2.2 Why the int16 overflow in `nr_srs_tpmi_estimation()` should be fixed

**Status:** **fixed** under tag `SRS_TPMI_FIX` (see [`OAI_UECAP_FIX_changes.md`](OAI_UECAP_FIX_changes.md) §6; needs the gNB image rebuild). Before the fix it was latent: it cannot happen with today's OAI config. `nr_radio_config.c` always sets `codebookSubset = nonCoherent`, so for 2 ports and 1 layer `get_max_tpmi()` allows only TPMI 0–1, each with one non-zero weight, and for 2 layers `get_max_tpmi()` returns 0 so the search loop does not run. It still matters, for the reasons below.

**1. The value range overflows.** With `srs_chest_tol2_normalization_algo_type: 1` (the default), `srsChEstNormalizationKernel` (`cuPHY/src/cuphy/srs_chEst/srs_chEst.cu`) scales each UE's matrix so that the **strongest entry has magnitude 32768**:

```cpp
float scale = 32768.0f * rsqrtf(peak |H|^2);
res.x = static_cast<int16_t>(scale * tmp.x);
```

OAI then adds port contributions in int16 (`gNB_scheduler_ulsch.c`, `nr_srs_tpmi_estimation()`):

```c
int16_t precoded_channel_matrix_re[...];
precoded_channel_matrix_re[i] += h_times_w.r;     // summed over UE ports (and layers)
```

`w` is one of {0, ±1, ±j}, so each term can be up to ±32768:

| Codebook entries tried | Non-zero weights per column | Worst-case sum | Fits int16? |
|---|---|---|---|
| 2 ports, TPMI 0–1 (nonCoherent, **current**) | 1 | 32768 | yes |
| 2 ports, TPMI 2–5 (coherent) | 2 | 65536 | **no** |
| 4 ports, TPMI 4–11 (partial) | 2 | 65536 | **no** |
| 4 ports, TPMI 12–27 (full) | 4 | 131072 | **no** |

When the sum falls outside the int16 range, converting it back to int16 is implementation-defined in C. GCC wraps it modulo 2¹⁶, so a large positive value turns into a negative one.

**2. It is not a rare corner case.** For in-phase ports, `|h0 + h1|` exceeds 32767 whenever `|h0|` and `|h1|` are above about 16384, i.e. within 6 dB of the peak. In a flat or LoS channel most PRGs are that close to the peak. So the overflow would hit most of the band, and it hits most often in exactly the case coherent precoding is meant for.

**3. Effect on TPMI selection.** Example with one antenna and one PRG, H0 = 30000 and H1 = 20000 (in phase), coherent subset enabled:

| TPMI | w | Correct y | int16 y | Power OAI computes |
|---|---|---|---|---|
| 0 | [1, 0] | 30000 | 30000 | 9.0e8 |
| 1 | [0, 1] | 20000 | 20000 | 4.0e8 |
| **2** | [1, 1] | **50000** | **−15536** (wrapped) | 2.4e8 |
| 3 | [1, −1] | 10000 | 10000 | 1.0e8 |

- OAI picks **TPMI 0**. The right choice is **TPMI 2**: with the 1/√2 scaling, |50000|²/2 = 1.25e9 against 4.5e8, about **4.4 dB** more array gain.
- The wrapped value can also land near zero or flip sign, so a precoder that adds the ports constructively can look like the worst one.
- `calc_power_complex()` subtracts the mean, so wrapped samples shift the mean and distort the power of the remaining samples too.

**4. The error does not show up anywhere.** The selected TPMI goes into DCI 0_1. The UE uses it, the received SNR is lower, and the BLER loop lowers the MCS to compensate. Nothing crashes and nothing is logged; the only symptom is lower UL throughput than expected with coherent codebooks. So once a coherent `codebookSubset` or full-power mode 1 is enabled, it would look like "coherent precoding brings no gain". Fix it before that test.

**5. The fix is small and has no runtime cost.** Widen the accumulator, and widen `calc_power_complex()` too. Its `x[k]*x[k]` is an `int` multiply and it returns `uint32_t`; both overflow once the inputs go above int16 (131072² ≈ 1.7e10).

```c
int32_t precoded_channel_matrix_re[num_prgs * num_gnb_antenna_elements];
int32_t precoded_channel_matrix_im[num_prgs * num_gnb_antenna_elements];
uint64_t max_precoded_signal_power = 0;
...
static uint64_t calc_power_complex(const int32_t *x, const int32_t *y, const uint32_t size)
{
  int64_t sum_x = 0, sum_x2 = 0, sum_y = 0, sum_y2 = 0;
  for (uint32_t k = 0; k < size; k++) {
    sum_x += x[k];  sum_x2 += (int64_t)x[k] * x[k];
    sum_y += y[k];  sum_y2 += (int64_t)y[k] * y[k];
  }
  return (uint64_t)(sum_x2 / size - (sum_x / size) * (sum_x / size))
       + (uint64_t)(sum_y2 / size - (sum_y / size) * (sum_y / size));
}
```

- `calc_power_complex()` is only used by `nr_srs_tpmi_estimation()`.
- Stack use goes from 2 × 1088 × 2 B to 2 × 1088 × 4 B (272 PRGs × 4 antennas), which is negligible.
- The selected TPMI is unchanged in every case that does not overflow, including today's nonCoherent setup, so the change cannot make anything worse.

**Summary:** a latent bug that would pick the wrong TPMI exactly in the coherent-precoding case it exists for, with no error and no log, only a few dB of lost UL SNR. The fix is a two-line type change. It is not urgent for the current setup (1-port UE, nonCoherent), but it should be in place before coherent codebooks or 2-port UEs are tested.

#### 2.2.3 2-layer precoding: TPMI 0 = (1/√2)·[1 0; 0 1]

For 2 layers on 2 UE antenna ports, TS 38.211 Table 6.3.1.5-4 (OAI `table_38211_6_3_1_5_4` in `gNB_scheduler_ulsch.c`) defines:

| TPMI | W (rows = UE antenna ports, columns = layers) | Coherence | Allowed by `codebookSubset` |
|---|---|---|---|
| **0** | **(1/√2) · [1 0; 0 1]** | non-coherent | all subsets (**the only one for nonCoherent**) |
| 1 | (1/2) · [1 1; 1 −1] | fully coherent | `fullyAndPartialAndNonCoherent` |
| 2 | (1/2) · [1 1; j −j] | fully coherent | `fullyAndPartialAndNonCoherent` |

With TPMI 0, layer 0 is sent on port 0 and layer 1 on port 1, with no mixing. The 1/√2 splits the transmit power equally between the two ports. It is the only 2-layer option for a UE without phase coherence between its TX chains, and it is what OAI uses.

**In OAI:**
- `nr_radio_config.c` hard-codes `codebookSubset = nonCoherent`, so for 2 ports and 2 layers `get_max_tpmi()` returns `max_tpmi = 0`.
- In `nr_srs_tpmi_estimation()`, `if (ul_ri > 1) return 0` rejects only 3+ layers (`ul_ri` counts from 0), so 2 layers (`ul_ri = 1`) do enter the function. The loop condition `end_tpmi_loop > 0` is false, though, so no search runs and `tpmi_sel = 0`.
- `compute_precoding_information()` encodes "2 layers, TPMI 0" into the DCI 0_1 field "Precoding information and number of layers" (TS 38.212 Table 7.3.1.1.2-4). The UE maps layer *i* to port *i*.
- The PUSCH PDU has `nrOfLayers = 2` and `dmrs_ports = 0b11` (DMRS ports 0 and 1).

**In cuBB:** the two layers are separated by the MIMO equalizer, using the DMRS channel estimate. L1 does not need to know the UE's TPMI, because the DMRS goes through the same precoder as the data, so the estimate already includes W.

**Fixed (`SRS_TPMI_2L`, see [`OAI_UECAP_FIX_changes.md`](OAI_UECAP_FIX_changes.md) §7).** Before the fix, when the 2-layer TPMI search ran (coherent subset, or 4 SRS ports), its metric was not valid for 2 layers:
- Both layer columns are summed into one `y`, so it scores `H·(w₀ + w₁)` instead of per-layer power or capacity.
- Even TPMI 0 then computes `h0 + h1`, so the int16 overflow (2.2.2) also hits the 2-layer case.

Now the metric is |scale|²·Σ_l ‖H·w_l‖², with int32 accumulation (2.2.2). For 2 ports / 2 layers all three TPMIs have W·Wᴴ = ½·I, so they tie and TPMI 0 is kept, which is correct because the capacity is also the same for all of them. For 4 ports / 2 layers the metric picks the strongest port pair or combination. Inter-layer interference is not modelled; that would need the SRS SNR in L2.

#### 2.2.4 TPMI fixes applied (`SRS_TPMI_FIX`, `SRS_TPMI_2L`)

Both fixes are in `nr_srs_tpmi_estimation()` (`openair2/LAYER2/NR_MAC_gNB/gNB_scheduler_ulsch.c`). Full change log and tests: [`OAI_UECAP_FIX_changes.md`](OAI_UECAP_FIX_changes.md) §6 and §7. Summary: [`SRS_ATB1.0_OAI_Aerial_analysis.md`](SRS_ATB1.0_OAI_Aerial_analysis.md) §7.1.

| Tag | Bug | Fix | Explained in |
|---|---|---|---|
| `SRS_TPMI_FIX` | int16 overflow of the precoded channel (coherent TPMIs wrap around, e.g. 50000 → −15536); also in `nr_h_times_w()` and `calc_power_complex()` | `int32_t` accumulators, `c32_t` from `nr_h_times_w()`, 64-bit squares and power | 2.2.2 |
| `SRS_TPMI_2L` | 2-layer metric summed both layer columns into one `y = H·(w₀ + w₁)`; W scale factors (different inside the 2-layer tables) ignored | metric = \|scale\|² · Σ_layer power(H·w_layer), helper `tpmi_power_scale_x8()` | 2.2.3 |

TPMI selection after both fixes:

```
for each allowed TPMI:
    P = 0
    for each layer l:
        y[g,p] = Σ_port H[g,port,p] · W[port,l]             (int32)
        P     += calc_power_complex(y over all g, p)        (64-bit)
    P *= |scale(TPMI)|²                                     (tpmi_power_scale_x8, units of 1/8)
TPMI = argmax P   (ties keep the lowest TPMI)
```

| Case | Result after the fix |
|---|---|
| 1 layer | same rule as before without wrap-around; identical whenever nothing overflowed |
| 2 ports, 2 layers | all TPMIs tie (W·Wᴴ = ½·I), TPMI 0 kept, which is correct (equal capacity) |
| 4 ports, 2 layers | picks the strongest port pair / combination |
| Not modelled | inter-layer interference (would need the SRS SNR in L2) |

**Test:** extracted before/after, `gcc -O2 -Wall -Werror`, synthetic 4 RX × 272 PRG channels.
- `SRS_TPMI_FIX`: 3 of 6 cases wrong before, 6 of 6 right after.
- `SRS_TPMI_2L`: 1-layer results unchanged. 2-layer cases: 3 of 6 wrong before, 6 of 6 right after.

**Effect on the current setup:** none (1-port UE, nonCoherent). Both need the gNB image rebuild.

### 2.3 Per-PUSCH use

`pf_ul()` takes `nrOfLayers = get_ul_nrOfLayers()`. With 2 layers:
- TBS doubles for the same PRBs and MCS (`nr_find_nb_rb(..., nrOfLayers, ...)`);
- DMRS ports {0,1} (DMRS type 1, CDM group 0, antenna-ports value 0);
- the DCI precoding field selects "2 layers, TPMI 0" from TS 38.212 Table 7.3.1.1.2-4 (nonCoherent);
- power headroom: `delta_TF = 0` for > 1 layer (`compute_ph_mcs_factor`).

---

## 3. cuBB in detail

cuBB has **no rank decision and no rank-related configuration**:
- `eAxC_id_pusch: [0,1,2,3]` gives the 4 RX streams.
- **PUSCH:** the FAPI PDU sets `nUeLayers` and the DMRS port bitmap. cuPHY estimates one channel per DMRS port per RX antenna and runs an MMSE-IRC equalizer of size 4 RX × N_L layers. Supported up to `MAX_N_LAYERS_PUSCH = 8` per UE group, and 4 RX supports up to 4 layers.
- **TPMI is not used by L1.** The precoder is applied in the UE, and the DMRS are precoded the same way, so the receiver sees the effective channel H·W directly.
- **SRS:** cuPHY only measures. It reports H per PRG, SNR and ToA; the rank math is in L2.
- **LBRM:** when enabled, the adapter assumes `maxLayers = 4`, independent of the actual layers.

So 2-layer UL needs **no cuBB change**, provided that SRS is received correctly (the shared-eAxC fix, tag `SRS_SHARE_EAXC`) and the PUSCH PDU says 2 layers.

---

## 4. How to get 2-layer UL: checklist

| # | Requirement | Status in ATB1.0 | Action |
|---|---|---|---|
| 1 | **The UE supports 2 TX on n79**: feature set for the n79 combination with `maxNumberMIMO-LayersCB-PUSCH ≥ 2` and `maxNumberSRS-Ports-PerResource ≥ 2` | ❌ the current UE reports 1 / 1 (gNB log `UE capability band 79 ...`) | **Blocker.** Use a UE/CPE that supports 2-layer UL MIMO on n79. Many devices support UL MIMO only on some bands. Confirm with `ASN1_debug = 1` (UE capability XML) or the `UE capability band 79` log line |
| 2 | gNB allows 2 ports: `pusch_AntennaPorts = 2` | ✅ | — |
| 3 | SRS enabled, codebook usage | ✅ `do_SRS = 1` (or 2 for the special slot) | — |
| 4 | DCI 0_1 in the UE-specific search space | ✅ `formats0_1_And_1_1` | — |
| 5 | RRC gives `maxRank 2` and `nrofSRS-Ports ports2` | follows from 1 + 2 | check the log: `UL max layers 2 -> SRS configured with 2 ports` |
| 6 | SRS received and reported (non-null, valid TA) | ✅ with the shared-eAxC fix | `[SRS-RI] ... H 4Rx x 2Tx`, no `null SRS report` |
| 7 | The channel supports rank 2 | depends on the radio setup | `[SRS-RI]` eig l2/l1 ≳ −10 dB and port power p1/p0 within a few dB. Avoid a strong LOS with closely spaced UE antennas. Use a cable setup with separate paths per UE TX for lab tests |
| 8 | OAI picks RI 2 | automatic once 1, 5 and 6 hold | MAC stats `UL-RI 2` |
| 9 | Enough SNR and power | 2 layers split the UE power, −3 dB per layer | PH and SNR in MAC stats. Expect a lower MCS per layer |
| 10 | cuBB decodes 2 layers | no change needed | check the PUSCH CRC / BLER with `NPRB`, `MCS`, `UL-RI 2` |
| 11 | Correct TPMI from SRS | ✅ `SRS_TPMI_FIX`, `SRS_TPMI_2L` in the source (2.2.4); needs the gNB image rebuild | only matters with 4 SRS ports or a coherent `codebookSubset`; with 2 ports nonCoherent, 2 layers always use TPMI 0 (1 layer: TPMI 0 or 1, no overflow). Check `TPMI` in the MAC stats / `[SRS-RI]` |

**Lab-only shortcut (not implemented).** With a 2-TX-capable UE, `ul_ri` can be forced to 1 in `handle_nr_srs_measurements()` (always 2 layers) to test cuBB's 2-layer decoding regardless of OAI's RI estimate. This cannot work with the current 1-TX UE: it was configured with `maxRank 1`, so it cannot transmit 2 layers.

**Not needed for 2 layers:** 4-port SRS, `pusch_AntennaPorts = 4`, or any cuBB / RU configuration change.

---

## 5. Logs to check

| Log | Where | Meaning |
|---|---|---|
| `UID n: UE capability band 79 (...): maxNumberSRS-Ports-PerResource X, maxNumberMIMO-LayersCB-PUSCH Y; UL max layers Z -> SRS configured with N ports` | OAI RRC, at attach | static caps (steps 1–4) |
| `[SRS-RI] ... H 4Rx x NTx ... SRS est RI r | OAI UL-RI R (reason), TPMI t` | OAI MAC, every SRS.ind | dynamic rank (steps 6–8) |
| `UE xxxx: UL-RI R, TPMI t, SRS estRI r Pn x.xdB` | OAI MAC stats, periodic | current layers used for PUSCH |
| `ulsch_rounds ... BLER ... MCS ... NPRB ...` | OAI MAC stats | whether the 2-layer PUSCH decodes |

---

## 6. Test UE capability (decoded from `logs/gnb.pcap`, 2026-11-26)

**Source:** NGAP `UERadioCapabilityInfoIndication` (gNB → AMF), decoded in three steps: `UERadioAccessCapabilityInformation` → `UE-CapabilityRAT-ContainerList` → `UE-NR-Capability` (966 bytes). The decoders were built from OAI's generated asn1c sources for x86.

| Item | n78 | n79 |
|---|---|---|
| Band combination (single band, SA) | `supportedBandCombinationList[0]` → featureSetCombination 1 | `supportedBandCombinationList[1]` → featureSetCombination 0 |
| Feature sets | DL set 2 / UL set 2 | DL set 1 / UL set 1 |
| **UL `maxNumberSRS-Ports-PerResource`** | **n1** | **n1** |
| **UL `maxNumberMIMO-LayersCB-PUSCH`** | **oneLayer** | **oneLayer** |
| `maxNumberSRS-ResourcePerSet` (CB) | 1 | 1 |
| `srs-TxSwitch` (`supportedSRS-TxPortSwitch`) | **t1r4** | **t1r4** |
| `pusch-TransCoherence` | nonCoherent | nonCoherent |
| `maxNumberMIMO-LayersPDSCH` | fourLayers | fourLayers |
| UL modulation / `pusch-256QAM` | qam256 / supported | qam256 / supported |
| UL bandwidth, SCS | 100 MHz (and 90 MHz), 30 kHz | 100 MHz, 30 kHz |
| `ue-PowerClass` | pc2 | pc2 |

**Conclusion:** the UE is **1T4R** on both bands: one TX chain, with SRS antenna switching t1r4 for DL reciprocity. It cannot transmit 2 PUSCH layers or a 2-port SRS on n78 or n79. The gNB log `maxNumberSRS-Ports-PerResource 1, maxNumberMIMO-LayersCB-PUSCH 1` is correct, and switching the cell to n78 would not help. 2-layer UL needs a 2T UE (look for `twoLayers` and `n2` in its capability).
