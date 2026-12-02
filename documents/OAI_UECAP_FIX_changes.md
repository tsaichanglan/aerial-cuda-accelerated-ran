# OAI gNB: UE capability fix for UL MIMO layers and SRS ports (`UECAP_FIX`)

**Repo:** `oai5g-gnb`
**Tag:** all changes are marked `UECAP_FIX` in comments.
**Status:**
- `nr_radio_config.c` passes a syntax-only compile with the project's own build flags (host gcc, existing generated ASN.1 headers, stub `netinet/sctp.h`).
- Not yet built into the gNB image or tested with a UE.

Related: [`SRS_ATB1.0_OAI_Aerial_analysis.md`](SRS_ATB1.0_OAI_Aerial_analysis.md), section 1.2.1 (UE SRS TX ports) and section 7 (how OAI decides 2-layer UL).

---

## 1. Problems fixed

The gNB derives the UE's UL layers and SRS ports from `UECapabilityInformation`:

```
pusch maxRank (UL max layers) = min( maxNumberMIMO-LayersCB-PUSCH, pusch_AntennaPorts )
nrofSRS-Ports                 = min( maxNumberSRS-Ports-PerResource, UL max layers )
```

| # | Problem in the previous code | Effect |
|---|---|---|
| 1 | Read `featureSets.featureSetsUplink[0]` and `featureSets.featureSetsUplinkPerCC[0]` regardless of band | If the UE lists another band's feature set first, the gNB may conclude 1 layer / 1 SRS port although the UE supports 2 on n79, so it never schedules 2-layer UL |
| 2 | `ul_feature_setup->supportedSRS_Resources->...` without NULL check (`supportedSRS-Resources` is OPTIONAL) | gNB segfault when building the SRS config for such a UE |
| 3 | `ul_feature_setup_per_cc->mimo_CB_PUSCH->...` without NULL check (`mimo-CB-PUSCH` is OPTIONAL) | gNB segfault when building the PUSCH config / maxRank for such a UE |
| 4 | Parsed values were never logged | Hard to tell why a UE gets 1 or 2 SRS ports |

4-port SRS is **out of scope**. `pusch_AntennaPorts = 2` still caps layers and SRS ports at 2. OAI rank estimation (`nr_srs_ri_computation()`) only supports 2 UE ports.

---

## 2. New logic (`openair2/LAYER2/NR_MAC_gNB/nr_radio_config.c`)

`get_ue_ul_mimo_cap(uecap, band, &source)` follows the TS 38.331 linkage from band to feature set:

```
rf-Parameters.supportedBandCombinationList[i]         keep entries with exactly one NR band == serving band (SA, no CA/EN-DC)
  .featureSetCombination  -> featureSetCombinations[id]   (FeatureSetCombinationId is 0-based)
     [0]                  -> FeatureSetsPerBand            (list of FeatureSet alternatives)
        .nr.uplinkSetNR   -> featureSetsUplink[id-1]      (1-based, 0 = no UL)
           .supportedSRS-Resources.maxNumberSRS-Ports-PerResource            -> SRS ports
           .featureSetListPerUplinkCC[k] -> featureSetsUplinkPerCC[id-1]     (1-based)
              .mimo-CB-PUSCH.maxNumberMIMO-LayersCB-PUSCH                    -> CB-PUSCH layers
```

- It considers every matching band combination and every FeatureSet alternative, and keeps the best one: the most layers, then the most SRS ports.
- **Fallback:** if the UE reports no single-band combination for the serving band, it uses the legacy `featureSetsUplink[0]` / `featureSetsUplinkPerCC[0]`, now NULL-safe.
- Every OPTIONAL field that is absent defaults to 1 layer / 1 port. Out-of-range IDs are skipped.
- The serving band comes from `ServingCellConfigCommon.downlinkConfigCommon.frequencyInfoDL.frequencyBandList[0]` (band 79 here).

### 2.1 Added

| Item | Purpose |
|---|---|
| `#include` of `NR_RF-Parameters.h`, `NR_BandCombinationList.h`, `NR_BandCombination.h`, `NR_BandParameters.h`, `NR_FeatureSets.h`, `NR_FeatureSetCombination.h`, `NR_FeatureSetsPerBand.h`, `NR_FeatureSet.h`, `NR_FeatureSetUplink.h`, `NR_FeatureSetUplinkPerCC.h`, `NR_SRS-Resources.h` | ASN.1 types used by the new code |
| `ue_ul_mimo_cap_t { cb_pusch_layers, srs_ports }` | result type |
| `uecap_mimo_layers_ul()` | `MIMO-LayersUL` → 1/2/4, NULL → 1 |
| `uecap_srs_ports()` | `supportedSRS-Resources.maxNumberSRS-Ports-PerResource` → 1/2/4, NULL → 1 |
| `uecap_cb_pusch_layers_per_cc()` | `mimo-CB-PUSCH.maxNumberMIMO-LayersCB-PUSCH` → 1/2/4, NULL → 1 |
| `uecap_get_ul_feature_set()` | capability of one UL feature set (per-CC max over `featureSetListPerUplinkCC`) |
| `get_serving_band()` / `get_serving_band_from_mac()` | serving NR band from SCC (directly, or via `RC.nrmac[0]`) |
| `get_ue_ul_mimo_cap()` | the band-aware, NULL-safe lookup described above |

### 2.2 Changed

| Function | Before | After |
|---|---|---|
| `get_srs_resource()` | `featureSetsUplink[0]->supportedSRS_Resources->maxNumberSRS_Ports_PerResource` (no NULL check) | `get_ue_ul_mimo_cap(uecap, get_serving_band(scc))`. `nrofSRS-Ports = min(srs_ports, maxMIMO_Layers)` (same formula as before) |
| `ue_supported_ul_layers()` (public; also used by `gNB_scheduler_ulsch.c` for LBRM) | `featureSetsUplinkPerCC[0]->mimo_CB_PUSCH->maxNumberMIMO_LayersCB_PUSCH` (no NULL check on `mimo_CB_PUSCH`) | `get_ue_ul_mimo_cap(uecap, get_serving_band_from_mac()).cb_pusch_layers`. Signature unchanged, so callers are unchanged |
| SRS log | `SRS configured with N ports` | `UID u: UE capability band 79 (<source>): maxNumberSRS-Ports-PerResource X, maxNumberMIMO-LayersCB-PUSCH Y; UL max layers Z -> SRS configured with N ports` |

`set_ul_max_layers()` (`min(ue_supported_ul_layers(uecap), pusch_AntennaPorts)`) and every caller are unchanged and pick up the fix automatically.

---

## 3. How to verify

1. On UE attach, check the gNB log, for example:
   ```
   [NR_RRC] UID 0: UE capability band 79 (band combination for serving band): maxNumberSRS-Ports-PerResource 2, maxNumberMIMO-LayersCB-PUSCH 2; UL max layers 2 -> SRS configured with 2 ports
   ```
   `<source>` is one of:
   - `band combination for serving band`: normal case;
   - `fallback featureSetsUplink[0]/featureSetsUplinkPerCC[0]`: the UE reported no matching single-band combination;
   - `default (no UE capability)`.
2. To cross-check against the raw capability, set `ASN1_debug = 1;` in `log_config` (or pass `--log_config.ASN1_debug 1`). The gNB then prints the UE-NR-Capability XML. Follow `supportedBandCombinationList` → `featureSetCombinations` → `featureSetsUplink` / `featureSetsUplinkPerCC` for band 79.
3. With a 2-TX UE: the RRCReconfiguration has `nrofSRS-Ports ports2` and `maxRank 2`, and after SRS.ind the MAC stats show `UL-RI 2` when the channel supports rank 2.
4. Negative test (optional): a UE or simulated capability without `supportedSRS-Resources` / `mimo-CB-PUSCH` must give 1 port / 1 layer, with no crash.

---

## 4. Files modified

### 4.1 This change (`UECAP_FIX`)

| Repo | File | Change |
|---|---|---|
| oai5g-gnb | `openair2/LAYER2/NR_MAC_gNB/nr_radio_config.c` | includes, new helpers, `get_srs_resource()` SRS-port lookup and log, `ue_supported_ul_layers()` |
| aerial-cubb | `cuPHY/docs/OAI_UECAP_FIX_changes.md` | this document (new) |

### 4.2 All files modified in the SRS work so far (for reference)

| Repo | File | Tag | Topic |
|---|---|---|---|
| oai5g-gnb | `openair2/LAYER2/NR_MAC_gNB/nr_radio_config.c` | `SRS_SSLOT`, `UECAP_FIX` | SRS in special slot (`do_SRS = 2`, `get_srs_slot_offset()`); UE capability fix |
| oai5g-gnb | `openair2/LAYER2/NR_MAC_gNB/gNB_scheduler_ulsch.c` | `SRS_RI_LOG`, `SRS_TPMI_FIX`, `SRS_TPMI_2L` | run-time `[SRS-RI]` log per SRS.ind (section 5); int16 overflow fix in `nr_srs_tpmi_estimation()` (section 6); per-layer 2-layer TPMI metric (section 7) |
| oai5g-gnb | `delta_custom/config/gnb-vnf.sa.band79.273prb.aerial.delta.10d2g2u_srs_ssb.conf` (new) | `SRS_SSLOT` | 10D/2G/2U special slot, `do_SRS = 2` |
| oai5g-gnb | `delta_custom/compose/custom/sa_gnb_aerial_delta_10d2g2u_srs/docker-compose.yaml` (new) | `SRS_SSLOT` | compose variant that mounts the 10d2g2u_srs config |
| workspace | `scripts/config.conf` | `SRS_SSLOT` | `SRS_SSLOT=0/1` switch (default 0) |
| workspace | `scripts/lib/lib_select_gnb_compose_config.sh` | `SRS_SSLOT` | selects the compose variant when `SRS_SSLOT=1` |
| aerial-cubb | `cuPHY-CP/aerial-fh-driver/lib/peer.cpp` | `SRS_SHARE_EAXC` | no duplicate SRS RX flow rule for a shared eAxC |
| aerial-cubb | `cuPHY-CP/cuphydriver/include/cell.hpp` | `SRS_SHARE_EAXC` | `isSrsEaxcSharedWithUl()`, `useCombinedSrsOrder()` |
| aerial-cubb | `cuPHY-CP/cuphydriver/src/common/cell.cpp` | `SRS_SHARE_EAXC` | the above plus a start-up log |
| aerial-cubb | `cuPHY-CP/cuphydriver/src/common/cuphydriver_api.cpp` | `SRS_SHARE_EAXC` | combined SRS processing for shared eAxC; SRS-only slot order task |
| aerial-cubb | `cuPHY-CP/cuphydriver/src/uplink/task_function_ul_aggr.cpp` | `SRS_SHARE_EAXC` | order-kernel cell masks |
| aerial-cubb | `cuPHY-CP/cuphydriver/src/uplink/order_entity.cpp` | `SRS_SHARE_EAXC` | SRS config in the main order kernel, SRS start section ID |
| aerial-cubb | `cuPHY-CP/cuphydriver/include/gpudevice.hpp` | `SRS_SHARE_EAXC` | `srs_section_id_start` launch parameter |
| aerial-cubb | `cuPHY-CP/cuphydriver/src/uplink/order_cuda_kernels.cu` | `SRS_SHARE_EAXC` | SRS sections selected by section ID in the combined order kernel |
| aerial-cubb | `cuPHY/docs/SRS_ATB1.0_OAI_Aerial_analysis.md` (new) | — | analysis |
| aerial-cubb | `cuPHY/docs/SRS_ATB1.0_shared_eAxC_changes.md` (new) | — | Aerial change log |
| aerial-cubb | `cuPHY/docs/SRS_ATB1.0_OAI_special_slot_changes.md` (new) | — | OAI special-slot change log (`SRS_SSLOT`) |

Pre-existing local changes such as the `//YJ` edits in `gNB_scheduler_srs.c` and `fh.cpp` were not made in this work. The docs list them where they matter.

---

## 5. Run-time SRS rank log (`SRS_RI_LOG`)

**File:** `openair2/LAYER2/NR_MAC_gNB/gNB_scheduler_ulsch.c`. Log only: scheduling is unchanged. Disable with `#define SRS_RI_LOG 0`.

`srs_ri_log()` is called in `handle_nr_srs_measurements()` (codebook usage) after `nr_srs_ri_computation()` and `nr_srs_tpmi_estimation()`. It prints one `LOG_I` line per SRS.ind (every 80 ms with `sl160`):

```
[SRS-RI] 392.7 RNTI 3d76 H 4Rx x 1Tx, 272 PRGs (PRG 1 RB, IQ 16b), TA 31: RX ant pwr dB [-1.9 -1.2 -0.6 0.0]; rank not observable with 1 UE SRS port -> SRS est RI 1 | OAI UL-RI 1 (forced 1: UE SRS ports = 1 (H is Nx1)), TPMI 0
[SRS-RI] 392.7 RNTI 3d76 H 4Rx x 2Tx, 272 PRGs (PRG 1 RB, IQ 16b), TA 31: RX ant pwr dB [...]; port pwr p1/p0 0.0 dB; eig l2/l1 mean -4.3 dB, rank-2 PRGs 240/272 (thr -10 dB) -> SRS est RI 2 | OAI UL-RI 2 (computed), TPMI 0
```

| Field | Meaning |
|---|---|
| `H NRx x MTx` | size of the SRS channel estimate: gNB antennas × UE SRS ports. The rank can never exceed min(N, M). With 1 UE port, only rank 1 is observable. |
| `RX ant pwr dB` | power per gNB RX antenna, relative to the strongest. A dead or weak eAxC shows up here. |
| `port pwr p1/p0` | power of UE SRS port 1 relative to port 0 (2+ ports). A large negative value means the UE's second TX chain is weak. |
| `eig l2/l1 mean` | mean over PRGs of the eigenvalue ratio of G = HᴴH (UE ports 0 and 1). Near 0 dB means two well-separated streams. Below about -10 dB, the channel is effectively rank 1. |
| `rank-2 PRGs a/b` | PRGs with l2/l1 ≥ `SRS_RI_LOG_EIG_THR_DB` (-10 dB) |
| `SRS est RI` | 2 when more than half of the PRGs are rank 2, otherwise 1. This estimate is independent of OAI's own algorithm. |
| `OAI UL-RI` + reason | value used by the scheduler (`srs_feedback.ul_ri + 1`). The reason is `computed` (by `nr_srs_ri_computation()`) or `forced 1: ...` (UE SRS ports = 1, 1 gNB antenna, no pusch_Config, pusch maxRank = 1) |

- A null SRS report (`report_type 0`) also logs `[SRS-RI] ... null SRS report`, so missing estimates are visible.
- The periodic MAC stats line now reads `UL-RI 1, TPMI 0, SRS estRI 1 P1 nandB` (estimated RI, UE SRS ports, mean l2/l1).
- `grep "\[SRS-RI\]"` on the gNB log extracts the series.

**Status:** the helper was compiled with `-Wall -Werror` and tested standalone with synthetic matrices (1 port gives RI 1; an orthogonal 2-port channel gives RI 2 at -1.2 dB; identical port columns give RI 1 at -60 dB). The full file could not be syntax-checked on the host because the simde headers are missing. It needs the gNB image rebuild.

---

## 6. TPMI int16 overflow fix (`SRS_TPMI_FIX`)

**File:** `openair2/LAYER2/NR_MAC_gNB/gNB_scheduler_ulsch.c`. All changed lines are marked `SRS_TPMI_FIX`.

### 6.1 Problem

`nr_srs_tpmi_estimation()` computes, for each candidate TPMI, `y[g,p] = Σ_port H[g,port,p]·w[port]` and selects the TPMI with the largest power of `y`. Three places could overflow:

| Place | Before | Overflow when |
|---|---|---|
| `precoded_channel_matrix_re/im` (accumulator of `y`) | `int16_t` | Coherent TPMIs add 2 or 4 port terms, each up to ±32768 after Aerial normalization (algorithm 1 scales the strongest H entry to 32768). The sum wraps modulo 2¹⁶ (GCC), for example 50000 → −15536. |
| `nr_h_times_w()` | returns `c16_t` | `w = −1, ±j` applied to a component equal to −32768 gives +32768, which wraps to −32768. |
| `calc_power_complex()` | `int16_t` input, `x[k]*x[k]` as `int`, `uint32_t` result | With int32 input up to 131072 (4 ports), the square (1.7e10) overflows `int`, and the power overflows `uint32_t`. |

A wrapped value makes a constructive precoder look weak, so the wrong TPMI is chosen. There is no error or log; UL SNR is a few dB lower and the BLER loop lowers the MCS. Background and a worked example: [`UL_layers_decision_OAI_cuBB.md`](UL_layers_decision_OAI_cuBB.md) §2.2.2.

**Impact today:** none in the current setup. `nr_radio_config.c` sets `codebookSubset = nonCoherent`, so only single-weight TPMIs are tried (1 layer) or no search runs (2 layers), and the test UE has 1 SRS port. The fix matters once coherent TPMIs are enabled (`partialAndNonCoherent`, `fullyAndPartialAndNonCoherent`, `ul-FullPowerTransmission fullpowerMode1`).

### 6.2 Change

| Item | Before | After |
|---|---|---|
| `calc_power_complex()` | `uint32_t f(const int16_t *x, const int16_t *y, ...)`, `x[k]*x[k]` | `uint64_t f(const int32_t *x, const int32_t *y, ...)`, `(int64_t)x[k] * x[k]`, `uint64_t` partial powers |
| `nr_h_times_w()` | returns `c16_t` | returns `c32_t` (input stays `c16_t`) |
| `precoded_channel_matrix_re/im` | `int16_t[]` | `int32_t[]` |
| `h_times_w` local | `c16_t` | `c32_t` |
| `max_precoded_signal_power`, `precoded_signal_power` | `uint32_t` | `uint64_t` |
| `SRS_IND_DEBUG` power log | `%i` | `%" PRIu64 "` |

- Both helpers are `static` and used only by `nr_srs_tpmi_estimation()`.
- Value range after the fix: `y` ≤ 4 × 32768 = 131072 (fits int32); Σ y² over 1088 samples ≤ 1.9e13 (fits int64).
- Stack: the two VLAs grow from 2 × N × 2 B to 2 × N × 4 B (N = PRGs × gNB antennas = 1088 here, about 8.7 kB).
- The selection rule is unchanged. In every case without overflow (including today's nonCoherent setup) the selected TPMI is identical.
- The 2-layer metric (both layer columns summed into one `y`) is fixed separately in section 7 (`SRS_TPMI_2L`).

### 6.3 Test

`calc_power_complex()`, `nr_h_times_w()`, the precoder tables, `get_precoder_matrix_coef()` and `nr_srs_tpmi_estimation()` were extracted from the file before and after the change, compiled with `gcc -O2 -Wall -Werror` (with `get_max_tpmi()` stubbed), and run on synthetic 4 RX × 2 port × 272 PRG matrices:

| Case | Expected TPMI | Before | After |
|---|---|---|---|
| in phase, H0 = 30000, H1 = 20000, coherent (TPMI 0–5) | 2 `[1, 1]` | 4 ✗ | 2 ✓ |
| anti-phase, H0 = 30000, H1 = −20000, coherent | 3 `[1, −1]` | 4 ✗ | 3 ✓ |
| H1 = j·H0 (25000), coherent | 5 `[1, −j]` | 2 ✗ | 5 ✓ |
| in phase, small (3000 / 2000), coherent | 2 | 2 ✓ | 2 ✓ |
| in phase 30000 / 20000, nonCoherent (TPMI 0–1) | 0 | 0 ✓ | 0 ✓ |
| peak −32768 on port 0 only, nonCoherent | 0 | 0 ✓ | 0 ✓ |

Large values are wrong before and right after the fix. Small values and the nonCoherent cases are unchanged. The full file was not compiled on the host (simde headers missing). It needs the gNB image rebuild.

---

## 7. 2-layer TPMI metric fix (`SRS_TPMI_2L`)

**File:** `openair2/LAYER2/NR_MAC_gNB/gNB_scheduler_ulsch.c`, `nr_srs_tpmi_estimation()` and the new helper `tpmi_power_scale_x8()`. Changed lines are marked `SRS_TPMI_2L`. It builds on section 6 (int32 / 64-bit arithmetic).

### 7.1 Problem

For 2 layers, the TPMI search added **both layer columns into one sum**:

```
y[g,p] = Σ_port Σ_layer H[g,port,p] · W[port,layer]  =  H·(w_0 + w_1)
metric = power(y)
```

- `H·(w_0 + w_1)` is not a multi-layer quantity. The two layers carry different data, so their contributions do not add coherently at the gNB.
- The W scale factors were ignored. They are the same for every TPMI of a 1-layer table, but differ inside the 2-layer tables (Table 6.3.1.5-4: TPMI 0 is 1/√2, TPMI 1–2 are 1/2; Table 6.3.1.5-5: TPMI 0–13 are 1/2, TPMI 14–21 are 1/(2√2)). Without them, coherent TPMIs get up to 3 dB too much weight.

When it matters:

| UE / config | 2-layer TPMI search runs? | Effect of the old metric |
|---|---|---|
| 2 SRS ports, nonCoherent (**OAI default**) | no (`max_tpmi = 0`) | none, TPMI 0 |
| 2 SRS ports, `fullyAndPartialAndNonCoherent` | yes, TPMI 0–2 | picks TPMI 1/2 for no real reason |
| 4 SRS ports, nonCoherent | yes, TPMI 0–5 (port pairs) | port pair chosen from `|h_a + h_b|²`, so two strong ports in anti-phase cancel and lose to a weak pair |
| 4 SRS ports, partial / full coherent | yes, TPMI 0–13 / 0–21 | as above, plus the scale bias |

With the current test UE (1 SRS port) and with any 2-port UE on OAI's default nonCoherent config, nothing changes.

### 7.2 Change

```
metric(tpmi) = |scale(tpmi)|² · Σ_layer power( H · w_layer )      (power over all PRGs × gNB antennas)
```

- **Loop:** for each layer, the precoded channel `H·w_l` is built and its power added (`calc_power_complex()` per layer). The layer loop moved from inside the port sum to outside it.
- **Scale:** `tpmi_power_scale_x8(ul_ri, num_ue_srs_ports, tpmi)` returns |scale|² in units of 1/8: 1-layer tables return 1 (constant, so 1-layer selection is unchanged); 2 layers / 2 ports: TPMI 0 → 4, TPMI 1–2 → 2; 2 layers / 4 ports: TPMI 0–13 → 2, TPMI 14–21 → 1.
- **Unchanged:** argmax selection, ties keep the lowest TPMI (strict `>`), `ul_ri > 1` still returns 0, `get_max_tpmi()` and the full-power `additional_max_tpmi` handling.
- Value range: per layer ≤ 1.7e10, × 2 layers × 4 ≤ 1.4e11, fits `uint64_t`.

**Why this metric:** it is the total received signal power of all layers, Σ_l ‖H w_l‖², the multi-layer version of the 1-layer metric. It does not need the noise level, which the SRS.ind IQ matrix does not carry.

- **2 ports, 2 layers:** every TPMI of Table 6.3.1.5-4 has W·Wᴴ = ½·I, so Σ_l ‖H w_l‖² = ½·trace(HᴴH) is the same for all three. The result is a tie, and TPMI 0 (non-coherent, the safest choice) is kept. This is correct: with a full-rank unitary precoder, the capacity log det(I + ρ·Wᴴ HᴴH W) is also the same for every TPMI, so there is nothing to gain from TPMI 1–2.
- **4 ports, 2 layers:** WWᴴ is not proportional to I, so the metric does tell TPMIs apart, for example it picks the two strongest ports for nonCoherent TPMI 0–5.
- **Limit:** inter-layer interference is not modelled. A capacity or MMSE-SINR metric would need the SRS SNR in L2. Integer truncation in `calc_power_complex()` can break an exact tie by a few counts; with 2 ports / 2 layers, check the `SRS_IND_DEBUG` power log if a TPMI other than 0 shows up.

### 7.3 Test

Extracted before/after (same method as 6.3), `gcc -O2 -Wall -Werror`, 4 RX × 272 PRG:

| Case | Expected | Before | After |
|---|---|---|---|
| 1L 2P in phase, coherent | 2 | 2 | 2 |
| 1L 2P anti-phase, coherent | 3 | 3 | 3 |
| 1L 2P h1 = j·h0, coherent | 5 | 5 | 5 |
| 1L 2P nonCoherent | 0 | 0 | 0 |
| 2L 2P nonCoherent (no search) | 0 | 0 | 0 |
| 2L 2P coherent, generic channel (unitary W: tie) | 0 | 1 ✗ | 0 ✓ |
| 2L 2P coherent, ports in phase | 0 | 0 | 0 |
| 2L 4P nonCoherent, ports 1, 3 strong, anti-phase | 4 (ports 1, 3) | 0 ✗ | 4 ✓ |
| 2L 4P nonCoherent, ports 0, 2 strong, anti-phase | 1 (ports 0, 2) | 0 ✗ | 1 ✓ |
| 2L 4P nonCoherent, ports 0, 1 strong | 0 (ports 0, 1) | 0 | 0 |

1-layer results are unchanged. The full file was not compiled on the host (simde headers missing). It needs the gNB image rebuild.
