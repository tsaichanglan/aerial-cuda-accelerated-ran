# OAI gNB changes: SRS in the special slot (10D / 2G / 2U) (`SRS_SSLOT`)

**Goal:** configure the TDD special slot with **10 DL + 2 guard + 2 UL symbols**, and place the periodic SRS on the **UL symbols of the special slot** instead of the full UL slots.

**Repo:** `oai5g-gnb` (workspace branch `ATB1.0`).

**Tag:** all changes are marked `SRS_SSLOT` in comments (renamed from `ATB1.0`).

**Status:**
- `nr_radio_config.c` passes a syntax-only compile with the project's build flags (host gcc, existing generated ASN.1 headers, stub `netinet/sctp.h`).
- Not yet built into the gNB image or tested with a UE.

---

## 0. Which files have to be modified for SRS in the special slot

| Layer | File | Needs change? | Why |
|---|---|---|---|
| OAI config | `delta_custom/config/gnb-vnf.sa.band79.273prb.aerial.delta.10d2g2u_srs_ssb.conf` (new) | **yes** | `nrofUplinkSymbols = 2` (2 guard + 2 UL in the special slot), `do_SRS = 2` |
| OAI MAC/RRC | `openair2/LAYER2/NR_MAC_gNB/nr_radio_config.c` | **yes** | Stock OAI hard-codes periodic SRS in full UL slots (`get_ul_slot_offset(fs, uid, false)`). There is no config option for it |
| OAI TDD → FAPI | `openair1/SCHED_NR/phy_frame_config_nr.c` (`set_tdd_config_nr()`) | no | Already writes the special slot as DL (0–9) / guard (10–11) / UL (12–13) symbols into the CONFIG.request TDD table |
| OAI SRS scheduler | `openair2/LAYER2/NR_MAC_gNB/gNB_scheduler_srs.c` | no | Schedules SRS at whatever offset RRC configured. The existing `//YJ` rewrite `time_start_position = l0 (12)` is required and kept |
| OAI PUSCH TDA / PUCCH / UL_TTI | `nr_radio_config.c` (`nr_rrc_config_ul_tda()`), `gNB_scheduler_uci.c`, `gNB_scheduler.c` | no | No PUSCH TDA for fewer than 3 mixed-slot UL symbols. PUCCH (symbol 13) and common PUCCH respect `vrb_map_UL`. `UL_TTI.request` is sent for every slot |
| Aerial L2 adapter | `scf_5g_fapi_phy.cpp` (CONFIG TDD table → `slot_detail`) | no | Derives SLOT_SPECIAL with 2 UL symbols from the TDD table automatically. UL PDUs are not gated by slot type |
| Aerial C-plane / order kernel / cuPHY | `fh.cpp`, `order_cuda_kernels.cu`, `SrsRx` | no extra change | SRS on symbol 12 is handled the same in a special slot as in a UL slot. A special slot with SRS and no PUSCH is an "SRS-only" slot, already supported by the shared-eAxC change |
| Aerial cuphycontroller YAML | `cuphycontroller_P5G_DELTA_DGX_AMSBD.yaml` | no | No TDD pattern in L1 config |
| Delta RU M-plane XML | `ru/ru_config/*.xml` | no (confirm with Delta) | No static TDD pattern; switching follows the C-plane. 2-guard-symbol TX→RX switching must be supported |

So for SRS in the special slot, **only the two OAI files are modified**. The Aerial changes in [`SRS_ATB1.0_shared_eAxC_changes.md`](SRS_ATB1.0_shared_eAxC_changes.md) are still needed so SRS is received at all on the shared eAxC.

Related docs:
- Analysis, SRS configuration, collision check: [`SRS_ATB1.0_OAI_Aerial_analysis.md`](SRS_ATB1.0_OAI_Aerial_analysis.md) (sections 1, 2, 7 and 10).
- Aerial L1 changes for SRS on shared eAxC, which are **also required**: [`SRS_ATB1.0_shared_eAxC_changes.md`](SRS_ATB1.0_shared_eAxC_changes.md).

---

## 1. Summary

| Item | Before | After |
|---|---|---|
| Special slot (slot 6, 16) | 10 DL + 4 guard + 0 UL | **10 DL + 2 guard + 2 UL** (symbols 12–13) |
| `do_SRS` | 0/1 (boolean) | 0 = off, 1 = SRS in full UL slots (unchanged), **2 = SRS in the special slot** |
| SRS slot offset (sl160) | uid-th full UL slot: 7, 8, 9, 17, 18, 19, 27, … | **6 + 10·uid**: 6, 16, 26, …, 156 |
| SRS symbol | 12 (startPosition 1), 1 symbol | unchanged: 12 = first UL symbol of the special slot |
| PUCCH (format 0/2) | symbol 13 of UL slots | unchanged; can now also use symbol 13 of the special slot |
| PUSCH in full UL slots | TDA1 (symbols 0–11) in SRS slots | always TDA0 (symbols 0–12): no SRS in full UL slots any more |
| PUSCH in special slot | none | none (OAI needs ≥ 3 UL symbols for a mixed-slot TDA) |

```
slot:     0  1  2  3  4  5  6  7  8  9      (5 ms period, repeats)
          D  D  D  D  D  D  S  U  U  U
S slot:   sym 0..9 DL | 10..11 guard | 12 SRS | 13 PUCCH
```

---

## 2. Configuration

New file (the existing `6d4u_ssb` config is untouched):
`delta_custom/config/gnb-vnf.sa.band79.273prb.aerial.delta.10d2g2u_srs_ssb.conf`

Differences from `gnb-vnf.sa.band79.273prb.aerial.delta.6d4u_ssb.conf`:

```diff
-    do_SRS                = 1; # Mark to avoid error ind
+    do_SRS                = 2; # 0: off, 1: periodic SRS in full UL slots, 2: periodic SRS in UL symbols of the special slot (SRS_SSLOT)
-      # S Slot: 6d 4u
+      # SRS_SSLOT: S Slot: 10 DL symbols + 2 guard symbols + 2 UL symbols (SRS on symbol 12, PUCCH on symbol 13)
-      nrofDownlinkSymbols                                           = 10; # 6->10
+      nrofDownlinkSymbols                                           = 10;
-      nrofUplinkSymbols                                             = 0; # 4 -> 0
+      nrofUplinkSymbols                                             = 2; # 14 - 10 DL - 2 UL = 2 guard symbols
```

To use it, there is a separate compose variant and an opt-in switch in the run scripts:

| File | Change |
|---|---|
| `oai5g-gnb/delta_custom/compose/custom/sa_gnb_aerial_delta_10d2g2u_srs/docker-compose.yaml` (new) | Copy of `sa_gnb_aerial_delta_6d4u/docker-compose.yaml`; only the gNB config mount differs: `../../../config/gnb-vnf.sa.band79.273prb.aerial.delta.10d2g2u_srs_ssb.conf:/opt/oai-gnb/etc/gnb.conf` |
| `scripts/config.conf` (workspace root) | New `SRS_SSLOT=0` (default off, so current behaviour is unchanged) |
| `scripts/lib/lib_select_gnb_compose_config.sh` (workspace root) | With `DOCKER_PROFILE=custom`, `UL_HEAVY=0` and `SRS_SSLOT=1`, it selects `compose/custom/sa_gnb_aerial_delta_10d2g2u_srs/`. `UL_HEAVY=1` still takes precedence |

Switch to SRS in the special slot: set `SRS_SSLOT=1` in `scripts/config.conf`, then run `scripts/runtime/gnb_docker_compose_down.sh` / `gnb_docker_compose_up.sh` as usual. Set `SRS_SSLOT=0` to go back to the `6d4u_ssb` config.

To go back to SRS in the full UL slots with the same TDD pattern, set `do_SRS = 1`.

---

## 3. Code changes: `openair2/LAYER2/NR_MAC_gNB/nr_radio_config.c`

### 3.1 New constants

```c
// SRS_SSLOT: SRS time position. resourceMapping.startPosition = 1 -> l0 = 14 - 1 - 1 = 12, 1 symbol
#define NR_SRS_START_POSITION 1
// SRS_SSLOT: do_SRS = 2 -> periodic SRS in the UL symbols of the TDD special (mixed) slot instead of the full UL slots
#define NR_DO_SRS_MIXED_SLOT 2
```

### 3.2 New `get_srs_slot_offset(fs, uid, do_srs)`

- `do_SRS != 2`, or FDD: returns `get_ul_slot_offset(fs, uid, false)`. This is the original behaviour: the uid-th full UL slot.
- `do_SRS == 2`: finds the first `TDD_NR_MIXED_SLOT` in the TDD period with `num_ul_symbols >= 14 − l0` (= 2 for l0 = 12) and returns `mixed_slot_idx + uid · numb_slots_period`.
  - That is one UE per 5 ms period: offsets 6, 16, …, 156 for `MAX_MOBILES_PER_GNB = 16`, which fits periodicity sl160.
- If no such special slot exists, it stops at start-up with:
  `do_SRS = 2 (SRS in special slot) needs a special slot with at least 2 UL symbols (SRS on symbol 12), check nrofUplinkSymbols in tdd-UL-DL-ConfigurationCommon`

### 3.3 Modified functions

| Function | Change |
|---|---|
| `configure_periodic_srs(scc, uid)` | → `configure_periodic_srs(scc, uid, do_srs)`. Uses `get_srs_slot_offset()` instead of `get_ul_slot_offset(fs, uid, false)` and logs `UID n: periodic SRS slot offset X (special slot\|full UL slot)` |
| `get_srs_resource()` | `resourceMapping.startPosition = NR_SRS_START_POSITION` (value unchanged, 1); passes `do_srs` to `configure_periodic_srs()` |
| `verify_radio_configuration()` | SRS offset check uses `get_srs_slot_offset(fs, uid, configuration->do_SRS)` |

### 3.4 Why an explicit `do_SRS = 2` and not just the TDD config

**The TDD config does not place SRS.**
- `nrofUplinkSymbols = 2` only makes symbols 12–13 of the special slot UL; it says nothing about SRS.
- Stock OAI places periodic SRS with `get_ul_slot_offset(fs, uid, false)`, where `count_mixed = false` counts only **full** UL slots.
- So with 10D/2G/2U and `do_SRS = 1`, SRS stays in slot 7. A separate input is needed to move it to slot 6.

**Why not switch automatically when the special slot has ≥ 2 UL symbols:**

| Reason | Detail |
|---|---|
| It is a trade-off | Special slot: SRS no longer takes PUSCH symbols from a full UL slot, but only **16 UEs** per sl160 (1 special slot × 16 periods). Full UL slots: up to **48 UEs** (3 × 16). |
| The special-slot UL symbols have other uses | Short PUCCH or PRACH may be wanted there. An automatic switch would silently take them for SRS. |
| Existing deployments keep their behaviour | A setup already using a special slot with UL symbols and `do_SRS = 1` keeps SRS in the full UL slot. Both placements can be compared with the same TDD config. |

**Why a value of `do_SRS` and not a new parameter:**
- Every other use of `do_SRS` in OAI tests it as a boolean, so `2` still means "SRS enabled" everywhere else.
- No change to the config parameter definitions, the config parsing or the MAC config struct. Only `nr_radio_config.c` (`get_srs_slot_offset()`) interprets the value 2.
- **Alternatives considered and not taken:**
  - automatic selection whenever the special slot has ≥ 2 UL symbols: simpler to configure, but loses the explicit choice above;
  - a dedicated parameter such as `srs_in_mixed_slot`: clearer to read, but touches more files.

**Decision:** keep `do_SRS = 2`.

### 3.4.1 Why `do_SRS = 2` is safe elsewhere

Every other use of `do_SRS` in the gNB tests it as a boolean, so `2` behaves like `1` there:
- `nr_rrc_config_ul_tda()` still adds TDA1 (S0 L12). It is simply unused in full UL slots, which have no SRS now.
- `update_cellGroupConfig()` still builds the SRS config.
- `get_config_srs()` still makes the resource set periodic with usage = codebook.

### 3.5 How the UE learns that SRS is in the special slot

There is no "special slot" flag. The UE derives the SRS position from three RRC fields:

| RRC field | Message | Value (`do_SRS = 2`, DDDDDDSUUU) | Meaning |
|---|---|---|---|
| `tdd-UL-DL-ConfigurationCommon` (`nrofDownlinkSlots 6`, `nrofDownlinkSymbols 10`, `nrofUplinkSymbols 2`, `nrofUplinkSlots 3`) | SIB1 / `ServingCellConfigCommon` | slot 6 = 10 D + 2 G + **2 U (symbols 12, 13)** | which symbols of the special slot are UL |
| `SRS-Resource.resourceType.periodic.periodicityAndOffset-p` | RRCReconfiguration (`SRS-Config`) | **`sl160 : 6`** (`do_SRS = 1`: `sl160 : 7`) | slot T_offset = 6 = the special slot, from `get_srs_slot_offset()` |
| `SRS-Resource.resourceMapping` | RRCReconfiguration (`SRS-Config`) | `startPosition 1`, `nrofSymbols n1`, `repetitionFactor n1` | l0 = 13 − startPosition = **12**, 1 symbol |

**SRS occasion rule (TS 38.211 §6.4.1.4.4):**

$$
\big(N^{\text{frame},\mu}_{\text{slot}}\, n_f + n_{s,f} - T_{\text{offset}}\big) \bmod T_{\text{SRS}} = 0
$$

- With N_slot^frame = 20, T_SRS = 160 and T_offset = 6, the UE sends SRS in **slot 6 of every frame with n_f mod 8 = 0** (0.6, 8.6, 16.6, …), on symbol 12.
- `do_SRS = 1` gives T_offset = 7, the first full UL slot.
- **With more UEs**, UE `uid` gets T_offset = 6 + 10·uid (the next 5 ms period), so 16 UEs fit in sl160.
- **The UE only transmits SRS on UL symbols** (TS 38.213 §11.1). The special slot must really have UL symbols 12–13, which is why `get_srs_slot_offset()` asserts `nrofUplinkSymbols ≥ 2`.
- **The gNB side uses the same rule.** OAI's SRS scheduler puts the SRS PDU in UL_TTI.request for that slot, with FAPI `timeStartPosition = 12`. Aerial just follows the UL_TTI.request. It needs no slot-type knowledge apart from the TDD pattern in CONFIG.request.
- **Check:** gNB log `UID 0: periodic SRS slot offset 6 (special slot)`, and `periodicityAndOffset-p sl160 : 6` in the RRCReconfiguration (`ASN1_debug`).

---

## 4. Existing local OAI changes this relies on (not changed here)

| File | Change | Why it matters |
|---|---|---|
| `openair2/LAYER2/NR_MAC_gNB/gNB_scheduler_srs.c` | `#if 1 //YJ test`: `srs_pdu->time_start_position = l0;` (+ `printf`) | **Required for Aerial.** FAPI `timeStartPosition` must be the absolute symbol l0 = 12, not the RRC startPosition (1) |
| `common/delta_drc_features.h` | `AMSBD_SKIP_PRACH_SLOT` commented out | SRS/Msg3 are not skipped in slot 19. Irrelevant for SRS in the special slot |
| `openair2/LAYER2/NR_MAC_gNB/gNB_scheduler_ulsch.c` | `SRS_IND_DEBUG` (commented, YJ marker) | Enable it to print `SRS.ind` content, UL-RI and TPMI |

---

## 5. Behaviour in the special slot (collision check)

| Channel | Special-slot symbols | Interaction with SRS (symbol 12, PRB 0–271) |
|---|---|---|
| PUSCH | none ("mixed slot has 2 UL symbols, cannot create mixed slot TDA") | none |
| Dedicated PUCCH format 0 (HARQ, SR) / format 2 (CSI) | symbol 13 | none |
| Common PUCCH (`pucch_ResourceCommon` 0/1, Msg4 HARQ) | symbols 12–13 | `test_pucch0_vrb_occupation()` finds SRS in `vrb_map_UL` and moves the HARQ to the next occasion. No collision, only a small Msg4-HARQ delay during an SRS occasion |
| PRACH | not in the special slot (`prach_ConfigurationIndex = 159`) | none |

SRS is reserved in `vrb_map_UL` 19 slots ahead (`nr_schedule_srs()`), before any PUCCH or PUSCH decision for that slot.

---

## 6. Dependencies outside OAI

- **Aerial L1:** needs the shared-eAxC SRS changes ([`SRS_ATB1.0_shared_eAxC_changes.md`](SRS_ATB1.0_shared_eAxC_changes.md)). Without them SRS is not received at all on the Delta RU. A special slot with SRS and no PUSCH is an "SRS-only" slot for the combined UL order kernel, which those changes support. Aerial takes the special-slot UL symbols from the TDD table in CONFIG.request (`slot_detail`); no cuphycontroller change is needed.
- **Delta RU:** must receive UL on symbols 12–13 of the special slot with a 2-symbol guard (71.4 µs) for TX→RX switching. There is no static TDD pattern in the RU M-plane XMLs; switching follows the C-plane. UL in the special slot worked in the earlier 6D/4U setup.
- **UE:** SRS in the special slot is standard (TS 38.213 Section 11.1); nothing UE-specific is needed.

---

## 7. Verification checklist

1. **Build** the OAI gNB image (`scripts/build/build_oai_gnb_docker_image.sh`). `nr_radio_config.c` should compile without warnings.
2. **Start-up logs:** the TDA log lists TDA indexes and reports "mixed slot has 2 UL symbols, cannot create mixed slot TDA". There is no assert from `get_srs_slot_offset()`.
3. **UE attach:** the log shows `UID 0: periodic SRS slot offset 6 (special slot)` and `SRS configured with N ports`.
4. **SRS occasion** (first UE: SFN mod 8 = 0, slot 6):
   - OAI prints `YJ rewrite srs pdu time start position to l0:12`.
   - The `UL_TTI.request` for slot 6 carries an SRS PDU.
   - Aerial sends the SRS C-plane on symbol 12 (sectionId 2600/2601) and returns `SRS.ind`.
5. **MAC stats:** with `SRS_IND_DEBUG` or the MAC stats, `UL-RI` / `TPMI` update every 80 ms.
6. **Regression:**
   - DL throughput: the special slot still has 10 DL symbols.
   - UL throughput in slots 7–9: should improve slightly (13-symbol PUSCH).
   - HARQ PUCCH in the special slot decodes.
