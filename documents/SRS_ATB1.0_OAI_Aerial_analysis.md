# SRS on ATB1.0: OAI L2 + Aerial cuBB L1 analysis

Scope: **one cell**, FR1 band n79, numerology µ = 1 (30 kHz SCS), 273 PRB (100 MHz), 4T4R O-RU (Delta, RU4).

| Layer | Component | Config |
|---|---|---|
| L2 | `oai5g-gnb` | `oai5g-gnb/delta_custom/config/gnb-vnf.sa.band79.273prb.aerial.delta.6d4u_ssb.conf` |
| L1 | `aerial-cubb` | `aerial-cubb/delta_custom/config/cuphycontroller_P5G_DELTA_DGX_AMSBD.yaml` |
| L1 | `aerial-cubb` (L2 adapter) | `aerial-cubb/delta_custom/config/l2_adapter_config_P5G_DELTA_DGX.yaml` |
| RU | M-plane | `ru/ru_config/2_Set_iq-bitwidth_eaxc-d_..._ru3_n79_prach_exac_offset_0-3.xml` (applied by `ru/apply_ru4_cfg.sh`) |

Only `O-RU 0` (`cell_id: 1`) in the cuphycontroller YAML is active. The other seven cell entries are unused.

---

## Summary: why SRS is broken

1. The OAI SRS allocation and the FAPI `SRS PDU` are consistent with what Aerial expects. SRS sits on **symbol 12**, 1 symbol, comb-2, 272 PRB, every 160 slots (80 ms).
2. Aerial already sends a **separate C-plane message for SRS** with its own **section IDs (2600, 2601)**, distinct from PUSCH/PUCCH (0..) and PRACH (2048..). This holds even though SRS and PUSCH share eAxC 0–3.
3. **Root cause is on the U-plane receive side.** Aerial steers incoming U-plane packets to NIC RX queues with `rte_flow` rules that match **only (MAC, VLAN, eCPRI `pc_id` = eAxC)**:
   - eAxC in `eAxC_list_ul` = PUSCH ∪ PUCCH ∪ PRACH = {0..7} → **PUSCH RX queue** (PUSCH order kernel)
   - eAxC in `eAxC_list_srs` = {0,1,2,3} → **SRS RX queue** (SRS order kernel)

   With `eAxC_id_srs: [0,1,2,3]` there are **two identical flow patterns for eAxC 0–3 pointing to two different queues**. Every packet on eAxC 0–3 lands in only one queue, so the SRS order kernel never sees SRS data, or the PUSCH kernel never sees PUSCH. If SRS packets do reach the PUSCH order kernel, it routes by section ID: `< 2048` goes to PUSCH and `== 2048..2051` goes to PRACH. Section IDs 2600/2601 match neither branch and are **dropped** as "invalid section_id".
4. Section ID is never used to separate SRS from PUSCH on receive in `MULTI_SECT_MODE` (`ru_type: 2`). The RU M-plane config exposes **no dedicated SRS rx endpoint** (only UL0–3 = eAxC 0–3 and PRACH0–3 = eAxC 4–7). So SRS must currently share eAxC with PUSCH, and the stock Aerial RX path does not support that.

Details and fix options are in [section 5](#5-root-cause-the-shared-eaxc-breaks-u-plane-rx-steering) and [section 8](#8-recommended-fixes--next-checks). The implemented fix, which separates SRS from PUSCH **by section ID** on the shared eAxC, is described in [section 9](#9-implemented-separating-srs-from-pusch-by-section-id-on-shared-eaxc).

---

## 1. SRS allocation (OAI RRC/MAC)

### 1.1 Frame structure (µ = 1)

- Slot = 0.5 ms, 14 symbols (~35.7 µs each incl. normal CP), 20 slots / frame.
- `dl_UL_TransmissionPeriodicity = 6` → 5 ms TDD period = 10 slots.
- `nrofDownlinkSlots = 6`, `nrofDownlinkSymbols = 10`, `nrofUplinkSymbols = 0`, `nrofUplinkSlots = 3`:

```
slot in period:  0  1  2  3  4  5  6   7  8  9
                 D  D  D  D  D  D  S   U  U  U        S = 10 DL + 4 guard + 0 UL
frame slots:     UL slots = 7,8,9,17,18,19
```

Because the S slot has no UL symbols, SRS can only go in full UL slots. OAI uses `get_ul_slot_offset(fs, uid, false)` (full UL slots only).

### 1.2 SRS resource (`nr_radio_config.c`: `get_srs_resource()` / `configure_periodic_srs()`)

`do_SRS = 1` in the gNB config gives a **periodic** SRS resource set with **usage = codebook**.

| RRC field | Value | Meaning for this cell |
|---|---|---|
| `nrofSRS-Ports` | min(UE `maxNumberSRS-Ports-PerResource`, UL max layers) | 1 or 2. UL max layers = min(UE UL layers, `pusch_AntennaPorts = 2`) |
| `transmissionComb` | n2, `combOffset = 0`, `cyclicShift = 0` | comb-2 → 6 REs/PRB, even subcarriers |
| `resourceMapping.startPosition` | 1 | l_offset = 1 → **l0 = 14 − 1 − 1 = 12** |
| `resourceMapping.nrofSymbols` | n1 | **1 symbol** |
| `repetitionFactor` | n1 | no repetition |
| `freqDomainPosition` / `freqDomainShift` | 0 / 0 | starts at BWP PRB 0 |
| `freqHopping` | `c_SRS = 61`, `b_SRS = 0`, `b_hop = 0` | m_SRS,0 = **272 PRB**, N0 = 1 → no hopping |
| `groupOrSequenceHopping` | neither | u fixed, v = 0 |
| `sequenceId` | 40 | u = 40 mod 30 = **10** |
| `periodicityAndOffset` | **sl160** | T_SRS = 160 slots = **80 ms** |
| offset | uid 0 → 7, uid 1 → 8, uid 2 → 9, uid 3 → 17, uid 4 → 18, uid 5 → 19, uid 6 → 27, ... | first UE: frame mod 8 = 0, slot 7 |

- `c_SRS` comes from `rrc_get_max_nr_csrs(273, 0)`, which picks the largest m_SRS strictly below 273. That is 272 (C_SRS = 61), so **PRB 272 is never sounded**.
- Periodicity comes from `set_ideal_period()`, which returns `MAX_MOBILES_PER_GNB (16) × 10 slots = 160`. The first allowed periodicity ≥ 160 that is a multiple of the 10-slot TDD period is sl160.
- `AMSBD_SKIP_PRACH_SLOT` is **commented out** in `common/delta_drc_features.h`, so SRS in slot 19 is **not** skipped.

### 1.2.1 UE SRS TX ports (`nrofSRS-Ports`)

With the current gNB config the number of UE SRS antenna ports is **1 or 2**, decided per UE from its capability. `pusch_AntennaPorts = 2` caps it at 2:

```
nrofSRS-Ports = min( UE maxNumberSRS-Ports-PerResource,            UE capability, featureSetsUplink[0]
                     min( UE maxNumberMIMO-LayersCB-PUSCH,          UE capability, featureSetsUplinkPerCC[0]
                          pusch_AntennaPorts = 2 ) )                gNB config
```

Code: `get_srs_resource()` in `nr_radio_config.c`, called with `maxMIMO_Layers = set_ul_max_layers(configuration, uecap)` = `min(ue_supported_ul_layers(uecap), pusch_AntennaPorts)`.

| UE capability | SRS ports | SRS on the comb | UL layers possible |
|---|---|---|---|
| 2 SRS ports per resource **and** 2-layer CB-PUSCH | **2** | comb-2, offset 0, cyclic shifts n_cs = {0, 4} (α = {0, π}) on the same REs | up to 2 (rank from SRS, see section 7) |
| 1 SRS port per resource, **or** 1-layer CB-PUSCH | 1 | comb-2, offset 0, n_cs = 0 | 1 |
| UE capability not yet known (initial BWP aperiodic placeholder, `do_srs = 0`) | 1 | not transmitted (aperiodic, never triggered) | 1 |

| Item | Value |
|---|---|
| FAPI `numAntPorts` | 0 (1 port) or 1 (2 ports) |
| FAPI v4 `numTotalUeAntennas` / `sampledUeAntennas` | 1 / 0x1, or 2 / 0x3 |
| Aerial limit | `num_ant_ports` is the FAPI enum (0/1/2 → 1/2/4 ports, `srs_ant_idx_to_port[] = {1,2,4}`). Only enum > 2 is rejected (`SRS_PDU_INVALID_NUM_ANT_PORTS`), so **Aerial accepts 1, 2 or 4 SRS ports**. cuPHY has comb-2 filters for 1/2/4/8 ports |
| SRS.ind channel matrix | H[272 PRG][4 gNB ant][1 or 2 UE ports] |
| OAI log | `SRS configured with N ports` when the UE's SRS config is built |
| To change | `pusch_AntennaPorts` in the gNB config caps it (set 1 to force 1-port SRS). The rest is UE capability |

### 1.3 Time / frequency location of SRS

Time (inside a UL slot that carries SRS):

```
symbol:  0  1  2  3  4  5  6  7  8  9 10 11 | 12  | 13
         <------------- PUSCH (TDA1 S=0,L=12) ----->| SRS | PUCCH
```

- PUSCH TDA list with `do_SRS = 1` (`nr_rrc_config_ul_tda()`):
  - TDA0 = S0 L13 (symbols 0–12; symbol 13 is kept for PUCCH)
  - TDA1 = S0 L12 (symbols 0–11), used when SRS is present
- `nr_schedule_srs()` runs `n_slots_frame − 1` (19) slots ahead and marks symbol 12 of PRB 0–271 in `vrb_map_UL`. Later, `get_best_ul_tda()` sees that TDA0's symbol mask collides with SRS and picks TDA1. So PUSCH never overlaps the SRS symbol.

Frequency:

| Item | Value |
|---|---|
| Point A | NR-ARFCN 713940 = 4709.10 MHz, `dl/ul_offstToCarrier = 0` |
| Carrier / BWP | 273 PRB starting at Point A (`initialULBWPlocationAndBandwidth = 1099` → RBstart 0, L 273) |
| SRS PRBs | **PRB 0 … 271** (272 PRB = 97.92 MHz) |
| SRS subcarriers | k = 0, 2, 4, …, 3262 (comb-2, `combOffset 0`), M_sc = 272·12/2 = **1632 REs** |
| Sequence | Low-PAPR ZC, M_ZC = 1632 → N_ZC = 1627 (largest prime < 1632), u = 10, v = 0 |
| Cyclic shift | n_cs_max = 8 (comb-2). 1 port: α = 0. 2 ports: n_cs = {0, 4}, α = {0, π}, same comb |

---

## 2. FAPI SRS PDU (`UL_TTI.request`)

Filled by `nr_configure_srs()` (`gNB_scheduler_srs.c`), packed by `pack_ul_tti_request_srs_pdu()` (`nfapi/open-nFAPI/fapi/src/nr_fapi_p7.c`), parsed by Aerial `update_cell_command(... scf_fapi_srs_pdu_t ...)` (`scfl2adapter/lib/scf_5g_fapi/scf_5g_slot_commands.cpp`).

| FAPI field (SCF 222.10.04) | OAI value | Aerial interpretation |
|---|---|---|
| `bwpSize` / `bwpStart` | 273 / 0 | |
| `subcarrierSpacing` / `cyclicPrefix` | 1 / 0 | |
| `numAntPorts` | 0 (1 port) or 1 (2 ports) | `srs_ant_idx_to_port[] = {1,2,4}`; enum > 2 is rejected (4 ports = enum 2 is accepted) |
| **`numSymbols`** | **0** (= 1 symbol, enum 0/1/2 → 1/2/4) | `srs_symb_idx_to_numSymb[0] = 1` → `nSrsSym = 1` |
| `numRepetitions` | 0 (= 1) | |
| **`timeStartPosition`** | **12** | used directly: `ue.startSym = 12`, `srsStartSym = 12` |
| `configIndex` | 61 | `SRS_BW_TABLE[61]` → 272 PRB |
| `sequenceId` | 40 | |
| `bandwidthIndex` | 0 | |
| `combSize` / `combOffset` / `cyclicShift` | 0 (comb-2) / 0 / 0 | |
| `frequencyPosition` / `frequencyShift` / `frequencyHopping` | 0 / 0 / 0 | |
| `groupOrSequenceHopping` | 0 | |
| `resourceType` | 2 (periodic) | |
| `Tsrs` / `Toffset` | 160 / uid-dependent | |
| `handle` | **0** | Echoed back in `SRS.ind`. This build (`--preset 10_02 -DSCF_FAPI_10_04_SRS=ON`, so `SCF_FAPI_10_04` is not defined) derives the L1 chest buffer index from the RNTI: `(rnti − 1) % MAX_SRS_CHEST_BUFFERS_PER_4T4R_CELL` |
| Rx BF PDU | `trpScheme 0, numPRGs 0, prgSize 0, digBFInterfaces 0` | skipped |
| v4 `srsBandwidthSize` | 272 | |
| v4 `usage` / `reportType[0]` | `1 << codebook` = 0x2 / 1 | `SRS_REPORT_FOR_CODEBOOK` |
| v4 `iqRepresentation` / `prgSize` | 1 (16-bit) / 1 | |
| v4 `numTotalUeAntennas` / `sampledUeAntennas` | 1 or 2 / 0x1 or 0x3 | |
| v4 `reportScope` | 0 | Aerial requires 0 |

**Start symbol note.** SCF FAPI defines `timeStartPosition` as the **absolute start symbol l0 (0–13)**: "the MAC undertakes the translation from startPosition to l0". Stock OAI passes the RRC `startPosition` (= 1), because OAI's own L1 converts it with `l0 = 13 − time_start_position` (see `openair1/PHY/NR_TRANSPORT/srs_rx.c`). For Aerial, a local patch rewrites it to l0:

```c
// gNB_scheduler_srs.c, nr_configure_srs()
#if 1 //YJ test
  srs_pdu->time_start_position = l0;   // 12
#endif
```

This patch is **required** for Aerial. Without it Aerial would look for SRS on symbol 1. Keep it, but guard it with an Aerial build flag (and drop the `printf`, which runs every SRS occasion) rather than `#if 1`.

**FAPI SRS start symbol is 12.** End-to-end trace for this config:

| Step | Where | Value |
|---|---|---|
| RRC `resourceMapping.startPosition` | `nr_radio_config.c` | 1 |
| `l0 = NR_SYMBOLS_PER_SLOT(14) − 1 − 1` | `gNB_scheduler_srs.c:465` | 12 |
| `#if 1 //YJ` rewrite `time_start_position = l0` | `gNB_scheduler_srs.c:471` | **12** |
| Packed by `pack_ul_tti_request_srs_pdu` (OAI's Aerial nvIPC transport uses the standard pack function) | `nr_fapi_p7.c` | byte = 12 |
| `scf_fapi_srs_pdu_t.time_start_position` (field layout matches OAI's packing) | Aerial L2 adapter | `ue.startSym = 12`, `srsStartSym = 12`, `nSrsSym = 1` |
| SRS PRB info in `finalize_srs_slot()` (MULTI_SECT branch), `numSymbols` defaults to 1 | L2 adapter | symbol 12 |
| C-plane | `fh.cpp` | `startSymbolId = 12`, `numSymbol = 1` |
| SRS buffer index | order kernel / cuPHY | symbol − `srsStartSym` = 0 |

The local commit `2072781c` (UL channels starting from non-zero symbols) only changes how the start symbol is detected for single-section RUs. It doesn't shift SRS symbols.

At runtime, OAI prints `YJ rewrite srs pdu time start position to l0:12` for every SRS occasion.

**Handle note.** With the current build preset, `handle = 0` is harmless, because the chest buffer index comes from the RNTI. Only a full FAPI 10.04 build (`SCF_FAPI_10_04`) reads the buffer index from `handle` bits 8–23, and OAI would then have to fill it per UE.

---

## 3. Fronthaul: eAxC, section ID and C-plane for SRS vs PUSCH

### 3.1 eAxC configuration (cell 0)

```yaml
eAxC_id_pusch: [0, 1, 2, 3]
eAxC_id_pucch: [0, 1, 2, 3]
#eAxC_id_srs:  [8, 9, 10, 11]
eAxC_id_srs:   [0, 1, 2, 3]   # DRC
eAxC_id_prach: [4, 5, 6, 7]
ru_type: 2                    # MULTI_SECT_MODE (1 = SINGLE_SECT_MODE, 3 = OTHER_MODE)
start_section_id_prach: 2048
start_section_id_srs:   2600
mMIMO_enable: 0
```

RU M-plane (n79 XML): `low-level-rx-endpoints` are `UL0..UL3` (eAxC 0–3) and `PRACH0..PRACH3` (eAxC 4–7). **There is no SRS endpoint**, so the RU returns SRS IQ on the UL endpoints, eAxC 0–3.

### 3.2 UL C-plane generation (`cuphydriver/src/common/fh.cpp`, non-mMIMO path of the C-plane builder)

- UL channel loop: `PUSCH → PUCCH → PRACH → SRS`. `SRS` is included because `ru != SINGLE_SECT_MODE`. With `ru_type 1`, SRS C-plane would **not** be sent at all.
- For **each symbol** and **each channel type**, the builder creates the sections and then sends **one C-plane message per flow (eAxC)** of that channel. **PUSCH and SRS therefore never share a C-plane message**, even on the same eAxC.
- Section ID counters, reset every slot:

| Channel | Section type | Section ID |
|---|---|---|
| PUSCH, PUCCH (shared counter) | 1 | 0, 1, 2, … |
| PRACH | 3 | 2048, 2049, … |
| **SRS** | 1 | **2600, 2601, …** |

  At the end, a sanity check fails if PUSCH IDs reach 2048 or PRACH IDs reach 2600.

- SRS PRB info comes from `finalize_srs_slot()` (MULTI_SECT branch): `prb_info_t(startRB 0, numRB 272)` on symbol 12, 1 symbol. Since 272 > 255 PRB per section, it is split into two sections.

Resulting UL C-plane in an SRS slot (cell 0), on **each** of eAxC 0, 1, 2, 3:

```
msg A  startSymbolId=0   sectionType=1  [sectionId=0  startPrbc=x  numPrbc=…  numSymbol=12]   <- PUSCH (TDA1)
msg B  startSymbolId=?   sectionType=1  [sectionId=1… PUCCH …]                                <- PUCCH (sym 13)
msg C  startSymbolId=12  sectionType=1  [sectionId=2600 startPrbc=0   numPrbc=255 numSymbol=1]
                                        [sectionId=2601 startPrbc=255 numPrbc=17  numSymbol=1] <- SRS
eAxC 4..7: sectionType=3, sectionId=2048..                                                     <- PRACH (if any)
```

So the requirement that "SRS uses the same eAxC as PUSCH but a different section ID and its own C-plane message" is **already met on the C-plane side**. The RU must echo `sectionId` 2600/2601 in the SRS U-plane packets on symbol 12.

The `#if 1 //YJ` blocks in that function print `NVLOGE` for every SRS section in every SRS slot. They also patch the second split section to use `section_id_srs++`, which upstream already does. Lower them to debug level once the fix is in.

### 3.3 Does PUSCH collide with SRS? No

PUSCH and SRS never overlap in time/frequency, in L2 or on the fronthaul.

**How OAI reserves the SRS REs**

`nr_schedule_srs()` runs every slot for the target slot `slot + 19` (`n_slots_frame − 1`). It ORs the symbol-12 mask (`SL_to_bitmap(12,1)` = 0x1000) into `vrb_map_UL[PRB 0..271]` of that slot, and asserts if any of those REs is already taken.

- The `vrb_map_UL` ring holds `20 << ceil(log2(13/20 + 1))` = **40 slots**, so the mark survives until the slot is scheduled.
- Each slot's entry is reset only after the slot has passed (`gNB_scheduler.c`).
- PUSCH is scheduled with k2 = `min_rxtxtime` = 3, so SRS is always reserved ~16 slots **before** any PUSCH decision for the same slot.

**Every UL allocation path checks that mask**

| Path | Check | Result in an SRS slot |
|---|---|---|
| New PUSCH | `get_num_ul_tda()` returns TDA0 (S0 L13) and TDA1 (S0 L12). `get_best_ul_tda()` runs `get_max_rb_range()` with each TDA's symbol mask against `vrb_map_UL`, scoring nrOfSymbols × free PRBs | TDA0 finds only PRB 272 free (score 13×1). TDA1 finds up to 273 PRB (score 12×273). **TDA1 is chosen** → PUSCH on symbols 0–11 |
| Retransmission | `allocate_ul_retransmission()`: same TDA → `get_rb_alloc(rbSize, …, rballoc_mask, old TDA mask)`. A different TDA re-derives TBS, then `get_rb_alloc` with the new mask | A retransmission with the old TDA0 cannot get PRBs 0–271. It either moves to TDA1 (only if TBS matches exactly) or is postponed. No overlap |
| Msg3 | `get_feasible_msg3_tda()` always picks the first TDA that fits the slot, which is TDA0 (L13). Then `get_rb_alloc(…, vrb_map_UL, msg3_mask)` | Only PRB 272 is free, so Msg3 allocation fails and RA is postponed to the next occasion. **No collision**, but there is a small RA delay when Msg3 falls in an SRS slot (once per 80 ms per connected UE) |
| PUCCH | symbol 13 only (TDA0/TDA1 never include it) | disjoint from SRS |

**On the wire (Aerial)**

- The OAI PUSCH PDU says `StartSymbolIndex 0, NrOfSymbols 12`.
- PUSCH C-plane has `numSymbol = 12` (symbols 0–11) with sectionId 0…; SRS C-plane is `startSymbolId = 12`, `numSymbol = 1`, sectionId 2600/2601. The RU returns them as different symbols and section IDs.
- If SRS packets end up in the PUSCH order kernel (section 5), they are dropped by the section-ID check rather than written into the PUSCH buffer, so they **do not corrupt PUSCH**.
- With `DRC_USE_PUSCH_MAPPING_TYPE_A`, the DMRS (symbol 2 plus any additional positions) is always within symbols 0–11.

**Residual items (not PUSCH)**

- `nr_configure_srs()` asserts (`RB %d not free for SRS`) if something already holds symbol 12 of PRB 0–271 when SRS is reserved, for example a PRACH occasion in that slot. Check the PRACH config 159 occasions against SRS offsets 7/8/9/17/18/19. `AMSBD_SKIP_PRACH_SLOT` is currently disabled.
- Collision avoidance depends on the SRS PDU really being placed on symbol 12 (`timeStartPosition = l0`). If the YJ rewrite is removed, OAI still reserves symbol 12 in L2, but Aerial looks for SRS on symbol 1, inside the PUSCH region.

---

## 4. UL receive path: PUSCH vs SRS in Aerial

```
          O-RU U-plane (eCPRI, pc_id = eAxC)
                     |
         NIC rte_flow rules (aerial-fh-driver/lib/peer.cpp: Peer::create_rx_rule)
     match: dst/src MAC + VLAN TCI + eCPRI msgType=IQ + pc_id
            /                                        \
   eAxC_list_ul = {0..7}                     eAxC_list_srs = {0..3}
   (PUSCH ∪ PUCCH ∪ PRACH)                   (SRS)
            |                                        |
     rxq_  (DOCA GPU RXQ)                     rxqSrs_ (DOCA GPU RXQ)
            |                                        |
   UL order kernel (PUSCH/PUCCH/PRACH)        SRS order kernel
   per section:                               all sections → srs_buffer
     sectionId < 2048     -> pusch_buffer       (eAxC → srs_eAxC_map index,
     sectionId == 2048..  -> prach_buffer[i]     symbol − srsStartSym)
     else                 -> drop
            |                                        |
   PUSCH / PUCCH / PRACH cuPHY pipelines      cuPHY SrsRx (srs_rx.cpp)
   (timeout ul_order_timeout_gpu_ns = 3 ms)   (timeout ul_order_timeout_gpu_srs_ns = 5.2 ms,
                                               own aggr task, srs_aggr_per_ctx = 3,
                                               ul_input_buffer_per_cell_srs = 6,
                                               launch offset 0.5 ms)
            |                                        |
   CRC.ind / RX_DATA.ind / UCI.ind            SRS.ind (normalized IQ channel matrix)
```

| Aspect | PUSCH | SRS |
|---|---|---|
| FAPI | `UL_TTI.request` PUSCH PDU → `CRC.ind`, `RX_DATA.ind` | `UL_TTI.request` SRS PDU → `SRS.ind` |
| Symbols | 0–11 (TDA1) or 0–12 (TDA0) | 12 only |
| PRBs | scheduler-allocated | 0–271, comb-2 (6 REs/PRB) |
| eAxC (this cell) | 0–3 | 0–3 (shared) |
| C-plane section ID | 0… (shared with PUCCH) | 2600, 2601 |
| C-plane message | own message per eAxC | own message per eAxC |
| NIC RX queue | `rxq_` (rules from `eAxC_list_ul`) | `rxqSrs_` (rules from `eAxC_list_srs`) |
| Order kernel | UL order kernel, splits by section ID (PUSCH vs PRACH) | separate SRS order kernel, no section-ID check |
| Order buffer | `pusch_buffer` [`pusch_prb_stride` 273 × 14 sym × 4 ant] | `srs_buffer` (`srs_prb_stride` 273, `ORAN_MAX_SRS_SYMBOLS`, ant = #`eAxC_id_srs`) |
| cuPHY pipeline | PuschRx: ChEst (DMRS) → noise/SINR → equalizer → soft demap → LDPC → CRC | SrsRx: ZC removal → MMSE filter → delay est → per-PRG H → SNR/ToA → normalize to L2 |
| cuPHY task | UL aggr object, MPS `mps_sm_pusch: 40` | SRS aggr object, MPS `mps_sm_srs: 16` |
| Output | decoded TB, CRC, SINR, TA, … | H[PRG][gNB ant][UE port] (int16 IQ), wideband SNR, ToA, per-RB SNR |

Aerial also has a combined mode, `ORDER_KERNEL_SRS_AND_PUSCH`, where the UL order kernel copies `symbol == srsStartSym` into `srs_buffer`. It is used **only** when `ru_type == SINGLE_SECT_MODE`. Even in that mode it only considers sections with `sectionId < 2048`, so SRS sections numbered 2600+ would still be dropped.

### 4.1 SRS on the wire and in memory

**Over the fronthaul: contiguous PRBs, all 12 subcarriers.**

- **C-plane:** SRS on symbol 12 is requested as one contiguous PRB range, 0–271, split only because a section holds at most 255 PRBs:
  - section 2600: `startPrbc 0`, `numPrbc 255`;
  - section 2601: `startPrbc 255`, `numPrbc 17`.
  
  `reMask` is the default (all REs), on each eAxC 0–3.
- **U-plane:** O-RAN carries whole PRBs (12 REs each, BFP-9 compressed here), so the RU returns **all 12 subcarriers** of PRB 0–271. With comb-2 and comb offset 0, only the even subcarriers 0, 2, …, 10 of each PRB carry SRS energy. The odd ones hold noise, or another UE's SRS if a second UE used comb offset 1 (OAI always uses offset 0 today).
- **Comb selection happens in cuPHY, not on the fronthaul.** `srsChEstKernel` reads only `loadScIdx = 12·PRB + scIdx·combSize + combOffset`, i.e. subcarriers 0, 2, 4, … (1632 per antenna). The odd subcarriers are stored but never read.

**In memory: a dedicated SRS buffer (ST2), separate from PUSCH (ST1) and PRACH (ST3).**

| Buffer | Holds | Layout (FP16 complex, `__half2`, 48 bytes per PRB = `DEFAULT_PRB_STRIDE`) | Size per antenna |
|---|---|---|---|
| **ST2: SRS** (`ulbuf_st2`, `ul_input_buffer_per_cell_srs: 6` rotating per cell) | SRS | `[eAxC 0..3][symbol − srsStartSym, 0..5][PRB 0..272][12 subcarriers]` | `UL_ST2_AP_BUF_SIZE` = 273 × 12 × 6 × 4 B = 78,624 B |
| ST1: PUSCH/PUCCH | PUSCH, PUCCH | `[eAxC][symbol 0..13][PRB 0..272][12 subcarriers]` | `UL_ST1_AP_BUF_SIZE` = 273 × 12 × 14 × 4 B |
| ST3: PRACH | PRACH, per occasion | per-occasion layout | |

- The order kernel decompresses BFP-9 to FP16 and computes each section's write offset with `oran_srs_get_offset_from_hdr()` (`aerial-fh-driver/include/aerial-fh-driver/oran.hpp`):
  ```
  offset = eAxC_idx · (ORAN_MAX_SRS_SYMBOLS(6) · srs_prb_stride(273) · 48)
         + (symbolId − srsStartSym) · (273 · 48)
         + startPrbu · 48
  ```
- **For this config:** only symbol row 0 (= OFDM symbol 12) is filled, PRB 0–271, on 4 antennas. PRB 272 and symbol rows 1–5 are untouched.
- **cuPHY input:** `SrsRx` takes the ST2 buffer directly as its input tensor `tDataRx`. It is `C_16F`, dims `[273·12][6][antennas]`, tightly packed, set up in `cuphydriver/src/uplink/physrs_aggr.cpp` with `pTDataRx[i].pAddr = ulbuf_st2->getBufD()`. No extra copy.
- **Shared eAxC (section 9):** SRS packets arrive on the UL RX queue (same eAxC as PUSCH), but sections with ID ≥ 2600 are written **only** to ST2, never to the PUSCH buffer. Only a real `SINGLE_SECT_MODE` RU keeps the old behaviour of copying the PUSCH section's symbol into both buffers.

---

## 5. Root cause: the shared eAxC breaks U-plane RX steering

1. `Cell::Cell()` (`cuphydriver/src/common/cell.cpp`) builds `eAxC_list_uplink` from PUSCH, PUCCH and PRACH, giving {0,1,2,3,4,5,6,7}. It passes that list and `geteAxCIdsSrs()` = {0,1,2,3} to `registerPeer()`.
2. `Peer::create_rx_rule()` creates one `rte_flow` per eAxC:
   - for each eAxC in the UL list: pattern(MAC, VLAN, eCPRI pc_id = eAxC) → queue `rxq_`
   - for each eAxC in the SRS list: **the same pattern** → queue `rxqSrs_`

   Both rules sit in group 0 at the same priority and have identical match fields. The NIC delivers each packet to **only one** queue; with mlx5 in practice that is the first-inserted rule, which is the PUSCH queue. The match has no section-ID or symbol field.
3. Consequences:
   - The **SRS order kernel** gets no packets and times out after `ul_order_timeout_gpu_srs_ns` (5.2 ms). SRS processing then runs on stale or zero data, or the SRS slot is reported as failed. Either way OAI gets no usable `SRS.ind` (or `report_type = 0` / invalid TA).
   - The **PUSCH order kernel** receives the SRS packets (symbol 12, sectionId 2600/2601). They fail both `sectionId < 2048` and `== prach_section_id_x`, so they are skipped as "invalid section_id".
   - If the NIC chose the SRS rule instead, **PUSCH/PUCCH on eAxC 0–3 would be lost**. That would show up as UL CRC failures or UL order timeouts, a different symptom.
4. The C-plane side is already correct (section 3.2). Changing section IDs alone will **not** fix SRS. Receive steering or ordering must change, or the RU must send SRS on its own eAxC.

---

## 6. cuPHY SRS pipeline (`cuPHY/src/cuphy_channels/srs_rx.cpp`, `cuPHY/src/cuphy/srs_chEst/srs_chEst.cu`)

### 6.1 Object lifecycle

| Stage | Function | What it does |
|---|---|---|
| Create | `cuphyCreateSrsRx()` → `SrsRx::SrsRx()` | `getBufferSize()` sizes a linear device allocator for the worst case: 273 PRB, `CUPHY_SRS_MAX_N_USERS`, per-RB SNR, reports, ChEst-to-L2 buffers (+ RKHS workspace if `chEstAlgo = RKHS`). `allocateDescr()` allocates static/dynamic kernel descriptors. `createComponents()` → `cuphyCreateSrsChEst()` loads filter tables (`W_wide`, `W_narrow`, FOCC, debias), algo (`srs_chest_algo_type: 0` = MMSE), normalization (`srs_chest_tol2_normalization_algo_type: 1`, scaler 32768). `createGraph()` makes a 2-node CUDA graph: ChEst kernel → normalization kernel. |
| Setup (per slot) | `cuphySetupSrsRx()` → `SrsRx::setup()` | `setupCmn()`: per cell `srsStartSym = 12`, `nSrsSym = 1`, `nRxAntSrs`, `mu = 1`. Points `tDataRx` at the SRS order buffer. `allocateDeviceMemory()` sizes per-UE ChEst buffers as nPrbGrps × nRxAntSrs × nHops × nAntPorts. `setupComponents()` → `srsChEst::setup()` (below). Updates graph node params. Copies dynamic descriptors H2D. |
| Run | `cuphyRunSrsRx()` → `SrsRx::run()` | Launches the graph (or two kernels in stream mode), then `copyOutputToCPU()`: batched D2H of reports, per-RB SNR and per-UE `ChEstToL2` (straight into the nvIPC SRS.ind buffer). |

### 6.2 `srsChEst::setup()`: per-UE parameters for this config

- `n_SRS_cs_max = 8` (comb-2), `u = 40 % 30 = 10` (no group hopping), `alphaCommon` from cyclic shift 0 = 0.
- `M_sc = 1632` ≥ 36, so it uses a ZC sequence with `lowPaprPrime = 1627` rather than the low-PAPR tables.
- `hopStartPrbs[0] = 0` (one hop, 272 PRB), `repSymIdxs[0][0] = startSym − srsStartSym = 0` (index into the 1-symbol SRS buffer).
- Builds **compute blocks**: groups of UEs on the same comb, hop and PRB range, so their cyclic-shift ports are estimated together. Each thread block handles a block of PRBs (`nSrsScBlock = 24` comb-2 subcarriers = 4 PRB) × a subset of RX antennas.
- `kernelSelect()` picks the template `<combSize = 2, nAntPorts = sum of ports in block>`.

### 6.3 `srsChEstKernel` (MMSE), per compute block

1. **Load and de-cover.** For each RX antenna and comb subcarrier: `y = tDataRx[sc = 12·PRB + 2·i + combOffset, sym 0, ant]`. Multiply by conj(ZC(u, m) · e^{jα·i}) and average over repetitions (only 1 here).
2. **Wide filter.** `srsFilterMultiply` with `W_wide` (24×24) and the FOCC/cyclic-shift table separates the ports on the same comb (cyclic shift 0 / 4 for 2 ports) and gives a first H estimate per sc.
3. **Delay estimate.** Correlate adjacent subcarrier estimates, average over antennas and ports of each UE, giving a phase ramp (timing offset) per UE.
4. **Narrow filter.** Same filtering with `W_narrow`, optionally de-ramped (`enableDelayOffsetCorrection`).
5. **Average and energy.** Average H per PRG (`prgSize = 1` here, so per PRB), write the internal ChEst buffer (`tChEstBuff`, kept for later BFW use) and `tChEstToL2Inner`. Accumulate signal and noise energy (noise from the residual on unused cyclic shifts, de-biased).
6. **Correlation** for used/unused cyclic shifts across PRB, antenna and shift.
7. **Reports.** Per-RB SNR, wideband SNR = 10·log10(S/N), `toEstMicroSec = −1e6 · ∠corr / (2π · 30 kHz · combSize)`.

### 6.4 `srsChEstNormalizationKernel`

Converts `tChEstToL2Inner` (FP16) to the FAPI **normalized channel IQ matrix** (`iqRepresentation = 1`, int16 I/Q). Layout is [PRG][gNB ant = nRxAntSrs][UE port]. Algo 1 uses power normalization with the constant scaler 32768. The L2 adapter writes it into the `SRS.ind` TLV as `scf_fapi_norm_ch_iq_matrix_info_t` + payload: nAntPorts × 272 PRG × nRxAntSrs × 4 bytes.

### 6.5 Timing

SRS has its own UL aggregation task, launched `ul_srs_aggr3_task_launch_offset_ns` (0.5 ms) after the slot. It waits on the SRS order kernel (timeout `ul_order_timeout_gpu_srs_ns` = 5.2 ms). This is independent of the PUSCH task, so a missing SRS stream does not block PUSCH, but SRS.ind arrives late or not at all.

---

## 7. How OAI decides to schedule 2-layer UL (codebook PUSCH)

UL layers are driven entirely by the **SRS feedback**:

```
get_ul_nrOfLayers(sched_ctrl, dci_format):
    DCI 0_0  -> 1
    DCI 0_1  -> sched_ctrl->srs_feedback.ul_ri + 1
```

`ul_ri` starts at 0 and is updated **only** in `handle_nr_srs_measurements()` (`gNB_scheduler_ulsch.c`) when an `SRS.ind` with **usage = codebook** arrives. With SRS broken, `ul_ri` stays 0 and **the UE is always scheduled with 1 UL layer**.

Every one of these must hold for 2 layers:

| # | Condition | Where |
|---|---|---|
| 1 | UE supports ≥ 2 UL layers (codebook PUSCH) | `ue_supported_ul_layers(uecap)` |
| 2 | `pusch_Config.maxRank = min(UE UL layers, pusch_AntennaPorts = 2)` = 2; `txConfig = codebook`, `codebookSubset = nonCoherent` | `set_ul_max_layers()`, `config_pusch()` |
| 3 | SRS resource has **2 ports**: min(UE `maxNumberSRS-Ports-PerResource`, maxRank) = 2 | `get_srs_resource()` |
| 4 | UE is on the dedicated BWP using **DCI 0_1** (after RRCReconfiguration). DCI 0_0 forces 1 layer | `current_BWP->dci_format` |
| 5 | A valid `SRS.ind` arrives: `report_type ≠ 0`, `timing_advance_offset ≠ 0xFFFF`, `srs_usage = codebook` | `handle_nr_srs_measurements()` |
| 6 | Rank estimate = 2. `nr_srs_ri_computation()` only runs for (gNB ant, UE ports) = (2,2) or (**4,2**, this cell with nRxAntSrs = 4) and needs ≥ 4 PRGs (272 here). For every 4 PRGs it runs a fixed-point Gaussian elimination (`matrix_rank_128bits`) on Re and Im of H and counts pivots. `ul_ri = most_frequent(rank) − 1` | `gNB_scheduler_srs.c` |
| 7 | TPMI chosen by `nr_srs_tpmi_estimation()`. 2 ports nonCoherent: rank 1 → TPMI ∈ {0,1}, rank 2 → TPMI 0 | `gNB_scheduler_ulsch.c` |
| 8 | PUSCH is scheduled with `nrOfLayers = ul_ri + 1`. MCS/TBS use that layer count; DCI 0_1 carries SRI, precoding info/number of layers (TPMI) and 2 DMRS ports. HARQ retransmissions keep the first transmission's layers/TPMI if `ul_ri` changed meanwhile | `config_uldci()` |

The rank is refreshed only every SRS occasion, every **80 ms** with the current sl160. Aerial PUSCH (`pusch_nMaxRx: 4`) decodes 2 layers with no extra L1 configuration.

**So fixing SRS reception is a prerequisite for UL 2-layer MIMO.**

### 7.1 TPMI estimation fixes (`SRS_TPMI_FIX`, `SRS_TPMI_2L`)

`nr_srs_tpmi_estimation()` (`gNB_scheduler_ulsch.c`, row 7 above) turns the per-PRG SRS H into **one wideband TPMI**. For each allowed TPMI it precodes H in every PRG, sums the power over all PRGs × gNB antennas, and keeps the largest. Two bugs were fixed. Full details and test results are in [`OAI_UECAP_FIX_changes.md`](OAI_UECAP_FIX_changes.md) §6 and §7; background is in [`UL_layers_decision_OAI_cuBB.md`](UL_layers_decision_OAI_cuBB.md) §2.2.2 and §2.2.3.

| Tag | Bug | Fix |
|---|---|---|
| `SRS_TPMI_FIX` | **int16 overflow.** Aerial (normalization algorithm 1) scales the strongest H entry to 32768, and OAI added the port terms `h·w` into `int16_t`. Coherent TPMIs (2 or 4 non-zero weights) wrap around, for example 50000 → −15536, so a constructive precoder looks weak. `nr_h_times_w()` (−(−32768)) and `calc_power_complex()` (`int` square, `uint32_t` result) could overflow too. | `int32_t` accumulators, `c32_t` from `nr_h_times_w()`, 64-bit squares and power |
| `SRS_TPMI_2L` | **Wrong 2-layer metric.** Both layer columns were added into one `y = H·(w₀ + w₁)`, which is not a multi-layer quantity. The W scale factors, which differ inside the 2-layer tables (Table 6.3.1.5-4: 1/√2 vs 1/2; Table 6.3.1.5-5: 1/2 vs 1/(2√2)), were ignored, so coherent TPMIs got up to 3 dB too much weight. | metric = \|scale\|² · Σ_layer power(H·w_layer); new helper `tpmi_power_scale_x8()` |

**What the fixed metric picks:**
- **1 layer:** the same rule as before, without wrap-around. Unchanged whenever nothing overflowed.
- **2 ports, 2 layers:** every TPMI has W·Wᴴ = ½·I, so all score the same and TPMI 0 = (1/√2)·[1 0; 0 1] is kept. That is correct: the capacity of a full-rank unitary precoder is also the same for every TPMI.
- **4 ports, 2 layers:** the metric separates TPMIs, for example it picks the two strongest ports for nonCoherent TPMI 0–5.
- **Limit:** inter-layer interference is not modelled. That would need the SRS SNR in L2, which the SRS.ind IQ matrix does not carry.

**Effect on this setup: none yet.** The test UE has 1 SRS port (RI 1, TPMI 0 forced), and OAI hard-codes `codebookSubset = nonCoherent`. With that setting a 2-port UE only tries single-weight TPMIs for 1 layer and runs no search for 2 layers. The fixes take effect with 4-port UEs, or once a coherent codebook subset or `ul-FullPowerTransmission fullpowerMode1` is enabled.

**Test:** the function was extracted before and after each fix, compiled with `gcc -O2 -Wall -Werror`, and run on synthetic 4 RX × 272 PRG channels.
- `SRS_TPMI_FIX`: 3 of 6 cases wrong before, all right after.
- `SRS_TPMI_2L`: 1-layer results unchanged. The 2-layer cases were 3 of 6 wrong before and all right after.

Both still need the gNB image rebuild.

---

## 8. Recommended fixes / next checks

### 8.1 Confirm the diagnosis (no code change)

- **Capture.** Take a capture (`ul_pcap_capture_enable` or an external tap) of an SRS slot (frame mod 8 = 0, slot 7 for the first UE). Confirm that the C-plane on eAxC 0–3 at symbol 12 carries sectionId 2600/2601, and that the RU's U-plane on symbol 12 echoes sectionId 2600/2601.
- **L1 logs:**
  - SRS order-kernel timeouts (`ul_order_timeout_gpu_log_enable: 1` is already set)
  - "invalid section_id 2600" from the UL order kernel
  - `SRS.ind` content / `report_type`
- **L2 logs.** Enable `SRS_IND_DEBUG` in `gNB_scheduler_ulsch.c` and check whether `UL-RI`/`TPMI` ever update.

### 8.2 Fix options

1. **Preferred: give SRS its own eAxC on the RU.** If the Delta RU supports a separate SRS rx endpoint (an extra `low-level-rx-endpoints` entry, or an SRS-specific eAxC mapping), configure it with eAxC 8–11 and restore `eAxC_id_srs: [8, 9, 10, 11]`. No Aerial code change is needed; this is the configuration Aerial is designed for.
2. **If the RU can only send SRS on UL eAxC 0–3, change Aerial.** This is the case for the Delta RU, and the change is **implemented**: see [section 9](#9-implemented-separating-srs-from-pusch-by-section-id-on-shared-eaxc) and `SRS_ATB1.0_shared_eAxC_changes.md`.
   - (a) In `Cell::Cell()` / `Peer::create_rx_rule()`, do not create SRS `rte_flow` rules for eAxCs already in `eAxC_list_ul`. That removes the ambiguous duplicate rules, and all eAxC 0–3 traffic goes to `rxq_` deterministically.
   - (b) In the UL order kernel used for MULTI_SECT_MODE (`order_cuda_kernels.cu`), add a branch: `sectionId >= start_section_id_srs` → write into `srs_buffer_cell` using `srs_eAxC_map` and `srsStartSym`. This is the same offset math as the SRS kernel. `ORDER_KERNEL_SRS_AND_PUSCH` is a template: it already copies to the SRS buffer, but it selects by symbol and only within `sectionId < 2048`.
   - (c) Signal SRS order completion from that kernel and launch the SRS cuPHY task from the main UL order, as the existing `ru_type_for_srs_proc == SINGLE_SECT_MODE` path does (`cuphydriver_api.cpp`, `order_entity.cpp`, `task_function_ul_aggr.cpp`). Keep SRS C-plane generation enabled, which SINGLE_SECT_MODE turns off.
   - (d) An NIC-only alternative (an `rte_flow` RAW/flex match on the O-RAN section ID) depends on hardware and is not recommended.
3. **OAI clean-ups (not the root cause):**
   - Guard the `time_start_position = l0` rewrite with an Aerial build flag and remove its `printf`.
   - Only if L1 is rebuilt with full FAPI 10.04 (`SCF_FAPI_10_04`): put a per-UE chest buffer index in the SRS PDU `handle` (bits 8–23).
   - Consider a shorter SRS period (`MAX_MOBILES_PER_GNB` drives sl160) if faster UL rank adaptation is needed.

---

## 9. Implemented: separating SRS from PUSCH by section ID on shared eAxC

The Delta RU returns SRS on the same eAxC IDs as PUSCH (0–3). Aerial was changed so that **the O-RAN section ID is what separates SRS from PUSCH**:

| | PUSCH / PUCCH | PRACH | SRS |
|---|---|---|---|
| eAxC (`pc_id`) | 0–3 | 4–7 | **0–3 (shared)** |
| C-plane section ID | 0 … 2047 | 2048 … 2599 | **≥ `start_section_id_srs` = 2600** (2600, 2601 for 272 PRB) |
| NIC RX queue | UL RXQ | UL RXQ | **UL RXQ** (no separate SRS rule for a shared eAxC) |
| Order kernel | main UL order kernel (combined mode) | same | **same kernel, SRS branch selected by section ID** |
| Destination buffer | PUSCH buffer (ST1) | PRACH buffers (ST3) | **SRS buffer (ST2)**, offset from the SRS eAxC index, symbol − `srsStartSym`, `startPrbu` |

### 9.1 End to end

```
L2 SRS PDU (symbol 12, 272 PRB)
   │
   ▼
C-plane (fh.cpp, unchanged): on each eAxC 0..3, startSymbolId = 12
   sectionId 2600: startPrbc 0,   numPrbc 255
   sectionId 2601: startPrbc 255, numPrbc 17
   │                        O-RU echoes the sectionId in the U-plane
   ▼
NIC (peer.cpp): only the UL rte_flow rules match eAxC 0..3 -> UL RXQ
   (the SRS rule for a shared eAxC is skipped, so packets are no longer split
    between two queues)
   │
   ▼
Main UL order kernel, combined mode ORDER_KERNEL_SRS_AND_PUSCH (order_cuda_kernels.cu)
   for each section in each packet:
     sectionId >= 2600 and an SRS buffer exists -> SRS buffer, count as SRS PRBs
     sectionId <  2048                          -> PUSCH buffer (per-symbol PUSCH accounting unchanged)
     sectionId == 2048..2051                    -> PRACH buffers
   exits when PUSCH + PRACH + SRS PRBs are all received (or on timeout)
   │
   ▼
SRS cuPHY task waits on the main order-kernel completion event
   -> SrsRx (ChEst, normalization) -> SRS.ind      (SRS callback in the main UL Aggr3 task)
```

### 9.2 Why section ID, and why the main order kernel

- NIC flow rules can only match the eCPRI `pc_id`. The O-RAN section ID sits after the eCPRI header and cannot be matched portably. So both channels must arrive on **one** RX queue, and only the GPU order kernel, which parses every section header, can tell them apart.
- Aerial already has the combined mode `ORDER_KERNEL_SRS_AND_PUSCH`, plus the scheduling and waiting logic around it, for `SINGLE_SECT_MODE` RUs (`ru_type_for_srs_proc == SINGLE_SECT_MODE`). The change reuses that path for a cell whose SRS eAxC overlaps its UL eAxC (`Cell::useCombinedSrsOrder()`), with two differences:
  - SRS is selected **by section ID**, not "symbol == srsStartSym inside a PUSCH section", so PUSCH data is never copied into the SRS buffer or the other way round;
  - the **C-plane stays MULTI_SECT_MODE**, so SRS still gets its own C-plane message and section IDs (this is required for the RU to send SRS at all).
- Slots that carry SRS but no PUSCH/PUCCH are supported. The main order kernel runs with an SRS buffer only; `SINGLE_SECT_MODE` rejects those slots.

### 9.3 Requirements and limits

- `start_section_id_srs` must be above every PUSCH/PUCCH and PRACH section ID and below 4096 (12-bit). 2600 meets this; the existing `fh.cpp` sanity check enforces the ordering.
- `eAxC_id_srs` must list the **same eAxC IDs in the same order** as `eAxC_id_pusch`. The combined launch indexes antennas with the PUSCH eAxC map, as upstream does for SINGLE_SECT. `[0,1,2,3]` / `[0,1,2,3]` meets this.
- `ul_order_kernel_mode: 0` (ping-pong) is required. The dual-CTA mode has no combined SRS support.
- `ru_type_for_srs_proc` is chosen once per slot from the first UL cell, as upstream does. With one cell this has no effect. In a multi-cell setup, mixing shared-eAxC and dedicated-SRS-eAxC cells is not supported.
- The PUSCH order kernel now also waits for the SRS PRBs of the slot. If the RU does not return SRS for an SRS C-plane, the slot ends on the UL order timeout (`ul_order_timeout_gpu_ns`, 3 ms) instead of completing early.

### 9.4 Does `ru_type_for_srs_proc = SINGLE_SECT_MODE` turn the Delta RU into a SINGLE_SECT_MODE RU? No

`cuphydriver_api.cpp` (UL slot setup):

```cpp
ru_type_for_srs_proc = cell_ptr->useCombinedSrsOrder() ? SINGLE_SECT_MODE : cell_ptr->getRUType();
pdctx->set_ru_type_for_srs_proc(ru_type_for_srs_proc);
```

`Cell::useCombinedSrsOrder()` returns `(ru == SINGLE_SECT_MODE) || isSrsEaxcSharedWithUl()`, so it is true for the Delta RU. The RU type itself does not change, because cuBB keeps **two separate values**:

| Value | Delta RU | Read by |
|---|---|---|
| `cell_ptr->getRUType()` (`ru` in the cell, FH and L2 adapter) | **MULTI_SECT_MODE**, unchanged | C-plane, L2 adapter, order-kernel packet parsing, PRB counting |
| `pdctx->ru_type_for_srs_proc` | **SINGLE_SECT_MODE** (`SRS_SHARE_EAXC`) | only the scheduling of SRS tasks and kernels in the UL pipeline |

In effect, `ru_type_for_srs_proc == SINGLE_SECT_MODE` means "use combined SRS ordering", not "the RU is SINGLE_SECT_MODE".

#### 9.4.1 Code that still uses the real RU type (MULTI_SECT_MODE): unchanged

| Location | Behaviour for the Delta RU |
|---|---|
| `cuphydriver/src/common/fh.cpp` (`ru ==` checks, for example the `end_channel_type` selection) | SRS C-plane is **sent**; a real SINGLE_SECT_MODE RU skips it. The DL C-plane section layout also stays MULTI_SECT_MODE. |
| `scfl2adapter/lib/scf_5g_fapi/scf_5g_fapi_phy.cpp` (SRS PDU loop) | SRS PDUs are **kept**. SINGLE_SECT_MODE would drop every SRS PDU and send `SCF_ERROR_CODE_SRS_WITHOUT_PUSCH_UNSUPPORTED`. |
| L2 adapter PDSCH / PDCCH / SSB `ru ==` paths | MULTI_SECT_MODE PRB and symbol mapping |
| Order kernel `ru_type[]` (set from `getRUType()` in `order_entity.cpp`) | The strict eCPRI payload-length check stays on (the SINGLE_SECT_MODE workaround is skipped). The "copy the PUSCH section on `srsStartSym` into the SRS buffer" path is **not** taken, so SRS comes only from its own sections, chosen by section ID. |
| `task_function_ul_aggr.cpp` PRB counting | The PUSCH PRB count is **not** reduced by the SRS PRBs. That is correct here, because SRS has its own sections. |

#### 9.4.2 Code that follows `ru_type_for_srs_proc` (SINGLE_SECT_MODE): the intended change

All of these only decide which order kernel and which Aggr3 task handle SRS:

| Location | Effect |
|---|---|
| `cuphydriver_api.cpp`, UL task count | SRS adds 1 task (SRS) instead of 2 (SRS + AGGR3_SRS) |
| `cuphydriver_api.cpp`, order-kernel task setup | No second SRS order-kernel task. The main order kernel also runs in SRS-only slots (`isSrsOnly` flag passed as 0). |
| `order_entity.cpp`, kernel launch | The SRS order kernel on `rxqSrs_` is not launched; the main kernel's launch also counts as the SRS launch (`setOrderLaunchedStatusSrs`) |
| `task_function_ul_aggr.cpp`, SRS task | cuPHY SRS waits on the main order kernel's completion event (`getRunCompletionEvt()`, not `getSrsRunCompletionEvt()`) |
| `task_function_ul_aggr.cpp`, main Aggr3 | The main Aggr3 waits for SRS completion (`srs_waiter`), adjusts its task counts, and releases the slot map |
| `order_entity.cpp`, `getGPUIdleTimeSrs()` / `getGPUOrderTimeSrs()` | Return 0, because the SRS order kernel does not run (cosmetic) |

Where shared-eAxC MULTI_SECT_MODE needs different handling from a real SINGLE_SECT_MODE RU, the `SRS_SHARE_EAXC` code checks `useCombinedSrsOrder() && getRUType() != SINGLE_SECT_MODE` (`order_entity.cpp` "nothing to reorder" check, `task_function_ul_aggr.cpp` `nonSrsUlMask`). Those checks let SRS-only slots run the main order kernel without enabling SINGLE_SECT_MODE packet behaviour.

#### 9.4.3 Side effects that do exist

1. **Timing coupling.** SRS completion now holds up the main UL Aggr3, so missing or late SRS sections delay the slot until the order kernel times out. This matches the crash chain in 20261126 run 1 (map 121 stalled) and run 3 (map 413). It is still the main suspect to rule out, with a `do_SRS = 0` comparison on the same build.
2. **Context-wide setting.** `ru_type_for_srs_proc` is one value in `pdctx`, taken from the first cell in the slot (see 9.3). With one Delta cell this is fine. With mixed cells, every cell follows the first one.
3. **Naming.** The variable name suggests the RU type changes, but it really means "use combined SRS ordering". Renaming it (for example to `use_combined_srs_order`) would make this clearer, but it would touch every reader in 9.4.2.

### 9.5 SRS data path after the change: routing, storage, channel-estimation input and output

This follows SRS from the NIC to `SRS.indication` with the shared-eAxC change in place. Only the NIC steering and the order-kernel routing are `SRS_SHARE_EAXC` changes; the rest is upstream code. The ST2 buffer layout is described in 4.1. The step-by-step table with code fragments is in [`SRS_ATB1.0_shared_eAxC_changes.md` §6](SRS_ATB1.0_shared_eAxC_changes.md).

```
RU U-plane (eAxC 0-3, sectionId 2600/2601, symbol 12)
 -> NIC UL RXQ                                   (peer.cpp, Peer::create_rx_rule)            SRS_SHARE_EAXC
 -> main UL order kernel, srs_mode 3             (order_cuda_kernels.cu, is_srs_section)     SRS_SHARE_EAXC
 -> ST2 buffer [ant][sym - srsStartSym][prb][sc], fp16      (cuphydriver_api.cpp, getNextUlBufferST2)
 =  cuPHY tDataRx {sc, sym, ant}                 (physrs_aggr.cpp, same GPU memory, no copy)
 -> srsChEstKernel                               (srs_chEst.cu, srsChEstKernelInner)
      |- tChEstBuff  (fp16 H per PRG)  -> L1 CV bank (L1 beamforming, not sent to L2)
      |- tChEstToL2  -> srsChEstNormalizationKernel -> int16 H -> memcpy -> nvIPC SRS.ind data buffer
      '- cuphySrsReport_t (ToA, SNR)   -> memcpy -> host SRS reports
 -> phy::send_srs_indication                     (scf_5g_fapi_phy.cpp) -> SRS.ind -> OAI
```

**Routing and storage** (`cuPHY-CP/...`):
- `cuphydriver/src/common/cuphydriver_api.cpp`: `ulbuf_st2 = cell_ptr->getNextUlBufferST2()` allocates the SRS buffer for the slot.
- `cuphydriver/src/uplink/order_entity.cpp`: under `useCombinedSrsOrder() && buf_srs != nullptr`, the main order-kernel config gets `srs_buffer = buf_srs` and `srs_mode = 3`.
- `cuphydriver/src/uplink/order_cuda_kernels.cu`: when `is_srs_section` is true (section ID ≥ 2600), the kernel sets `buffer = srs_buffer_cell` and computes the offset with `oran_srs_get_offset_from_hdr()`.

**Channel-estimation input:**
- `cuphydriver/src/uplink/physrs_aggr.cpp`, `PhySrsAggr::setup()`: `DataIn.pTDataRx[count].pAddr = aggr_ulbuf_st2[idx]->getBufD()`.
- `cuPHY/src/cuphy_channels/srs_rx.cpp`: `m_hPrmDataRx = pDynPrm->pDataIn->pTDataRx`.
- `cuPHY/src/cuphy/srs_chEst/srs_chEst.cu`, `srsChEstKernelInner()`: `__half2 y = tDataRx({loadScIdx, symIdx, blockStartAnt + antIdx})`.

**Channel-estimation output:**

| Output | Written in (`srs_chEst.cu`) | Content | Destination |
|---|---|---|---|
| `tChEstBuff` | `tChEstBuff({prg, gnbAnt, ueAnt}) = avgH` | Per-PRG H, fp16/fp32 | L1 CV bank (`CvSrsChestMemBank->preAllocateBuffer()` in `PhySrsAggr::setup()`), kept by RNTI / `srsChestBufferIndexL2` for beamforming weights. Not sent to OAI. |
| `tChEstToL2` | `tChEstToL2Inner(...)`, then `srsChEstNormalizationKernel` | Normalized int16 H `[prg][gnbAnt][port]` | GPU scratch `m_gpuAddrsChEstToL2Vec` → `SrsRx::copyOutputToCPU()` → `pChEstCpuBuff` = `srs_chest_buffer[ue]`, which points **inside the nvIPC SRS.ind data buffer**, after the 9 B header (`scf_5g_slot_commands.cpp`) |
| `cuphySrsReport_t` | `pUeSrsReport = d_pSrsReports + ueIdx` | `toEstMicroSec`, `widebandSnr`, … | `h_srsReports` (`DataOut.pSrsReports`), read by `phy::send_srs_indication()` for TA (`ul_ind_ta`) and SNR |

`PhySrsAggr::callback()` calls `ul_cb.srs_cb_fn(..., &DataOut, ...)`, which leads to `phy::send_srs_indication()` in `scf_5g_fapi_phy.cpp`. At that point the H matrix is already in the message, so only the header, TA and SNR fields are filled before the message is sent to OAI. On the OAI side, `nr_srs_ri_computation()` and the `[SRS-RI]` log read it (section 7).

### 9.6 SINGLE_SECT_MODE vs MULTI_SECT_MODE, and why SRS uses the SINGLE_SECT_MODE processing path

#### 9.6.1 What the two RU types mean

`enum ru_type` (`aerial-fh-driver/include/aerial-fh-driver/oran.hpp`): `SINGLE_SECT_MODE = 1`, `MULTI_SECT_MODE = 2`, `OTHER_MODE = 3`. The two types disagree on how the slot is described to the RU, and that changes the C-plane, the L2 adapter, the U-plane and the UL receive pipeline.

| | **SINGLE_SECT_MODE** (the "FX" RU in code comments) | **MULTI_SECT_MODE** (Delta RU) |
|---|---|---|
| Idea | One section covering the **whole bandwidth and all UL symbols**; the RU sends everything and L1 sorts it out | One section **per channel / UE group / PRB range / symbol range**, as the O-RAN C-plane intends |
| UL C-plane (`cuphydriver/src/common/fh.cpp`) | One PUSCH-style section 0…`ul_bandwidth`, `numSymbols = max_ul_symbols`; **no SRS C-plane** (`end_channel_type = PRACH`, "Don't send SRS for SINGLE_SECT_MODE"); `section_id = 0` | Separate sections for PUSCH, PUCCH, PRACH and **SRS** (section IDs 0…, 2048…, 2600…) with the real PRB and symbol ranges |
| DL C-plane (`fh.cpp`) | One section from `start_symbol_dl`, the section loop stops after the first; all flows, no port mask | Sections per PDSCH / CSI-RS / PDCCH, with port masks and reMask |
| L2 adapter (`scfl2adapter`) | Only the first PDU per channel per symbol is added (`update_prb_sym_list`); UL PRB range forced to `(0, ul_bandwidth)`; **SRS PDUs dropped**, and "SRS without PUSCH" gets `SCF_ERROR_CODE_SRS_WITHOUT_PUSCH_UNSUPPORTED` (`scf_5g_fapi_phy.cpp`) | Every PDU passes through with its own PRBs and symbols |
| UL U-plane from the RU | Full band on all UL symbols, all in **one section** (ID 0 or below 2048), on the PUSCH eAxCs. SRS is just the PUSCH section's IQ on symbol `srsStartSym`. | Only the requested PRBs; **SRS comes in its own sections** (2600, 2601) |
| Order kernel (`order_cuda_kernels.cu`) | Combined kernel (`srs_mode = 3`); **copies the PUSCH section on `srsStartSym` into the SRS buffer** too; eCPRI payload-length workaround | Upstream: PUSCH kernel (mode 0) plus a **separate SRS order kernel** (mode 1) on its own `rxqSrs_` queue |
| PRB accounting (`task_function_ul_aggr.cpp`) | PUSCH PRBs = all − SRS PRBs | PUSCH and SRS counted separately |
| SRS scheduling (`cuphydriver_api.cpp`, `order_entity.cpp`, `task_function_ul_aggr.cpp`) | No SRS order task; SRS cuPHY waits on the **main** order kernel's completion event; SRS callback runs in the **main** UL Aggr3 task | SRS order task, separate `TaskUL3AggrSrs` launched at the YAML-configured offset, SRS completion waited for separately |

Trade-off: SINGLE_SECT_MODE suits a simple RU that cannot do per-channel sections, at the cost of fronthaul bandwidth and no separate SRS. MULTI_SECT_MODE is the normal O-RAN way.

#### 9.6.2 Why SRS processing follows the SINGLE_SECT_MODE path for the Delta RU

On the upstream MULTI_SECT_MODE path, SRS is received by the **separate SRS order kernel on `rxqSrs_`**. That only works if the NIC can steer SRS packets to that queue, and the NIC can only match on the eCPRI `pc_id` (the eAxC). The Delta RU sends SRS on **eAxC 0–3, the same as PUSCH**, which breaks that:

1. **Two identical NIC rules.** Both said eAxC 0 → a queue, one pointing to `rxqSrs_` and one to `rxq_`. Packets ended up on only one of them, so either PUSCH or SRS lost data (root cause, section 5).
2. **The NIC cannot use section IDs.** The section ID sits after the eCPRI header, so rte_flow cannot match it. Only the GPU order kernel, which parses every section header, can tell SRS from PUSCH.
3. **So both must go through one queue and one kernel.** `SRS_SHARE_EAXC` removes the SRS NIC rule for shared eAxCs (`peer.cpp`), so everything goes to `rxq_`. The **main** order kernel then sends sections with ID ≥ 2600 to the SRS buffer.
4. **cuBB already had a pipeline for "SRS comes out of the main order kernel": the SINGLE_SECT_MODE path.** That path covers kernel mode 3, no SRS order task, SRS cuPHY waiting on the main completion event, the SRS callback in the main Aggr3, task counts and slot release. `SRS_SHARE_EAXC` reuses it by setting `ru_type_for_srs_proc = SINGLE_SECT_MODE` whenever `useCombinedSrsOrder()` is true (`cuphydriver_api.cpp`). The alternative was to write a third pipeline variant.

#### 9.6.3 Only the SRS scheduling is borrowed

`ru_type_for_srs_proc` is separate from the RU type (9.4). The Delta RU stays MULTI_SECT_MODE everywhere else:

| Kept from MULTI_SECT_MODE (real `getRUType()`) | Why it matters |
|---|---|
| SRS C-plane still sent (sections 2600/2601) | Without it the RU does not send SRS at all |
| L2 adapter keeps SRS PDUs; no "SRS without PUSCH" error | SRS-only slots, such as the special slot (section 10), still work |
| Order kernel does not copy PUSCH symbols into SRS | SRS is taken **by section ID**, so PUSCH and SRS data never mix |
| PRB accounting and per-channel DL/UL sections unchanged | PUSCH, PUCCH and PRACH behave exactly as before |

The `SRS_SHARE_EAXC` additions on top of the borrowed path:
- section-ID routing (`srs_section_id_start`);
- SRS-only slots allowed in the main kernel (`combined_srs_only`, `nonSrsUlMask`);
- skipping PUSCH-range sections when there is no PUSCH buffer.

Costs (details in 9.3 and 9.4.3):
- **Timing coupling.** The main order kernel and Aggr3 now wait for SRS PRBs as well. If the RU does not return SRS, the whole UL slot waits until the order-kernel timeout. This is still the leading suspect for the 20261126 run 1 / run 3 stalls.
- **One value for all cells.** `ru_type_for_srs_proc` is taken from the first cell in the slot.
- **Misleading name.** For the Delta RU it really means "use combined SRS ordering".

### 9.7 The UL order kernel and the Aggr3 / Aggr3 SRS tasks

The "order kernel", "Aggr3" and "Aggr3 SRS" tasks in 9.4–9.6 are the parts of cuBB's UL slot pipeline (`cuPHY-CP/cuphydriver`) that receive U-plane packets and decide when a slot is finished.

#### 9.7.1 Order kernel: GPU packet receive and reorder

The order kernel is a CUDA kernel, launched once per UL slot, that takes O-RAN U-plane packets straight from the NIC into GPU memory. It "orders" them: each packet's IQ samples are written to the right place in the channel buffers, whatever order the packets arrived in.

| Item | Detail |
|---|---|
| Object | `OrderEntity` (`src/uplink/order_entity.cpp`), taken from a pool of `ORDER_ENTITY_NUM = 8` per slot (`getNextOrderEntity()` in `cuphydriver_api.cpp`). If none is free: `No available Order Kernel object for SFN x.y`. |
| CPU task | `TaskUL1AggrOrderkernel1` → `task_work_function_ul_aggr_1_orderKernel()` → `OrderEntity::runOrder()` → `launch_order_kernel_doca_single_subSlot()` |
| Launch time | main kernel **T0 − 500 µs** (`UL_TASK1_ORDER_LAUNCH_OFFSET_FROM_T0_NS`); upstream separate SRS kernel T0 + 2.5 ms (CPU comms) or T0 + 500 µs |
| Input | DOCA GPUNetIO RX queue (`rxq_` for UL, `rxqSrs_` for the separate SRS kernel), semaphores filled by the NIC |
| Per packet | check frame/subframe/slot and the Ta4 window (early / on-time / late counters); parse every section; route by eAxC and section ID; BFP-9 decompress to FP16 into ST1 (PUSCH/PUCCH), ST3 (PRACH) or ST2 (SRS); count PRBs |
| Variants (`srs_mode`, see shared eAxC changes md §2.5.1) | 0 = PUSCH/PUCCH/PRACH; 1 = SRS only (`rxqSrs_`); 3 = combined PUSCH + PRACH + SRS (SINGLE_SECT_MODE, and `SRS_SHARE_EAXC`) |
| Exit (`order_kernel_exit_code`, `doca_structs.hpp`) | `ORDER_KERNEL_EXIT_PRB` (1): all expected PRBs received. `ORDER_KERNEL_EXIT_TIMEOUT_RX_PKT` (3): first packet came but not all PRBs within the first-packet timeout. `ORDER_KERNEL_EXIT_TIMEOUT_NO_PKT` (4): no packet at all within the timeout |
| Timeouts (YAML) | main: `ul_order_timeout_gpu_ns: 3000000` (3 ms), first-packet timeout = half (1.5 ms). SRS kernel: `ul_order_timeout_gpu_srs_ns: 5200000` (5.2 ms), first-packet 2.6 ms |
| Completion to CPU | completion event and GDR flag; the CPU side polls with `OrderWaiter`. A timeout logs `Order kernel timeout error (exit condition N)` |

The expected PRB count is the sum over channels and eAxCs (`countPuschPucchPrbs`, `countPrachPrbs`, `countSrsPrbs`), for example "requesting … SRS PRBs" = 272 × 4 = 1088 for this SRS.

#### 9.7.2 UL tasks of a slot

`cuphydriver_api.cpp` builds a task list per UL slot. The tasks run on the UL worker cores at fixed offsets from T0 (slot start), defined in `include/constant.hpp`:

| Task | Function | When | Role |
|---|---|---|---|
| `TaskUL1AggrCplane*` | `task_work_function_ul_aggr_1_cplane` | ahead of the slot | send UL C-plane |
| `TaskUL1AggrOrderkernel1` (+2 upstream SRS) | `..._1_orderKernel` | T0 − 500 µs (SRS: see 9.7.1) | launch the order kernel(s) |
| `TaskUL1AggrPucchPusch` | `..._1_pucch_pusch` | T0 − 500 µs | set up and launch cuPHY PUSCH / PUCCH (they wait on the order-kernel event on the GPU) |
| `TaskUL1AggrPrach` | `..._1_prach` | T0 + 1 slot | set up and launch cuPHY PRACH |
| `TaskUL1AggrSrs` | `..._1_srs` | T0 + 1 slot | set up and launch cuPHY SRS (`PhySrsAggr`), waiting on the order-kernel event |
| `TaskUL3AggrEarlyUciInd` | `..._3_early_uci_ind` | T0 + 1.5 ms | early UCI indication |
| **`TaskUL3Aggr`** | `task_work_function_ul_aggr_3` | T0 + 1.01 ms (`UL_TASK3_AGGR3_OFFSET_FROM_T0_NS`) | **main completion task** (9.7.3) |
| **`TaskUL3AggrSrs`** | `task_work_function_ul_aggr_3_srs` | T0 + 5.0 ms (9.7.4) | **SRS completion task**, upstream path only |

#### 9.7.3 `TaskUL3Aggr`: main completion task

`task_work_function_ul_aggr_3()` (`task_function_ul_aggr.cpp`) loops until everything for the slot is done:
1. **Wait for the order kernel** (`OrderWaiter`, `order_wait_thresh_t` 2 ms). Then read the exit condition per cell. On timeout: log `Order kernel timeout error`, mark the cell, count consecutive timeouts (the cell becomes "unhealthy" after a threshold), and report `SCF_ERROR_CODE_L1_MISSING_UL_IQ` to L2.
2. **Wait for the cuPHY pipelines** (`PhyWaiter` for PUSCH, PUCCH, PRACH): validate, then **callbacks**, which build CRC.ind, RX_DATA.ind, UCI.ind and RACH.ind for L2.
3. **Combined SRS** (`ru_type_for_srs_proc == SINGLE_SECT_MODE`, i.e. `SRS_SHARE_EAXC` here): also waits on `srs_waiter` and runs the SRS callback (`SRS.ind`) in this task.
4. Overall limit `timeout_thresh_t` = **10 ms**: `ERROR: AGGR 3 task waiting for PHY Channels more than … ns`.
5. **Slot end:** `waitSlotEndTask()`, then release the slot map, which frees the order entity, buffers and HARQ references. With upstream separate SRS, this is left to `TaskUL3AggrSrs`.

#### 9.7.4 `TaskUL3AggrSrs`: separate SRS completion task (upstream path)

Created only when the slot has SRS **and** `ru_type_for_srs_proc != SINGLE_SECT_MODE`. With `SRS_SHARE_EAXC` it is **not created** for the Delta RU.

- **Launch time:** `SRS_COMPLETION_TH_FROM_T0_NS` (5.5 ms) − min(`ul_srs_aggr3_task_launch_offset_ns`, 4 ms) = 5.5 − 0.5 = **T0 + 5.0 ms** with the current YAML (500000). SRS gets this much later deadline because its results (SRS.ind, beamforming weights) are not needed within the slot.
- **`task_work_function_ul_aggr_3_srs()`:**
  1. wait for the **SRS order kernel** (`order_waiter_srs`); on timeout log `SRS Order kernel timeout error`, set `srs_order_cell_timeout_list`, and count consecutive SRS timeouts (cell marked unhealthy at `aggr_obj_non_avail_th / 2`);
  2. wait for cuPHY SRS (`srs_waiter`), then `srs->callback(srs_order_cell_timeout_list)`, which sends `SRS.ind` (with TA 0xFFFF for timed-out cells);
  3. limit 10 ms: `ERROR: AGGR 3 SRS task waiting for PHY Channels more than …`;
  4. `waitSlotEndTask()` and **release the slot map** (it runs last in SRS slots).

#### 9.7.5 Upstream vs `SRS_SHARE_EAXC` for an SRS slot

```
Upstream (separate SRS eAxC, MULTI_SECT_MODE)          SRS_SHARE_EAXC (Delta RU, shared eAxC 0-3)
T0-0.5ms  order kernel #1 (mode 0, rxq_)               T0-0.5ms  order kernel (mode 3, rxq_), PUSCH+PRACH+SRS
T0+x      order kernel #2 (mode 1, rxqSrs_)              -
T0+1slot  cuPHY SRS waits on kernel #2                 T0+1slot  cuPHY SRS waits on the main kernel
T0+1.01ms TaskUL3Aggr: PUSCH/PUCCH/PRACH callbacks     T0+1.01ms TaskUL3Aggr: PUSCH/PUCCH/PRACH + SRS callbacks,
                                                                 then slot-map release
T0+5.0ms  TaskUL3AggrSrs: SRS.ind, slot-map release      -  (not created)
timeouts: main 3 ms, SRS 5.2 ms                        timeout: main 3 ms covers SRS too
```

Consequences for the Delta RU:
- **SRS must arrive within the main order-kernel window.** The main window is 3 ms (first packet + 1.5 ms), not the SRS kernel's 5.2 ms. That is fine for SRS on the last symbols of the same slot, but a late SRS U-plane now delays the whole slot, not only `SRS.ind`.
- **One stuck slot blocks others.** The slot map is released only by `TaskUL3Aggr`. If that task waits (order-kernel timeout, then the 10 ms PHY wait), its order entity stays in use. With 8 entities and one UL slot every 0.5 ms or less, a few stuck slots exhaust the pool. This is the chain seen in the 20261126 run 1 / run 3 logs: UL channel wait > 8 ms → C-plane timing errors → `No available Order Kernel object` → L1 recovery / not responsive.
- **Things to check first if it happens again:**
  - `Order kernel timeout error (exit condition 3/4)` on SRS slots;
  - the "requesting … SRS PRBs" count against the PRBs that actually arrive (`ul_rx_pkt_tracing_level`);
  - an A/B run with `do_SRS = 0`.

### 9.8 Combined vs not-combined SRS ordering (`useCombinedSrsOrder()`)

`Cell::useCombinedSrsOrder()` (`cuphydriver/src/common/cell.cpp`) returns true for a SINGLE_SECT_MODE RU, or when a cell's SRS eAxCs overlap its PUSCH eAxCs. The second case is the Delta RU with `SRS_SHARE_EAXC`. The result decides whether SRS gets its own receive pipeline (**not combined**) or shares the main UL pipeline (**combined**):

```cpp
return (ru == SINGLE_SECT_MODE) || isSrsEaxcSharedWithUl();
```

| | **Not combined** (dedicated SRS eAxC, e.g. 8–11) | **Combined** (Delta RU: SRS on eAxC 0–3) |
|---|---|---|
| NIC RX queues | UL eAxCs → `rxq_`; SRS eAxCs → `rxqSrs_` (2 rule sets) | everything → `rxq_`; SRS rule skipped for shared eAxCs (`peer.cpp`) |
| Order kernels per SRS slot | **2**: main (`srs_mode` 0) + SRS kernel (`srs_mode` 1) | **1**: main kernel in `srs_mode` 3 (PUSCH + PRACH + SRS) |
| How SRS is told apart from PUSCH | by **queue** (eAxC, matched in the NIC) | by **section ID** ≥ 2600 in the GPU kernel (SINGLE_SECT_MODE RU: by symbol `srsStartSym`) |
| SRS config for the kernel | `order_kernel_config_params_srs` (separate struct) | SRS fields of the main `order_kernel_config_params` (`order_entity.cpp`) |
| Kernel launch | main at T0 − 0.5 ms; SRS kernel later (T0 + 2.5 ms with CPU comms, else T0 + 0.5 ms) | one launch at T0 − 0.5 ms |
| Timeout covering SRS | `ul_order_timeout_gpu_srs_ns` = **5.2 ms** | `ul_order_timeout_gpu_ns` = **3 ms** (shared with PUSCH) |
| When the main kernel finishes | after PUSCH + PRACH PRBs | after PUSCH + PRACH **+ SRS** PRBs |
| cuPHY SRS waits on | `getSrsRunCompletionEvt()` | `getRunCompletionEvt()` (main kernel) |
| `SRS.ind` sent by | `TaskUL3AggrSrs` at T0 + 5.0 ms | `TaskUL3Aggr` at T0 + 1.01 ms |
| Slot-map release | `TaskUL3AggrSrs` (last task) | `TaskUL3Aggr` |
| Extra UL tasks per SRS slot | +2 (SRS + AGGR3_SRS), plus a 2nd order-kernel task | +1 (SRS) |
| SRS-only slot (no PUSCH) | SRS kernel only (`isSrs = 1`) | main kernel with only an SRS buffer (`combined_srs_only`, `isSrs = 0`) |
| Selected by | `ru_type_for_srs_proc = getRUType()` (MULTI_SECT_MODE) | `ru_type_for_srs_proc = SINGLE_SECT_MODE` (`cuphydriver_api.cpp`, 9.4) |

**Unchanged between the two:** the SRS C-plane (still sent for the Delta RU), the ST2 buffer layout (4.1), cuPHY `SrsRx` / `srs_chEst`, and the `SRS.ind` content.

**Behaviour when SRS is late or missing:**

| | Not combined | Combined |
|---|---|---|
| Missing SRS | only the SRS kernel times out (5.2 ms). PUSCH/PUCCH callbacks are on time, and `SRS.ind` carries TA 0xFFFF | the main kernel times out (3 ms), so **PUSCH/PUCCH callbacks for that slot are late** and the slot is held longer |
| Effect on other slots | the slot is held until T0 + 5 ms anyway, by design | a stuck slot holds its order-kernel object (8 in the pool) and can exhaust it, as in the run 1 / run 3 chain (9.7.5) |
| RU requirement | the RU must support separate SRS eAxCs | works with RUs that only send SRS on the UL eAxCs |

**Why the Delta RU must use combined:** not-combined relies on the NIC steering SRS to its own queue by eAxC. With SRS and PUSCH on the same eAxC, the NIC cannot separate them, because the section ID cannot be matched in rte_flow (9.2). Both must arrive on one queue and be split by the one kernel that parses every section.

### 9.9 Sequence: order kernel and the `TaskUL1Aggr*` / `TaskUL3Aggr` tasks (combined mode)

The UL tasks are CPU tasks on the UL worker cores. The order kernel and cuPHY run on the GPU. The `TaskUL1Aggr*` tasks **do not wait on the CPU for the order kernel to finish**. They wait only until it has been **launched**, then queue their cuPHY work on GPU streams behind the order kernel's completion event (`waitToStartGPUEvent(oentity->getRunCompletionEvt())`). Only `TaskUL3Aggr` polls for completion on the CPU.

A draw.io version of the sequence diagram and the timeline below (two pages) is in [`images/SRS_order_kernel_UL_tasks_sequence.drawio`](images/SRS_order_kernel_UL_tasks_sequence.drawio). The same diagrams as images (SVG: [sequence](images/SRS_order_kernel_UL_tasks_sequence.svg), [timeline](images/SRS_order_kernel_UL_tasks_timeline.svg)):

![Sequence: order kernel and UL tasks, combined mode](images/SRS_order_kernel_UL_tasks_sequence.png)

![Timeline: one SRS slot, combined mode](images/SRS_order_kernel_UL_tasks_timeline.png)

Dependencies, from `task_function_ul_aggr.cpp`:

| Task | Waits for (CPU) | GPU dependency | Signals |
|---|---|---|---|
| `TaskUL1AggrCplane*` | — | — | `addULCTasksComplete()` once the C-plane is sent |
| `TaskUL1AggrOrderkernel1` | `waitULCTasksComplete()` (C-plane done) | — | launches the order kernel; `setOrderLaunchedStatus(true)`, and in combined mode also `setOrderLaunchedStatusSrs(true)` (`order_entity.cpp`) |
| `TaskUL1AggrPucchPusch` | C-plane done; `waitOrderLaunched(1 ms)` | PUSCH and PUCCH streams wait on the order-kernel completion event (PUSCH can also start per sub-slot on symbol-ordered signals) | PUSCH / PUCCH completion events |
| `TaskUL1AggrPrach` | C-plane done; order launched | PRACH waits on the order-kernel completion event | PRACH completion |
| `TaskUL1AggrSrs` | C-plane done; `waitOrderLaunchedSrs(1 ms)` | combined: SRS waits on **`getRunCompletionEvt()`** (main kernel); upstream: `getSrsRunCompletionEvt()` | SRS completion |
| `TaskUL3Aggr` | C-plane done; then polls `OrderWaiter` (order-kernel exit), then `PhyWaiter`s for PUSCH / PUCCH / PRACH and, in combined mode, SRS | — | callbacks (CRC/RX_DATA/UCI/RACH, and `SRS.ind` in combined mode); slot-map release |

```mermaid
sequenceDiagram
    autonumber
    participant CP as TaskUL1AggrCplane (CPU)
    participant OKT as TaskUL1AggrOrderkernel1 (CPU)
    participant OK as Order kernel (GPU, srs_mode 3)
    participant NIC as NIC rxq_
    participant PP as TaskUL1AggrPucchPusch (CPU)
    participant SRT as TaskUL1AggrSrs (CPU)
    participant PHY as cuPHY PUSCH/PUCCH/SRS (GPU)
    participant A3 as TaskUL3Aggr (CPU)

    CP->>CP: send UL C-plane (PUSCH/PUCCH/PRACH, SRS sections 2600/2601)
    CP-->>OKT: addULCTasksComplete()
    Note over OKT: T0 - 0.5 ms
    OKT->>OK: launch_order_kernel_doca_single_subSlot()
    OKT-->>PP: setOrderLaunchedStatus(true)
    OKT-->>SRT: setOrderLaunchedStatusSrs(true) (combined)
    Note over PP: T0 - 0.5 ms
    PP->>PP: waitOrderLaunched(); cuPHY setup
    PP->>PHY: PUSCH/PUCCH run queued behind getRunCompletionEvt()
    NIC->>OK: U-plane packets (eAxC 0-3: PUSCH sect < 2048, SRS sect >= 2600; eAxC 4-7: PRACH)
    OK->>OK: route by section ID, decompress into ST1 / ST3 / ST2, count PRBs
    Note over SRT: T0 + 1 slot
    SRT->>SRT: waitOrderLaunchedSrs(); PhySrsAggr::setup()
    SRT->>PHY: SRS run queued behind getRunCompletionEvt()
    Note over A3: T0 + 1.01 ms
    A3->>OK: OrderWaiter polls exit condition
    OK-->>A3: EXIT_PRB (all PUSCH+PRACH+SRS PRBs) or TIMEOUT (3 ms)
    OK-->>PHY: completion event releases the queued cuPHY work
    PHY-->>A3: PUSCH / PUCCH / PRACH / SRS done (PhyWaiter)
    A3->>A3: callbacks: CRC.ind, RX_DATA.ind, UCI.ind, RACH.ind, SRS.ind
    A3->>A3: waitSlotEndTask(), slot-map release (order entity back to the pool)
```

The same sequence as a timeline (one SRS slot, combined mode; T0 = slot start, 1 slot = 0.5 ms):

```
time      T0-0.5ms           T0              T0+0.5ms         T0+1.01ms                    ...  <=T0+10ms
CPU  Cplane |--send--|
            '--> ULC complete
CPU  OKtask        |launch OK|
CPU  PucchPusch    |wait launched|setup|queue PUSCH/PUCCH on GPU|
CPU  Srs                                      |wait launched|setup|queue SRS|
CPU  Aggr3                                                    |poll OK exit|poll PHY|callbacks|release|
GPU  OrderK        [=========== receive + reorder PUSCH/PUCCH/PRACH/SRS ==========]
                                                       exit: all PRBs (EXIT_PRB) or 3 ms timeout
GPU  cuPHY                                                       [PUSCH][PUCCH][SRS chEst]
NIC  U-plane          ....PUSCH symbols........SRS sym 12 (special slot: sym 12/13)...
```

How the upstream (not-combined) sequence differs:
- A second `TaskUL1AggrOrderkernel2` launches the SRS kernel on `rxqSrs_` later (T0 + 2.5 ms with CPU comms).
- `TaskUL1AggrSrs` queues SRS behind `getSrsRunCompletionEvt()`.
- A separate `TaskUL3AggrSrs` at T0 + 5.0 ms polls the SRS kernel, sends `SRS.ind` and releases the slot map. `TaskUL3Aggr` then handles only PUSCH, PUCCH and PRACH.

Why the run 1 / run 3 stall spreads to other slots (9.7.5): in combined mode `TaskUL3Aggr` cannot finish until the order kernel exits. With missing SRS PRBs that happens only at the 3 ms timeout, and the slot map (with its order entity) is released only after that and the PHY wait. Each held slot keeps one of the 8 order entities.

The list of modified files is in [`SRS_ATB1.0_shared_eAxC_changes.md`](SRS_ATB1.0_shared_eAxC_changes.md).

---

## 10. Option: special slot with 2 guard + 2 UL symbols, SRS in the special slot

### 10.1 Configuration (OAI gNB)

New config variant: `oai5g-gnb/delta_custom/config/gnb-vnf.sa.band79.273prb.aerial.delta.10d2g2u_srs_ssb.conf`. It is a copy of the `6d4u_ssb` config with only these changes:

```
do_SRS              = 2;   # 0: off, 1: periodic SRS in full UL slots, 2: periodic SRS in the special slot UL symbols
nrofDownlinkSymbols = 10;  # special slot: symbols 0-9 DL
nrofUplinkSymbols   = 2;   # special slot: symbols 12-13 UL -> symbols 10-11 guard (2 x 35.7 us = 71.4 us)
```

Resulting pattern (5 ms period, unchanged `DDDDDDSUUU`):

```
slot 6 (S):  sym 0..9 DL | 10..11 guard | 12 SRS | 13 PUCCH (HARQ/SR/CSI, format 0/2)
slot 7..9:   full UL. No SRS any more, so PUSCH always uses TDA0 = symbols 0-12 (+1 symbol vs. TDA1)
```

### 10.2 OAI code change (`openair2/LAYER2/NR_MAC_gNB/nr_radio_config.c`)

`do_SRS` used to be a boolean, and all OAI code still tests it as one, so `2` keeps SRS enabled everywhere. New/changed code:

- `NR_SRS_START_POSITION` (= 1, i.e. l0 = 12) is now a named constant used by `get_srs_resource()`.
- **New** `get_srs_slot_offset(fs, uid, do_srs)`:
  - `do_SRS = 1`: unchanged, the uid-th **full** UL slot (offsets 7, 8, 9, 17, …).
  - `do_SRS = 2`: the **special slot** of the uid-th TDD period: offset = 6 + 10·uid (6, 16, 26, … ≤ 156 for 16 UEs, with periodicity sl160).
  - Asserts at start-up if the special slot has fewer than 2 UL symbols (the SRS needs symbol 12).
- `configure_periodic_srs()` takes `do_srs` and logs `UID n: periodic SRS slot offset X (special slot|full UL slot)`.
- `verify_radio_configuration()` uses the same helper.

Unchanged and still valid:
- The SRS PDU (`time_start_position = l0 = 12`, 1 symbol, comb-2, 272 PRB, 1 or 2 ports).
- The Aerial shared-eAxC handling (section 9). A special slot with SRS and no PUSCH is handled as an SRS-only slot by the combined order kernel.

#### 10.2.0 Why an explicit `do_SRS = 2` selects the special slot, not the TDD config alone

**The TDD config does not place SRS.**
- `nrofUplinkSymbols = 2` only makes symbols 12–13 of slot 6 UL.
- Stock OAI derives the SRS slot offset with `get_ul_slot_offset(fs, uid, false)` (`config.c`). `count_mixed = false` counts only **full** UL slots, so with 10D/2G/2U and `do_SRS = 1` the offset stays 7.
- `do_SRS = 2` makes `get_srs_slot_offset()` return the special slot instead (offset 6 + 10·uid).

**Why it is not automatic when the special slot has ≥ 2 UL symbols:**

| Reason | Detail |
|---|---|
| Capacity trade-off | Special slot: no PUSCH symbols lost in full UL slots, but only **16 UEs** per sl160. Full UL slots: up to **48 UEs**. |
| Other uses of the special-slot UL symbols | short PUCCH or PRACH may be wanted there |
| Backward compatibility | existing setups with UL symbols in the special slot and `do_SRS = 1` keep SRS in the full UL slot. Both placements can be compared with one TDD config. |

**Why a value of `do_SRS` instead of a new parameter:**
- the rest of OAI tests `do_SRS` as a boolean;
- no change to the parameter definitions, parsing or MAC config;
- only `get_srs_slot_offset()` reads the value 2.

Alternatives considered and not taken: automatic selection, or a dedicated `srs_in_mixed_slot` parameter. **Decision:** keep `do_SRS = 2`. Details are in [`SRS_ATB1.0_OAI_special_slot_changes.md`](SRS_ATB1.0_OAI_special_slot_changes.md) §3.4.

#### 10.2.1 How the UE knows SRS is in the special slot: slot offset

There is no "special slot" flag. The UE derives the SRS position from three RRC fields:

| RRC field | Message | Value (`do_SRS = 2`, DDDDDDSUUU) | Meaning |
|---|---|---|---|
| `tdd-UL-DL-ConfigurationCommon` (`nrofDownlinkSlots 6`, `nrofDownlinkSymbols 10`, `nrofUplinkSymbols 2`, `nrofUplinkSlots 3`) | SIB1 / `ServingCellConfigCommon` | slot 6 = 10 D + 2 G + **2 U (symbols 12, 13)** | which symbols of the special slot are UL |
| `SRS-Resource.resourceType.periodic.periodicityAndOffset-p` | RRCReconfiguration (`SRS-Config`) | **`sl160 : 6`** (`do_SRS = 1`: `sl160 : 7`) | slot T_offset (6 = the special slot), from `get_srs_slot_offset()` |
| `SRS-Resource.resourceMapping` | RRCReconfiguration (`SRS-Config`) | `startPosition 1`, `nrofSymbols n1`, `repetitionFactor n1` | l0 = 13 − startPosition = **12**, 1 symbol |

**SRS occasion rule (TS 38.211 §6.4.1.4.4):**

$$
\big(N^{\text{frame},\mu}_{\text{slot}}\, n_f + n_{s,f} - T_{\text{offset}}\big) \bmod T_{\text{SRS}} = 0,\qquad N^{\text{frame},\mu}_{\text{slot}} = 20,\ T_{\text{SRS}} = 160
$$

**Slot offset per UE (`get_srs_slot_offset()`):**

| UID | `do_SRS = 1`: T_offset (full UL slot) | `do_SRS = 2`: T_offset (special slot) | SRS occasions with `do_SRS = 2` (frame.slot, symbol 12) |
|---|---|---|---|
| 0 | 7 | **6** | n_f mod 8 = 0, slot 6: 0.6, 8.6, 16.6, … |
| 1 | 8 | 16 | n_f mod 8 = 0, slot 16: 0.16, 8.16, … |
| 2 | 9 | 26 | n_f mod 8 = 1, slot 6: 1.6, 9.6, … |
| 3 | 17 | 36 | n_f mod 8 = 1, slot 16 |
| … | UL slots {7, 8, 9} + 10·⌊uid/3⌋ | 6 + 10·uid | … |
| 15 | 57 | 156 | n_f mod 8 = 7, slot 16 |
| Max UEs in sl160 | 48 (3 UL slots × 16 periods) | 16 (1 special slot × 16 periods) | |

- **The UE only transmits SRS on UL symbols** (TS 38.213 §11.1). The special slot must really have UL symbols 12–13, so `get_srs_slot_offset()` asserts `nrofUplinkSymbols ≥ 2`.
- **The gNB side uses the same rule.** OAI's SRS scheduler puts the SRS PDU in UL_TTI.request for that slot, with FAPI `timeStartPosition = 12`. Aerial follows the UL_TTI.request. Apart from the TDD pattern in CONFIG.request it needs no slot-type knowledge.
- **Check:** gNB log `UID 0: periodic SRS slot offset 6 (special slot)`, and `periodicityAndOffset-p sl160 : 6` in the RRCReconfiguration (`ASN1_debug`).
- The 20261126 runs used `do_SRS = 1`, so log `slot offset 7 (full UL slot)`, and SRS in frames n_f mod 8 = 0, slot 7.

### 10.3 Collision check in the special slot

| Channel | Symbols | vs. SRS (symbol 12) |
|---|---|---|
| PUSCH | none: OAI creates no mixed-slot TDA when there are fewer than 3 UL symbols ("cannot create mixed slot TDA") | no overlap |
| Dedicated PUCCH (format 0 HARQ/SR, format 2 CSI) | symbol 13 (`startingSymbolIndex = 13`, 1 symbol) | no overlap |
| Common PUCCH (`pucch_ResourceCommon` 0/1, Msg4 HARQ) | symbols 12–13 | `test_pucch0_vrb_occupation()` sees SRS in `vrb_map_UL` and moves the HARQ to the next occasion. No collision, only a delayed Msg4 HARQ when it hits an SRS occasion |
| PRACH | not in the special slot (config 159) | no overlap |

#### 10.3.1 SRS vs. PUCCH in the special slot

SRS occupies symbol 12, PRB 0–271 (comb-2).

| PUCCH | Format / symbols (OAI code) | In the special slot | Collides with SRS? |
|---|---|---|---|
| Dedicated HARQ-ACK / SR | format 0, `startingSymbolIndex = 13`, 1 symbol (`nr_radio_config.c`, `pucchres0`) | symbol 13 | **No**, different symbol |
| Dedicated CSI report | format 2, `startingSymbolIndex = 13`, 1 symbol (`nr_radio_config.c`, `pucchres2`) | symbol 13 | **No** |
| Common PUCCH (Msg4 HARQ before dedicated config) | `pucch_ResourceCommon` 0 or 1 (asserted < 2 in `gnb_config.c`): format 0, symbols **12–13** (`default_pucch_firstsymb = 12`, `default_pucch_numbsymb = 2`, `gNB_scheduler_primitives.c`) | would overlap SRS on symbol 12 | **No, it gets moved** (see below) |

- **Common PUCCH is moved.** SRS is reserved in `vrb_map_UL` 19 slots ahead (`nr_schedule_srs()`), before any HARQ PUCCH decision for that slot (K1 is a few slots). `nr_acknack_scheduling()` → `test_pucch0_vrb_occupation()` checks every symbol and PRB of the candidate PUCCH, including symbol 12 of a common resource. It finds SRS, rejects that occasion ("PRB resources for this occasion are already occupied, move to the following occasion") and takes the next PUCCH occasion. The cost is only a slightly delayed Msg4 HARQ when it would hit a special slot carrying another UE's SRS (once per 80 ms per SRS UE).
- **Edge case:** a common resource whose symbol-12 hop lands on PRB 272 can be placed there. PRB 272 is outside the SRS band (PRB 0–271), so there is still no overlap.
- **The order cannot reverse.** SRS is always reserved first (19 slots ahead vs. K1 for PUCCH), so the `AssertFatal("RB %d not free for SRS")` in `nr_configure_srs()` cannot be triggered by PUCCH.
- **UE side:** TS 38.214 Section 6.2.1 says a UE drops periodic SRS that overlaps PUCCH with HARQ-ACK/SR in the same symbol. This never happens here, because the gNB never schedules them on the same symbol.
- **Fronthaul (Aerial):**
  - PUCCH has its own C-plane section on symbol 13 (section ID < 2048).
  - SRS has sections 2600/2601 on symbol 12.
  - The UL order kernel routes them to the PUCCH and SRS buffers respectively.

### 10.4 Things to confirm outside the code

- **Delta RU:** it must receive UL on symbols 12–13 of the special slot, with only 2 guard symbols (71.4 µs) for TX→RX switching. The RU M-plane XMLs contain no static TDD pattern, so switching follows the C-plane. The RU did handle UL in the special slot in the earlier 6D/4U setup.
- **Cell range:** 2 guard symbols cover about 10 km round-trip minus the RU switching time. That is fine for the lab.
- **UE:** SRS in the special slot is standard (TS 38.213 Section 11.1). The UE only needs `nrofUplinkSymbols ≥ 2` in SIB1/ServingCellConfigCommon, which this config provides.
- **Aerial:** takes the special-slot UL symbols from the TDD table in CONFIG.request (`slot_detail`). No cuphycontroller change is needed.
