# ATB1.0: SRS on shared eAxC (Delta RU). Change log

**Goal:** receive and process SRS correctly when the O-RU returns the SRS U-plane on the **same eAxC IDs as PUSCH** (Delta 4T4R RU: eAxC 0–3; no dedicated SRS endpoint).

**Method:** separate SRS from PUSCH by **O-RAN section ID**. SRS C-plane sections already use IDs ≥ `start_section_id_srs` (2600); PUSCH/PUCCH use 0…2047 and PRACH uses 2048…. All eAxC 0–3 traffic goes to the UL RX queue, and the main UL order kernel (combined SRS+PUSCH mode) routes each section by its ID.

Background and root-cause analysis are in [`SRS_ATB1.0_OAI_Aerial_analysis.md`](SRS_ATB1.0_OAI_Aerial_analysis.md) (sections 5 and 9).

Status: **code changed, not yet compiled or tested on target.** The Aerial build runs inside the cuBB container (`build.sh` → `build_aerial_sdk.sh --preset 10_02 -- -DSCF_FAPI_10_04_SRS=ON -DDELTA_DRC=ON`). All changes are marked with `SRS_SHARE_EAXC` comments (renamed from `ATB1.0`).

---

## 1. Configuration (no change needed)

`delta_custom/config/cuphycontroller_P5G_DELTA_DGX_AMSBD.yaml`, cell `O-RU 0`:

| Key | Value | Why |
|---|---|---|
| `eAxC_id_pusch` / `eAxC_id_pucch` | `[0, 1, 2, 3]` | |
| `eAxC_id_srs` | `[0, 1, 2, 3]` | Same IDs and same order as PUSCH. This enables the shared-eAxC mode automatically |
| `eAxC_id_prach` | `[4, 5, 6, 7]` | |
| `ru_type` | `2` (MULTI_SECT_MODE) | SRS C-plane is sent, with its own section IDs |
| `start_section_id_srs` | `2600` | Must be > PRACH IDs (`start_section_id_prach` 2048 + 0..3) and < 4096 |
| `ul_order_kernel_mode` | `0` (ping-pong) | The combined SRS+PUSCH kernel exists only in ping-pong mode |
| `enable_srs` | `1` | |

The mode is **auto-detected**: `Cell::isSrsEaxcSharedWithUl()` is true if any `eAxC_id_srs` entry is also a PUSCH/PUCCH/PRACH eAxC. At cell creation, phydriver logs:

```
Cell <id>: SRS eAxC IDs are shared with PUSCH/PUCCH/PRACH eAxC IDs. SRS U-plane will be received on the UL RX queue and separated from PUSCH by section ID (>= start_section_id_srs 2600) in the main UL order kernel
```

The fh driver also logs, once per shared eAxC:

```
Peer #<n> NIC <nic>: SRS eAxC <x> is shared with UL, no separate SRS RX flow rule (SRS received on UL RXQ)
```

With dedicated SRS eAxCs (e.g. `[8,9,10,11]`), every change below is inactive and behaviour is unchanged.

---

## 2. Modified files

### 2.1 `cuPHY-CP/cuphydriver/include/cell.hpp`, `cuPHY-CP/cuphydriver/src/common/cell.cpp`

- **New** `bool Cell::isSrsEaxcSharedWithUl() const`: true if any SRS eAxC ID is in `eAxC_list_ul` (PUSCH ∪ PUCCH ∪ PRACH).
- **New** `bool Cell::useCombinedSrsOrder() const`: `ru == SINGLE_SECT_MODE || isSrsEaxcSharedWithUl()`. It means "SRS U-plane is ordered by the main UL order kernel".
- `Cell::Cell()`: logs the shared-eAxC mode after the UL eAxC list is built.

### 2.2 `cuPHY-CP/aerial-fh-driver/lib/peer.cpp`: NIC RX steering

- `Peer::create_rx_rule()`: in the SRS-rule loop, **skip** the SRS `rte_flow` rule for any eAxC that is already in `eAxC_list_ul`.
  - Before: two identical patterns (MAC + VLAN + eCPRI `pc_id`) pointed at two queues (`rxq_`, `rxqSrs_`), so packets for eAxC 0–3 went to only one of them, effectively at random.
  - After: eAxC 0–3 → UL RXQ only, deterministically.
- Added `#include <algorithm>`.

### 2.3 `cuPHY-CP/cuphydriver/src/common/cuphydriver_api.cpp`: UL task setup

- `ru_type_for_srs_proc = cell_ptr->useCombinedSrsOrder() ? SINGLE_SECT_MODE : cell_ptr->getRUType();`

  A shared-eAxC cell uses the existing combined SRS processing path:
  - one UL order task (no separate SRS order kernel);
  - the SRS cuPHY task waits on the main order kernel's completion event;
  - the SRS callback (`SRS.ind`) runs in the main UL Aggr3 task (no `TaskUL3AggrSrs`).

  The **C-plane still uses the real `ru_type`** (`fh.cpp` is unchanged), so the SRS C-plane is still sent for MULTI_SECT_MODE.
- Order-kernel task creation: the `isSrs` argument is now `(isSrsOnly && ru_type_for_srs_proc != SINGLE_SECT_MODE) ? 1 : 0`. In combined mode, an SRS-only slot must run the **main** order kernel (`isSrs = 0`).

#### 2.3.1 Setting `ru_type_for_srs_proc = SINGLE_SECT_MODE` does not change the Delta RU type

cuBB keeps two separate values, and this change touches only the second:

| Value | Delta RU | Read by |
|---|---|---|
| `cell_ptr->getRUType()` (`ru`) | **MULTI_SECT_MODE**, unchanged | C-plane (`fh.cpp`), L2 adapter, order-kernel packet parsing (`ru_type[]` in `order_entity.cpp`), PRB counting |
| `pdctx->ru_type_for_srs_proc` | **SINGLE_SECT_MODE** | only the scheduling of SRS tasks and kernels in the UL pipeline |

In effect, `ru_type_for_srs_proc == SINGLE_SECT_MODE` means "use combined SRS ordering", not "the RU is SINGLE_SECT_MODE".

**Still MULTI_SECT_MODE (unchanged behaviour):**
- `fh.cpp`: SRS C-plane is sent, and the DL section layout is unchanged.
- `scf_5g_fapi_phy.cpp`: SRS PDUs are kept. There is no "SRS without PUSCH" rejection, which applies only to a real SINGLE_SECT_MODE RU.
- Order kernel:
  - the strict eCPRI payload-length check stays on;
  - the SINGLE_SECT_MODE "copy the PUSCH section on `srsStartSym` into the SRS buffer" path is not taken, so SRS comes only from its own sections, chosen by section ID.
- `task_function_ul_aggr.cpp`: PUSCH PRBs are not reduced by the SRS PRBs.

**Follows `ru_type_for_srs_proc` (intended):**
- UL task count: +1 for SRS instead of +2.
- No SRS order-kernel task or launch on `rxqSrs_`. The main order kernel's launch also counts as the SRS launch.
- The SRS cuPHY task waits on `getRunCompletionEvt()`.
- The main Aggr3 waits for SRS (`srs_waiter`) and releases the slot map.
- `getGPUOrderTimeSrs()` and `getGPUIdleTimeSrs()` return 0 (cosmetic).

Where shared-eAxC MULTI_SECT_MODE needs different handling from a real SINGLE_SECT_MODE RU, the `SRS_SHARE_EAXC` code checks `useCombinedSrsOrder() && getRUType() != SINGLE_SECT_MODE` (sections 2.4 and 2.5).

Side effects: see section 4, items 1 and 4. The full analysis with file references is in [`SRS_ATB1.0_OAI_Aerial_analysis.md` §9.4](SRS_ATB1.0_OAI_Aerial_analysis.md#94-does-ru_type_for_srs_proc--single_sect_mode-turn-the-delta-ru-into-a-single_sect_mode-ru-no).

#### 2.3.2 Combined vs not-combined SRS ordering

`Cell::useCombinedSrsOrder()` returns `(ru == SINGLE_SECT_MODE) || isSrsEaxcSharedWithUl()` (2.1). It is true for the Delta RU, which therefore uses the **combined** SRS pipeline instead of the upstream **not-combined** one:

| | **Not combined** (dedicated SRS eAxC, e.g. 8–11) | **Combined** (Delta RU: SRS on eAxC 0–3) |
|---|---|---|
| NIC RX queues | UL eAxCs → `rxq_`; SRS eAxCs → `rxqSrs_` | everything → `rxq_` (2.2) |
| Order kernels per SRS slot | 2: main (`srs_mode` 0) + SRS kernel (`srs_mode` 1) | 1: main kernel, `srs_mode` 3 (2.5.1) |
| SRS separated from PUSCH by | queue (eAxC, in the NIC) | section ID ≥ 2600, in the GPU kernel (2.7) |
| Kernel launch | main T0 − 0.5 ms; SRS kernel T0 + 2.5 ms (CPU comms) or T0 + 0.5 ms | one launch, T0 − 0.5 ms |
| Timeout covering SRS | `ul_order_timeout_gpu_srs_ns` = 5.2 ms | `ul_order_timeout_gpu_ns` = 3 ms (shared with PUSCH) |
| Main kernel finishes after | PUSCH + PRACH PRBs | PUSCH + PRACH + SRS PRBs |
| cuPHY SRS waits on | `getSrsRunCompletionEvt()` | `getRunCompletionEvt()` |
| `SRS.ind` and slot-map release by | `TaskUL3AggrSrs`, T0 + 5.0 ms | `TaskUL3Aggr`, T0 + 1.01 ms |
| Extra UL tasks per SRS slot | +2 (SRS, AGGR3_SRS) and a 2nd order-kernel task | +1 (SRS) (2.3) |
| SRS-only slot | SRS kernel only (`isSrs = 1`) | main kernel with only an SRS buffer (`combined_srs_only`, `isSrs = 0`) |
| Selected by | `ru_type_for_srs_proc = getRUType()` | `ru_type_for_srs_proc = SINGLE_SECT_MODE` (2.3, 2.3.1) |

**Unchanged:** SRS C-plane, ST2 buffer layout (6.3), cuPHY `SrsRx` / `srs_chEst`, `SRS.ind` content.

**If SRS is late or missing:**
- **Not combined:** only the SRS kernel times out. PUSCH/PUCCH callbacks are on time, and `SRS.ind` carries TA 0xFFFF.
- **Combined:** the main kernel times out, so that slot's PUSCH/PUCCH callbacks are late as well. A stuck slot also holds one of the 8 order-kernel objects (section 4, item 1).

**Why combined is required here:** the NIC can only steer by eAxC, and SRS and PUSCH share eAxC 0–3. The section ID cannot be matched in rte_flow, so only the GPU kernel can split them.

Full write-up: [`SRS_ATB1.0_OAI_Aerial_analysis.md`](SRS_ATB1.0_OAI_Aerial_analysis.md) §9.8; order kernel and Aggr3 tasks in §9.7.

### 2.4 `cuPHY-CP/cuphydriver/src/uplink/task_function_ul_aggr.cpp`: order task masks

`task_work_function_ul_aggr_1_orderKernel()`:
- The separate SRS order-kernel mask (`srsMask`) excludes any cell with `useCombinedSrsOrder()`. Before, only `SINGLE_SECT_MODE` was excluded.
- **New:** for a combined, non-SINGLE_SECT cell with an SRS buffer (`ulbuf_st2`), set its bit in `nonSrsUlMask`. The main order kernel then also runs in slots with SRS but no PUSCH/PUCCH/PRACH.
- Unchanged: `numPrbPuschPucch -= numPrbSrs` still applies only to real `SINGLE_SECT_MODE`. For the shared-eAxC RU, SRS PRBs are separate sections and are **not** subtracted from PUSCH.

### 2.5 `cuPHY-CP/cuphydriver/src/uplink/order_entity.cpp`: order kernel configuration

`OrderEntity::runOrder()` (DOCA main path):
- "Nothing to reorder" check: a combined (shared-eAxC) cell with only an SRS buffer and SRS PRBs is accepted.
- The SRS fields of the main order-kernel config (`srs_eAxC_map`, `srs_buffer`, `srs_prb_x_slot`, `srs_prb_stride`, `srs_ordered_prbs`, `srs_start_sym`) are filled when `cell_ptr->useCombinedSrsOrder() && buf_srs != nullptr`. Before, this required `getRUType() == SINGLE_SECT_MODE`. This also sets `srs_mode = 3` (`ORDER_KERNEL_SRS_AND_PUSCH`).
- `launch_order_kernel_doca_single_subSlot(...)` gets a new last argument: `pdctx->getStartSectionIdSrs()` when `srs_mode == 3`, otherwise `ORDER_KERNEL_SRS_SECTION_ID_DISABLED`.

#### 2.5.1 What `srs_mode` is, and why the `srs_mode == 3` check

```cpp
int srs_mode = srsForRuTypeAllSym ? 3 : 0;
...
srs_mode,                                            // -> srs_enable (kernel variant, compile-time template)
(srs_mode == 3) ? pdctx->getStartSectionIdSrs()      // 2600
                : ORDER_KERNEL_SRS_SECTION_ID_DISABLED   // 0xFFFF
```

`srs_mode` is passed as the `srs_enable` argument and selects the order-kernel template variant (`order_cuda_kernels.cu`):

| Value | Define | Kernel |
|---|---|---|
| 0 | `ORDER_KERNEL_PUSCH_ONLY` | Main UL order kernel: PUSCH, PUCCH and PRACH only |
| 1 | `ORDER_KERNEL_SRS_ENABLE` | Dedicated SRS order kernel on `rxqSrs_` (separate SRS path, not used for a shared eAxC) |
| 3 | `ORDER_KERNEL_SRS_AND_PUSCH` (`SRS(2) \| PUSCH(1)`) | **Combined** kernel: PUSCH, PUCCH, PRACH and SRS in one kernel on the UL RXQ, 1024 threads (`ORDER_KERNEL_PINGPONG_SRS_NUM_THREADS`) |

Two defines share the value 1: `ORDER_KERNEL_SRS_ENABLE` and `ORDER_KERNEL_PUSCH`. In `srs_enable`, 1 means the SRS-only kernel. The dispatcher compares the value to 0, 1 or 3; it does not test bits.

**When it is 3:** `srsForRuTypeAllSym` is set when, for any cell in the slot, all three hold:
- `useCombinedSrsOrder()` is true;
- `buf_srs != nullptr`;
- `srsNumPrb > 0`.

For the Delta RU that is every slot with an SRS PDU. Other slots use mode 0.

**What mode 3 changes in the kernel** (details in 2.7):
- Sections with ID ≥ `srs_section_id_start` (2600) go to the SRS buffer only. Sections below 2048 go to PUSCH, and 2048–2051 go to PRACH.
- In an SRS-only slot, a PUSCH-range section is skipped (there is no PUSCH buffer).
- SRS PRBs count toward `srs_ordered_prbs`. The kernel exits only when PUSCH, PRACH and SRS PRBs have all arrived, or on timeout. This is the timing coupling in section 4, item 1.

**Why the `srs_mode == 3` check:** it supplies the new `SRS_SHARE_EAXC` argument `srs_section_id_start`:
- Mode 3: `start_section_id_srs` (2600), so routing by section ID is on.
- Mode 0: `ORDER_KERNEL_SRS_SECTION_ID_DISABLED` (0xFFFF), so routing is off.

0xFFFF is only a safety value. In mode 0 the check is already removed at compile time (`if constexpr`), and a 12-bit section ID can never reach 0xFFFF. The test-bench launches also pass `ORDER_KERNEL_SRS_SECTION_ID_DISABLED`, so routing by section ID happens only in this combined DOCA launch.

**Real SINGLE_SECT_MODE RU:** it also gets mode 3 with 2600 passed in, and nothing changes for it. Its SRS is carried inside the PUSCH section (ID below 2048), so no section ever reaches 2600. Its SRS still comes from the upstream "copy on `srsStartSym`" path, which is gated by `ru_type_cell == SINGLE_SECT_MODE`.

### 2.6 `cuPHY-CP/cuphydriver/include/gpudevice.hpp`

- **New** macro `ORDER_KERNEL_SRS_SECTION_ID_DISABLED (0xFFFF)`. Section IDs are 12 bits, so no section can match it.
- `launch_order_kernel_doca_single_subSlot()`: new trailing parameter `uint16_t srs_section_id_start = ORDER_KERNEL_SRS_SECTION_ID_DISABLED`. The default keeps the SRS-kernel call site unchanged.

### 2.7 `cuPHY-CP/cuphydriver/src/uplink/order_cuda_kernels.cu`: section routing on the GPU

- `ORDER_KERNEL_SRS_SECTION_ID_DISABLED` guard-defined, because this file does not include `gpudevice.hpp`.
- `order_kernel_doca_single_subSlot_pingpong<...>`: new parameter `uint16_t srs_section_id_start` (after `srs_start_sym`). It is passed at all 6 call sites in `launch_order_kernel_doca_single_subSlot()`; the 2 test-bench call sites pass `ORDER_KERNEL_SRS_SECTION_ID_DISABLED`.
- Per-section routing in combined mode (`srs_enable == ORDER_KERNEL_SRS_AND_PUSCH`):

  ```
  is_srs_section = (section_id >= srs_section_id_start) && (srs_buffer_cell != nullptr)
  if is_srs_section:
      buffer = SRS buffer, offset = oran_srs_get_offset_from_hdr(eAxC index, symbol - srsStartSym, startPrbu)
  else if section_id < prach_section_id_0:              # PUSCH/PUCCH
      if pusch_buffer_cell == nullptr: skip this section (SRS-only slot)
      buffer = PUSCH buffer
      if ru_type == SINGLE_SECT_MODE and symbol == srsStartSym: also copy to SRS buffer   (upstream behaviour)
  else:                                                 # PRACH, unchanged
  ```

- Dual-copy decompress condition changed from `buffer == srs_buffer_cell` to `gbuf_offset_ptr_srs != NULL`. Behaviour is the same for SINGLE_SECT_MODE. A shared-eAxC SRS section is written **only** to the SRS buffer.
- PRB accounting: an SRS section adds to `warp_srs_ordered_prbs_cell` and to the slot total. The slot total target is already `pusch + prach + srs` PRBs in combined mode. It does **not** touch PUSCH per-symbol completion (`pusch_prb_symbol_ordered`, `sym_ord_done_*`), so PUSCH sub-slot processing is unaffected.
- The upstream SINGLE_SECT dual copy also gained a `srs_buffer_cell != nullptr` guard.

---

## 3. Not modified (and why)

| Item | Reason |
|---|---|
| `cuphydriver/src/common/fh.cpp` (C-plane) | Already sends SRS as its own Section Type 1 message per eAxC with section IDs 2600/2601 for MULTI_SECT_MODE |
| `scfl2adapter` | Parses the OAI SRS PDU correctly (`timeStartPosition = 12`, `numSymbols = 1`). The "SRS without PUSCH" rejection applies only to real `SINGLE_SECT_MODE` |
| cuPHY `SrsRx` / `srs_chEst` | Input buffer layout is identical to the dedicated SRS order kernel's output (same `oran_srs_get_offset_from_hdr`, `srs_prb_stride`, `ORAN_MAX_SRS_SYMBOLS`) |
| OAI L2 | Already correct for Aerial. It relies on the existing `time_start_position = l0` rewrite in `gNB_scheduler_srs.c`; keep it |
| RU M-plane XML | Nothing to change. The RU returns SRS on UL0–3 |

---

## 4. Known limitations / risks

1. **Combined ordering couples PUSCH and SRS completion.** The main order kernel exits when PUSCH + PRACH + SRS PRBs have all arrived. If the RU does not return SRS for an SRS C-plane, the UL order kernel waits until `ul_order_timeout_gpu_ns` (3 ms) in SRS slots.
2. `eAxC_id_srs` must equal `eAxC_id_pusch` (same IDs, same order). The combined launches pass the PUSCH eAxC map as the SRS antenna map (upstream behaviour).
3. Only `ul_order_kernel_mode: 0` (ping-pong) is supported. `cpu_init_comms` and the order-kernel test bench (`enable_ok_tb`) paths were not adapted.
4. `ru_type_for_srs_proc` is a per-slot global taken from the first UL cell. A multi-cell mix of shared-eAxC and dedicated-SRS-eAxC cells is not supported. This setup has one cell.
5. The name `ru_type_for_srs_proc` is misleading: for a shared-eAxC cell it means "combined SRS ordering", not the RU type (see 2.3.1). It was not renamed, to keep the diff against upstream small.
6. `fh.cpp` still prints `NVLOGE` "YJ" debug lines for every SRS C-plane section. Lower them to debug level once validated.

---

## 5. Verification checklist

1. **Build** in the cuBB container (`./build.sh`) and check that `cuphydriver`, `aerial-fh-driver` and `order_cuda_kernels.cu` compile.
2. **Start-up logs:** both shared-eAxC messages from section 1 appear. There is no `rte_flow` creation error.
3. **SRS slot**, i.e. `(SFN·20 + slot − Toffset) mod 160 = 0` (first UE: SFN mod 8 = 0, slot 7):
   - No "ERROR invalid section_id 2600/2601" from the order kernel.
   - No UL order-kernel timeout lines in SRS slots.
   - The phydriver log shows "requesting … SRS PRBs" = 1088 (272 PRB × 4 eAxC).
   - `SRS.ind` is sent, with a non-zero report and a valid TA.
4. **OAI:** enable `SRS_IND_DEBUG` in `gNB_scheduler_ulsch.c`. Check that `UL-RI`/`TPMI` update in the MAC stats (`srs_stats`). With a 2-port-capable UE, check for 2-layer PUSCH.
5. **PUSCH regression:** UL throughput and BLER in non-SRS slots and SRS slots are unchanged versus before the change.
6. **Optional:** take an `ul_pcap_capture_enable` / tap capture of an SRS slot. On eAxC 0–3, symbol 12 should carry U-plane sectionId 2600 (PRB 0–254) and 2601 (PRB 255–271).

---

## 6. Reference: SRS data path (routing, storage, channel-estimation input and output)

This section follows SRS from the NIC to `SRS.indication` with the shared-eAxC change in place. Only steps 2 and 3 are changed by `SRS_SHARE_EAXC`. The rest is upstream code, listed so that the whole path can be found in the source. Paths are relative to `aerial-cubb/`.

### 6.1 Overview

```
RU U-plane (eAxC 0-3, sectionId 2600/2601, symbol 12)
 -> NIC UL RXQ                                   (peer.cpp, Peer::create_rx_rule)
 -> main UL order kernel, srs_mode 3             (order_cuda_kernels.cu, is_srs_section)
 -> ST2 buffer [ant][sym - srsStartSym][prb][sc], fp16      (cuphydriver_api.cpp, getNextUlBufferST2)
 =  cuPHY tDataRx {sc, sym, ant}                 (physrs_aggr.cpp, same GPU memory, no copy)
 -> srsChEstKernel                               (srs_chEst.cu, srsChEstKernelInner)
      |- tChEstBuff  (fp16 H per PRG)  -> L1 CV bank (L1 beamforming, not sent to L2)
      |- tChEstToL2  -> srsChEstNormalizationKernel -> int16 H -> memcpy -> nvIPC SRS.ind data buffer
      '- cuphySrsReport_t (ToA, SNR)   -> memcpy -> host SRS reports
 -> phy::send_srs_indication                     (scf_5g_fapi_phy.cpp) -> SRS.ind -> OAI
```

### 6.2 Steps and code locations

| # | Step | Code | What happens |
|---|---|---|---|
| 1 | SRS buffer allocation | `cuPHY-CP/cuphydriver/src/common/cuphydriver_api.cpp`: `ulbuf_st2 = cell_ptr->getNextUlBufferST2()` | One "ST2" SRS IQ buffer per cell per SRS slot |
| 2 | NIC steering (**`SRS_SHARE_EAXC`**) | `cuPHY-CP/aerial-fh-driver/lib/peer.cpp`: `Peer::create_rx_rule()` | eAxC 0–3 go to the UL RXQ only (SRS rule skipped for shared eAxCs, 2.2) |
| 3a | Order-kernel config (**`SRS_SHARE_EAXC`**) | `cuPHY-CP/cuphydriver/src/uplink/order_entity.cpp`: `if(cell_ptr->useCombinedSrsOrder() && buf_srs[cell_idx] != nullptr)` | `srs_buffer = buf_srs` (ST2), `srs_eAxC_map`, `srs_prb_x_slot`, `srs_prb_stride`, `srs_start_sym`, `srs_mode = 3` (2.5, 2.5.1) |
| 3b | Section routing on the GPU (**`SRS_SHARE_EAXC`**) | `cuPHY-CP/cuphydriver/src/uplink/order_cuda_kernels.cu`: `is_srs_section = (section_id >= srs_section_id_start) && (srs_buffer_cell != nullptr)` | Section ≥ 2600 → `buffer = srs_buffer_cell`, offset from `oran_srs_get_offset_from_hdr()`, IQ decompressed there (2.7) |
| 4 | Storage layout | `cuPHY-CP/aerial-fh-driver/include/aerial-fh-driver/oran.hpp`: `oran_srs_get_offset_from_hdr(pkt, flow_index, symbols_x_slot, prbs_per_symbol, prb_size, startPrb, start_symbol_x_slot)` | See 6.3 |
| 5a | ChEst input descriptor | `cuPHY-CP/cuphydriver/src/uplink/physrs_aggr.cpp` constructor: `tDataRxInput[idx] = cuphy::tensor_device(CUPHY_C_16F, ORAN_MAX_PRB * 12, ORAN_MAX_SRS_SYMBOLS, MAX_AP_PER_SLOT_SRS)` | Tensor `{subcarrier, symbol, antenna}`, matching the ST2 layout |
| 5b | ChEst input binding | `physrs_aggr.cpp`, `PhySrsAggr::setup()`: `DataIn.pTDataRx[count].pAddr = aggr_ulbuf_st2[idx]->getBufD()` | cuPHY reads the ST2 buffer directly (no copy) |
| 5c | cuPHY side | `cuPHY/src/cuphy_channels/srs_rx.cpp`: `m_hPrmDataRx = pDynPrm->pDataIn->pTDataRx`; `cuPHY/src/cuphy/srs_chEst/srs_chEst.cu`: `cellDescrs[cellIdx].tDataRx = ...` | Descriptor passed to the kernel |
| 5d | Read in the kernel | `srs_chEst.cu`, `srsChEstKernelInner()`: `__half2 y = tDataRx({loadScIdx, symIdx, blockStartAnt + antIdx})` | Start of the MMSE math (see [`SRS_chEst_rank_estimation.md`](SRS_chEst_rank_estimation.md)) |
| 6a | Output: L1 H | `srs_chEst.cu`: `tChEstBuff({chEstBuffOffset + grpIdx, blockStartAnt + antIdx, portToUeAntMap[uePortIdx]}) = avgH`; buffer from `CvSrsChestMemBank->preAllocateBuffer()` in `PhySrsAggr::setup()` | Per-PRG H `[prg][gnbAnt][ueAnt]`, fp16/fp32, kept in L1 by RNTI / `srsChestBufferIndexL2` for beamforming weights |
| 6b | Output: H for L2 | `srs_chEst.cu`: `tChEstToL2Inner({...}) = ...`, then `srsChEstNormalizationKernel` writes int16 `tChEstToL2`; GPU scratch `m_gpuAddrsChEstToL2Vec` (`srs_rx.cpp`) | Normalized int16 I/Q `[prg][gnbAnt][port]` |
| 6c | Output: report | `srs_chEst.cu`: `pUeSrsReport = d_pSrsReports + ueIdx` | `cuphySrsReport_t`: `toEstMicroSec`, `widebandSnr`, … |
| 7a | Destination in the SRS.ind | `cuPHY-CP/scfl2adapter/lib/scf_5g_fapi/scf_5g_slot_commands.cpp`: `srs_params->srs_chest_buffer[nSrsUes] = p_desc->data_buf + data_len` (after the 9 B `scf_fapi_norm_ch_iq_matrix_info_t` header); `physrs_aggr.cpp`: `pSrsChEstToL2[k].pChEstCpuBuff = pparms->srs_chest_buffer[k]` | The L2 adapter reserves `nAntPorts × nPrg × nRxAntSrs × 4 B` inside the nvIPC data buffer |
| 7b | GPU → host copy | `srs_rx.cpp`, `SrsRx::copyOutputToCPU()` | Batched memcpy of `m_gpuAddrsChEstToL2Vec[ue]` → `pChEstCpuBuff` (straight into the nvIPC message), `d_srsReports` → `h_srsReports` |
| 8 | SRS.indication | `physrs_aggr.cpp`, `PhySrsAggr::callback()` → `ul_cb.srs_cb_fn(..., &DataOut, ...)` → `scf_5g_fapi_phy.cpp`, `phy::send_srs_indication()` | TA from `pSrsReports[].toEstMicroSec` (via `ul_ind_ta`), SNR from `widebandSnr`; H already in the data buffer. Sent to OAI over nvIPC |

### 6.3 ST2 (SRS IQ) buffer layout

```
offset = eAxC_idx              * symbols_x_slot * prb_stride * prb_size
       + (symbol - srsStartSym)                 * prb_stride * prb_size
       + startPrb                                            * prb_size
```

- Layout `[antenna][SRS symbol][PRB][12 subcarriers]`, fp16 complex (`__half2`), `prb_size` = 12 × 4 B.
- `prb_stride` = `srs_prb_stride` from the M-plane, or `ORAN_SRS_PRBS_X_PORT_X_SYMBOL` when it is 0 (`cell.cpp`).
- `eAxC_idx` is the index in `eAxC_id_srs` (here eAxC 0–3 → antennas 0–3).
- With this config, symbol 12 is SRS symbol index 0. PRB 0–254 come from section 2600 and PRB 255–271 from section 2601.
- cuPHY sees the same memory as `tDataRx {sc = prb·12 + k, sym, ant}`.
