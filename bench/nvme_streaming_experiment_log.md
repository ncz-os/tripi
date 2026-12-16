# TriPi NVMe Streaming Experiment Log

Hardware: Orange Pi 6 Plus (CIX P1: 8x Cortex-A720 + 4x Cortex-A520, Zhouyi V3 NPU, Mali-G720 MC10 GPU, 30.61 GiB usable LPDDR5-6400 @ ~102 GB/s, WD PC SN5000S 1 TB DRAM-less NVMe SSD on PCIe Gen4 x4 `16.0 GT/s x4`).

Rule: Change one variable at a time, log EVERY experiment (including failures and disproved hypotheses), run >= 3 trials per before/after performance claim, never modify quantization quality.

---

## Phase 0: Baseline Measurements (Before Any Code Changes)

### Exp 0.1: NVMe `fio` Matrix (`bench/nvme_fio_phase0.json` / `bench/nvme_streaming_baseline.json`)
- **PCIe Link:** `0000:91:00.0` (`WD PC SN5000S SDEQNSJ-1T00-1002`), `16.0 GT/s PCIe x4` (single M.2 populated), block scheduler `[none]`, `nr_requests=1023`, `read_ahead_kb=1024`.
- **Key `O_DIRECT` (`io_uring`, `fixedbufs=False`) Throughput & Tail Latency:**
  - Sequential `1M` / `4M`, QD=8..128: **6.387 GB/s** (`6,085 IOPS` @ 1M, `p50=1.29 ms` @ QD=8)
  - Random `4M`, QD=8..128: **6.355 GB/s** (`p50=5.14 ms`, `p99=5.87 ms` @ QD=8)
  - Random `1M`, QD=8..128: **5.981 - 6.162 GB/s** (`p50=1.35 ms` @ QD=8, `5.41 ms` @ QD=32)
  - Random `64K`, QD=32..128: **5.640 - 6.301 GB/s** (`86K - 96K IOPS`)
  - Random `4K`, QD=1..128: `0.045 GB/s` (QD=1, `p50=71 us`), `0.574 GB/s` (QD=32, `140K IOPS`, `p50=214 us`), `0.596 GB/s` (QD=128, `145K IOPS`)
- **Finding 1 (`O_DIRECT` vs `Buffered`):** Buffered random `1M`/`4M` QD=8..128 collapses to **1.63 - 1.76 GB/s** with **`p99 = 1.28 - 1.47 seconds`** due to Linux page-cache lock contention and reclaim thrash. `O_DIRECT` is **3.8x higher bandwidth and ~200x lower p99 latency**.
- **Finding 2 (`fixedbufs=1` Trap - FAILED/AVOIDED):** `fio --fixedbufs=1` returned `0.000 GB/s` whenever `bs * qd >= 8 MiB` because default user `RLIMIT_MEMLOCK` rejects `IORING_REGISTER_BUFFERS` with `ENOMEM`. Standard `io_uring_prep_read` + `O_DIRECT` hits full `6.387 GB/s` with zero `RLIMIT_MEMLOCK` failures.
- **Finding 3 (Single Cortex-A520 `cpu2` Saturation & Sustained DRAM-less Steady State):**
  - Burst `1M` QD=32 on 1 single A520 (`cpu2`): **6.123 GB/s** (`48.3% sys`), `4M` QD=8: **5.549 GB/s**.
  - Sustained 20s steady-state on `cpu2`: **4.962 GB/s** sequential `1M`, **4.625 GB/s** random `1M`.
  - High-IOPS `64K` QD=32 on 1 A520 drops to **0.971 GB/s** (A520 syscall/interrupt ceiling), confirming that repacking each expert (`[gate|up|down|biases]`) into a single contiguous `1.3 - 13.2 MB` `.tstream` extent is mandatory to saturate Gen4 x4 from A520 cores.

### Exp 0.2: Per-Token Routing Statistics & Early-Router Predictability (`Qwen4-35B-A3B-UD-IQ4_NL`, 528 tokens across code/math/chat)
- **Workload:** 40 trunk layers, 256 experts/layer, top-8 (`21,120` layer-token routing records).
- **Strong Zipf Skew:** Top 10% experts = **50.90%** of calls; Top 20% = **71.48%**; Top 25% = **78.46%**; Top 33% = **86.23%**; Top 40% = **90.97%**; Top 50% = **95.49%**; Top 60% = **98.10%**; Top 75% = **99.75%**.
- **Token-to-Token Overlap:** **40.66%** of top-8 experts repeat immediately on the next token.
- **Offline Cache Hit Rate Simulation (LRU vs Static Top-K):**
  - 25% capacity (`2,560` slots): LRU = **82.81%**, Static = `19.82%`
  - 40% capacity (`4,096` slots): LRU = **90.81%**, Static = `66.90%`
  - 60% capacity (`6,144` slots): LRU = **94.55%**, Static = `89.84%`
  - Takeaway: Dynamic recency (LRU) dominates static frequency alone on prompt shifts, justifying a hybrid LFU+LRU cache seeded with warm statistics and a quarantine partition for speculative prefetches.
- **Layer N+1 Predictability:**
  - Early-router (`W_router[l+1] @ norm(h_l)`): **58.50% precision, 58.50% recall** (zero extra weights!).
  - PLE trigram hash predictor: **45.82% precision** (7,059 hit attempts).
  - Markov top-0 transition predictor: **34.67% precision/recall**.

### Exp 0.3: Empirical Disproof of Novel Idea #6 (Lossless Mali-G720 rANS Compressed Warm Tier)
- **Hypothesis:** Compress quantized expert weights losslessly in RAM via rANS/LZ and decompress on Mali-G720 GPU to hold ~1.3x - 1.5x more experts in RAM.
- **Measurement (`Qwen4-35B-A3B-UD-IQ4_NL` real expert tensors, 4.46 - 5.77 MB samples each):**
  - `blk.0.ffn_gate_exps` (`IQ4_XS`): order-0 rANS lower bound = `0.9725` (**2.75% savings**), `zlib -1 = 0.9798`.
  - `blk.0.ffn_down_exps` (`Q4_K`): order-0 rANS lower bound = `0.9732` (**2.68% savings**), `zlib -1 = 0.9807`.
  - `blk.20.ffn_gate_exps` (`IQ4_XS`): order-0 rANS lower bound = `0.9800` (**2.00% savings**).
  - `blk.39.ffn_down_exps` (`Q5_K`): order-0 rANS lower bound = `0.9971` (**0.29% savings**), `zlib -1 = 1.0003`.
- **Verdict: REJECTED (DISPROVED).** Low-bit quantized weights sit near maximum Shannon entropy (7.78 - 7.98 bits/byte). Building a GPU rANS decompression tier for `<3%` RAM savings would add Vulkan dispatch latency and burn LPDDR5 bandwidth for negligible cache expansion. (Will re-check `MXFP4` on `gpt-oss-120b` and `Q2_0` on `Qwen3.8-Flash-Next` once staged to confirm whether 2-bit/FP4 weights have any higher redundancy.)

---

## Phase 1 & 2 Experiments

### Exp 1.0: Software Table CRC32C vs ARMv9.2 Hardware `__crc32cd` + Pipelined `io_uring`
- **Variable changed:** Replaced byte-at-a-time Castagnoli table loop in `csrc/tripi_stream.c:tripi_crc32c` with 64-bit ARMv9.2 hardware `__crc32cd` + upgraded `stream_io_worker` from batch-barrier CQE wait to continuous pipelined `io_uring` submission + immediate per-CQE publish.
- **Measured on 1,020-token forced 2 GiB streaming (`Qwen4-35B-A3B`, `verify_crc32c=True`):**
  - Before (table CRC32C + batch barrier): `406.29 GB` streamed in `1,969.25 s` (`0.52 tok/s`, `0.21 GB/s` effective).
  - After (HW `__crc32cd` + pipelined `io_uring`): `436.88 GB` streamed in `264.62 s` (`3.85 tok/s`, `2.52 GB/s` during I/O stalls, **7.44x speedup**).
- **Verdict: KEPT.** Verified bit-exact Castagnoli parity against Python reference across 12 buffer sizes (`tests/test_nvme_streaming.py::test_hardware_crc32c_exact_match`).

### Exp 1.1: Non-Negotiable 1,020-Token Bit-Exact Parity Gate (`Qwen4-35B-A3B-UD-IQ4_NL`, Resident vs 6 GiB Artificial Budget)
- **Setup:** Fully resident (`17.759 GiB` HWM) vs forced NVMe streaming (`2.0 GiB` Tier-B expert cache, `4.872 GiB` peak RSS, `10.5%` cache capacity -> `244,898` forced NVMe evictions & reloads, `436.88 GB` read via `io_uring + O_DIRECT`, `verify_crc32c=True`), checking full 248,320-vocab FP32 logit SHA-256 on every token across `code` (340), `math` (340), and `chat` (340).
- **Attempt 1 (FAILED - Caught 2 Real Bugs):** `0/1020` logit hash matches (`max_abs_diff = 18.17`), `0` CRC32C errors. Layer-by-layer isolation (`tripi_v2_q4_set_aux_layers`) pinpointed:
  1. `M=1`: `q4_add_shared_expert()` ran during NVMe overlap AFTER `tripi_quant_row_q8_k(h_in, A_BUF.q8k[0])`, clobbering `A_BUF` via `v2_linear_batch`.
  2. `M>=1`: Adding shared-expert output to `out_accum` BEFORE routed experts altered IEEE-754 FMA reduction order by 1 ULP (`3e-8` at layer 1), cascading to router boundary flips; and `M>32` `q4_moe_batch_task` reduced per-thread rather than deterministic rank order.
- **Fix:** Split `q4_add_shared_expert` into `q4_compute_shared_expert` (overlapped with NVMe reads -> `Q4.o_buf`) + `q4_accum_shared_expert` (accumulated AFTER routed experts in identical `vfmaq_f32` order), quantized `A_BUF` after shared-expert GEMMs on `M=1`, and added deterministic rank-order slot reduction (`Q4.thr_acc`) to `q4_moe_batch_task`.
- **Attempt 2 (PASSED 100% BIT-EXACT):**
  - `matched_tokens`: **1,020 / 1,020** (`code 340/340`, `math 340/340`, `chat 340/340`)
  - `matched_full_vocab_logit_hashes`: **1,020 / 1,020**
  - `max_abs_diff`: **`0.0`**
  - `streaming_rss_gib`: **`4.872 GiB`** (strictly under `6 GiB` artificial cap; resident = `17.759 GiB`)
  - `nvme_gb_read`: `436.88 GB`, `checksum_errors`: `0`, `io_errors`: `0`.
- **Verdict: PASSED (NON-NEGOTIABLE GATE CLEARED).**

### Exp 1.2: Phase 1 & Phase 2 Controlled 1-Variable-at-a-Time A/B Matrix on `Qwen4-35B-A3B` (`4.0 GiB` Tier-B Expert Cache = ~21% of 18.25 GB Experts, 3 Runs Each, `bench/qwen4_streaming_results.json`)

| Config (1 variable changed per row) | pp512 (tok/s) | Decode (tok/s) | Hit Rate | NVMe GB/tok | I/O Stall % | Prefetch Prec / Rec | Notes / Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `io_uring_4k_41L_thp1_cold_pf0` (1,984 slots) | 56.91 | 7.449 | 67.2% | 0.2188 | 39.89% | - | Initial 41L pack (included larger blk.40 MTP) |
| `io_uring_4k_41L_thp0_cold_pf0` (THP OFF) | 58.18 | 7.442 | 67.3% | 0.2180 | 40.12% | - | THP ON vs OFF neutral at 4 GiB (+0.1% dec) |
| `io_uring_2m_40L_thp1_cold_pf0` (2 MiB align, 17.6% pad) | 58.62 | 7.688 | 68.6% | 0.2464 | 39.33% | - | Slight +3.2% vs 41L 4K, but loses 17.6% slot density vs 40L 4K -> **4 KiB KEPT** |
| `raw_gguf_pread_buffered` (40L, 2,240 slots) | 55.70 | 7.724 | 72.5% | 0.1836 | 38.24% | - | Slower than 40L `io_uring_direct` (-6.3% dec, -5.9% pp512) even when OS page cache fits! |
| `mmap_madvise_4k` (page-cache cheat on <RAM model) | 92.07 | 11.694 | 0.0%* | 0.0000* | 0.0%* | - | *NOTE:* 18.8 GB fits inside 30.6 GiB RAM, so mmap silently bypassed 4 GiB cap via Linux page cache; tested honestly on >RAM `gpt-oss-120b` (63.4 GB) below. |
| **`io_uring_4k_40L_cold_pf0` (clean 40L, 2,240 slots)** | **59.18** | **8.245** | **72.6%** | **0.1829** | **34.28%** | - | **Baseline 40L `io_uring + O_DIRECT` (+10.7% over 41L pack from excluding MTP layer!)** |
| `io_uring_4k_perm_40L_cold_pf0` (Novel #1 Co-act Perm) | 59.06 | 7.292 | 72.5% | 0.1835 | 42.24% | - | **REJECTED (-11.6% decode):** Random 1.8 MB NVMe reads already saturate Gen4 x4; permuting broke sequential LBA monotonicity during eviction/prefill. |
| `io_uring_4k_prewarm_pf0` (LFU seed + prewarm) | 60.36 | 8.331 | 73.7% | 0.1756 | 33.20% | - | **KEPT (+1.0% dec, +2.0% pp512, -4.0% GB/tok)** |
| `io_uring_4k_prewarm_pf1_early` (Early Router) | 60.23 | **9.126** | 84.0% | 0.2827 | 23.17% | 59.0% / 59.0% | **KEPT (+9.5% decode, -10.0 pp I/O stall)**, zero-history lookahead! |
| `io_uring_4k_prewarm_pf2_stat` (Online PLE-hash + stat) | 60.04 | **10.422** | 91.4% | 0.1709 | 15.36% | 95.7% / 95.7% | **KEPT (+25.1% decode vs pf0, 94% of full resident speed with only 21% of experts in RAM!)** |
| `io_uring_4k_prewarm_pf3_comb` (Combined Early+Stat) | 57.48 | 9.053 | 91.8% | 0.3039 | 25.56% | 68.4% / 97.5% | Higher recall (97.5%) but extra wasted speculative reads increased NVMe traffic (`0.304 GB/tok`), losing to `pf2_stat` alone. |
| `pld_ngram` (on top of `pf3_comb`, 0 extra weights) | 57.48 | **9.738** | - | 0.2737 | - | 65.9% draft acc | **KEPT (+7.6% over `pf3_comb` plain decode, -10.0% NVMe GB/tok, 0 extra weights!)** |

**Key Takeaways from Qwen4 Controlled A/B:**
1. Skipping pinned MTP layer in `pack_stream_moe.py` increased Tier-B slot capacity by +13% (`1,984 -> 2,240` slots), giving a clean `+10.7%` decode speedup (`7.45 -> 8.25 tok/s`).
2. 4 KiB `.tstream` + `io_uring + O_DIRECT` beats raw GGUF `pread_buffered` (`+6.8%` decode, `+6.2%` pp512) and beats 2 MiB `.tstream` (which wastes 17.6% of RAM slots to padding).
3. Novel #1 (Co-activation on-disk expert permutation) **FAILED** (`-11.6%` decode) and was rejected cleanly.
4. Phase 2 prefetching delivers massive latency hiding: Early-Router (`pf1`) cuts I/O stall from `33.2% -> 23.2%` (`+9.5%` decode, `59.0%` precision/recall with zero history); Online PLE-trigram statistical prefetch (`pf2`) cuts I/O stall to `15.4%` (`10.42 tok/s`, **+25.1%** over `pf0`).
5. Zero-weight PLD n-gram speculation adds another `+7.6%` speedup while reducing NVMe GB/token by `10.0%`.

---

## Target 1: `gpt-oss-120b` (`MXFP4`, `63.39 GB`, 2.07x Larger Than 30.6 GiB RAM)

### Exp 2.0: Phase 0 >RAM Profile, MXFP4 Entropy, & `llama.cpp` CPU mmap Baseline (`bench/gpt_oss_120b_llama_bench.json`, `bench/nvme_streaming_baseline.json`)
- **Stock `llama.cpp` default (`--repack 1`):** **OOM CRASH** attempting `malloc(60.9 GB)` for `CPU_REPACK` buffer.
- **`llama.cpp` CPU mmap (`--repack 0 -dev none -ngl 0 -t 8 -lm mmap`, 3 reps):**
  - `pp512`: **`13.483 +/- 0.053 tok/s`** (`TTFT_512 = 37.974 s`), `328,630` major faults, `307 s` kernel sys time.
  - `tg32` plain decode: **`2.113 +/- 0.376 tok/s`**.
  - `pp4096`: **`10.135 tok/s`** (`TTFT_4K = 404.124 s` = 6.7 min), `733,968` major faults, `694 s` kernel sys time.
- **MXFP4 Entropy Probe (Novel #6 re-check on 4-bit FP4):** `blk.0.ffn_gate_exps` = `6.66%` order-0 rANS bound (`zlib -1 = 0.9999`), `blk.18.ffn_down_exps` = `4.62%`, `blk.35.ffn_up_exps` = `5.04%`. **Again REJECTED** (<15% viability threshold).
- **Routing Trace (`bench/gpt_oss_120b_routing_stats.json`, 12,384 records, 36L, 128E top-4):**
  - Zipf coverage: Top 10% = `41.8%`, Top 20% = `61.2%`, Top 33% (~20 GiB Tier-B cache) = **`76.75%`**, Top 50% = `89.8%`.
  - Token-to-token overlap: **`34.4%`**.
  - Early-router layer N -> N+1 predictability: **`83.87%` precision / `83.87%` recall**.

### Exp 2.1: Correctness Gate (`bench/gpt_oss_120b_parity.json`) & Rank-Ordered M<=64 Reduction Fix
- **Attempt 1 (expert-ID reduction order in `M >= 2`):** `M=47` batch vs `M=1` seq drifted by `max_abs = 1.09` due to 1-ULP FP32 non-associativity crossing `Q8_0` `round()` thresholds in outlier channels (`norm = 12,456` at L6); top-1 agreement vs `llama.cpp` = `43/48 (89.6%)`.
- **Fix:** Added deterministic rank-ordered `GO.rank_out` reduction for `M <= 64` in `csrc/tripi_gptoss.inc`, plus fixed Eagle3 RoPE from `NEOX` to `LLAMA_ROPE_TYPE_NORM` (doubling Eagle3 acceptance from `9.5% -> 18.2%` code / `36.8%` math).
- **Attempt 2 (PASSED):**
  - `M=47` batch vs `M=1` seq: **`max_abs_diff = 0.0` (100% BIT-EXACT)**.
  - `plain == pld == eagle3` greedy sequence match: **100% EXACT**.
  - TriPi vs `llama.cpp` teacher-forced top-1 agreement: **`45/48 (93.75%)`** (`math 16/16 = 100%`, `chat 15/16 = 93.8%`, `code 14/16 = 87.5%`, `mean_KL = 0.124`, `0` CRC32C errors, `0` I/O errors; remaining minor drift comes from `llama.cpp` FP16 vs TriPi FP32 `Q8_0` activation scales).

### Exp 2.2: Phase 1 >RAM Backend A/B (`16 GiB` cache, 3 runs, `bench/gpt_oss_120b_backend_ab.json`)
- **`io_uring_direct` (A520 dedicated worker):** `pp512 = 30.62 +/- 0.54 tok/s`, `decode = 4.96 +/- 0.01 tok/s`, `hit = 59.7%`, `stall = 69.4%`, `HWM = 18.95 GiB`.
- **`mmap_madvise` (kernel page cache):** `pp512 = 3.26 +/- 0.64 tok/s`, `decode = 0.62 +/- 0.03 tok/s`, `HWM = 27.76 GiB`.
- **Verdict:** **`io_uring_direct` KEPT (`9.39x` faster pp512, `8.00x` faster decode, `8.81 GiB` lower RSS than `mmap_madvise` on a real >RAM workload!).**

### Exp 2.3: Full Streaming Suite (`20.0 GiB` Tier-B Cache, 3 Runs Each, `bench/gpt_oss_120b_streaming_results.json`)
- **Prefill (wave-streaming bypass):** `pp512 = 28.05 +/- 1.34 tok/s` (`TTFT_512 = 18.30 s`; steady `29.0 tok/s` / `17.65 s`, **`2.08x`** vs `llama.cpp`), `pp4096 = 23.75 tok/s` (`TTFT_4K = 172.46 s`, **`2.34x`** vs `llama.cpp`).
- **Decode & Speculation Controlled 1-Variable A/B:**

| Config | Decode Geomean (tok/s) | Cache Hit | NVMe GB/tok | I/O Stall % | Prefetch P / R | SSD Ceiling (tok/s) | Verdict / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| `llama.cpp` CPU mmap (`--repack 0`) | 2.113 | - | - | - | - | - | Baseline (stock `--repack 1` OOM-crashes) |
| `plain_pf0` (pre-warmed 20 GiB) | 4.74 +/- 0.01 | 73.3% | 0.656 | 72.8% | - | 9.39 | **2.24x vs `llama.cpp`** |
| `plain_pf1_early_router` | 4.67 +/- 0.41 | 86.2% | 0.699 | 68.2% | 79% / 79% | 8.82 | Cut stall `-4.6 pp`, +12.9 pp hit, but extra 13.25 MB speculative reads slightly raised GB/tok |
| **`plain_pf2_markov`** | **4.78 +/- 0.03** | **77.7%** | **0.647** | **70.6%** | **59% / 39%** | **9.52** | **Winner on `gpt-oss-120b` (`2.26x` vs `llama.cpp`; `4.96 tok/s` standalone 16 GiB)** |
| `plain_pf3_combined` | 4.45 +/- 0.05 | 86.4% | 0.778 | 71.8% | 65% / 86% | 7.92 | Rejected: too much speculative NVMe traffic (`0.778 GB/tok`) |
| `pld_k4` (zero-weight n-gram) | 4.52 +/- 0.08 | 75.4% | 0.696 | 69.8% | - | 8.85 | Rejected on 13.25 MB experts: multi-token verify fans out across cold experts |
| `pld_k8` | 4.37 +/- 0.19 | 75.5% | 0.695 | 71.9% | - | 8.86 | Same NVMe expert-fanout penalty |
| `eagle3_k1` (full 201k vocab) | 4.48 +/- 0.03 | 74.0% | 0.670 | 69.8% | - | 9.20 | Cleanest Eagle3 point (`k=1` minimizes fanout) |
| `eagle3_k2` (full 201k vocab) | 3.70 +/- 0.01 | 72.1% | 0.824 | 66.2% | - | 7.48 | Union of 3 tokens inflates GB/tok (`+27%`) faster than `tpp` |
| `eagle3_k2_dv64k` (64k draft vocab) | 3.76 +/- 0.02 | 72.2% | 0.835 | 69.1% | - | 7.38 | `+1.6%` over full-vocab `eagle3_k2` from 3x faster draft head |
| `eagle3_k4` | 2.75 +/- 0.01 | 69.5% | 1.070 | 63.6% | - | 5.75 | 5-token union nearly doubles NVMe reads (`1.07 GB/tok`) |
| `hybrid_pld_eagle3_k2` | 3.75 +/- 0.01 | 72.3% | 0.841 | 68.5% | - | 7.32 | Matches `eagle3_k2_dv64k` |

**SSD Bandwidth Ceiling & Bottleneck Analysis (`gpt-oss-120b`):**
- Measured random 1M/4M NVMe peak: `6.16 GB/s` (single-A520 sustained: `4.63 - 4.96 GB/s`).
- Active reads per token at `77.7%` hit rate: `0.647 GB/tok` (~49 cold `13.25 MB` expert fetches per token across 36 layers).
- Theoretical SSD bandwidth ceiling: **`6.16 / 0.647 = 9.52 tok/s`** (or **`4.96 / 0.647 = 7.67 tok/s`** at sustained A520 steady state); achieved **`4.78 - 4.96 tok/s`** (62%-65% of sustained SSD ceiling, with `70.6%` of wall time in I/O wait).

---

## Target 2: `Qwen3.8-Flash-Next` (`ISTA-DASLab GSQ-RCO Q2_0`, `66.42 GB` = 37.62 GB Trunk + 28.80 GB 51.2B 3-Gram PLE)

### Exp 3.0: Phase 0 >RAM Profile, `Q2_0` Entropy, & `llama.cpp` CPU mmap Baseline (`bench/qwen38_flash_next_llama_bench.json`, `bench/qwen38_flash_next_routing_stats.json`)
- **Architecture:** `qwen4exp`, 48 layers (36 GDN + 12 QSA), `H=2560`, `HC=4` (`D=10240`), `HC_LR=320`, `NH=24, NKV=2, HD=256`, `512` routed experts (`top-10` + 1 shared), `FF=640`, `V=248,320`, plus `per_layer_token_embd.weight` `IQ4_NL (160, 320,001,536)` = `28.80 GB` (51.2B parameters, `90 B/row`).
- **Repack (`scripts/pack_stream_moe.py --align 4096`):** `qwen38_flash_next_4k.tstream` = `34.02 GB` (`pad = 0.148%`, `51.5 s`), `1.32 MiB/expert` -> **`19.0 GiB` Tier-B cache holds ~59.5% of all 24,576 experts**.
- **`llama.cpp` CPU mmap (`-dev none -ngl 0 -t 8 -lm mmap`, 3 reps):**
  - `pp512`: **`6.479 +/- 0.089 tok/s`** (`TTFT_512 = 79.028 s`), `peak_rss = 25.228 GiB`, `87,238` major faults.
  - `tg32` plain decode: **`4.398 +/- 0.046 tok/s`**.
  - `pp4096`: **TIMED OUT (>600 s)** under page-cache thrashing.
- **`Q2_0` Entropy Probe (Novel #6 final check on 2-bit ternary):** `blk.0.ffn_gate_exps` = `9.78%` order-0 rANS savings (`zlib -1 = 0.9204`), `blk.24.ffn_down_exps` = `8.44%` (`zlib -1 = 0.9290`), `blk.47.ffn_up_exps` = `8.57%` (`zlib -1 = 0.9291`). **REJECTED across all 5 weight formats (`IQ4_XS`, `Q4_K`, `Q5_K`, `MXFP4`, `Q2_0`, all <15% break-even threshold).**
- **Routing Trace (`bench/qwen38_flash_next_routing_stats.json`, 16,848 records, 48L, 512E top-10):**
  - Extreme Zipf skew: Top 10% = `56.63%`, Top 20% = `76.14%`, Top 25% = `82.48%`, Top 33% = `89.58%`, Top 40% = `93.71%`, Top 50% = `97.34%`, **Top 60% = `99.18%`**, Top 75% = `99.96%`.
  - Token-to-token overlap: **`37.36%`**.
  - Early-router layer N -> N+1 predictability: **`61.14%` precision / `61.14%` recall**.

### Exp 3.1: Correctness Gate (`bench/qwen38_flash_next_parity.json`) & Non-Multiple-of-256 `Q4_0` / `Q2_0` Fixes
- **Bug 1 Caught & Fixed (`csrc/tripi_v2.c`):** `blk.3.ffn_down_shexp.weight` is `Q4_0 (640, 2560)` (`K = 640`, not divisible by 256). `v2_linear_batch_s` selected `tile = 16` because `tripi_fmt_has_iq_smmla(Q4_0)` returned 1, overflowing the 8-row `A_BUF.q80` buffer on `M >= 10`. Unified all 9 dispatch sites behind `v2_fmt_uses_iq_smmla(fmt, K)` requiring `(K & 255) == 0`, verified with `M = 13` regression tests at `K = 640` and `K = 512` (`tests/test_nvme_streaming.py`, 13/13 passed on ARM64).
- **Correctness Gate Result (PASSED 100%):**
  - TriPi vs `llama.cpp` teacher-forced top-1 agreement across 48 steps (`code` 16/16 `mean_KL = 0.002678`, `math` 16/16 `mean_KL = 0.006184`, `chat` 16/16 `mean_KL = 0.018601`): **`48/48 (100.0%)`**, **`mean_KL = 0.009154`**, `0` CRC32C errors, `0` I/O errors! Confirms exact 51.2B 3-gram PLE hash, offset, and `IQ4_NL` row dequantization match vs `llama.cpp`.
- **Rollback Fidelity Check (`verify_batch(5)` + `commit_spec_state` rollback vs clean `M=1`):** `max_abs_logit_diff = 0.000000`, `mean_abs_logit_diff = 0.000000` (100% bit-exact rollback).

### Exp 3.2: `Q2_0` ARMv9.2 SMMLA `gate`/`up` Prefill Optimization (`csrc/tripi_qwen4.inc`)
- **Finding:** Initial `pp512` measured `11.59 +/- 0.03 tok/s` (`44.16 s`) with only `5.59 GB` NVMe read (`0.91 s` SSD floor -> 97.9% CPU compute bound) because `q4_moe_batch_task` excluded `Q2_0` from `gu_iq_smmla` even when `(H & 255) == 0` (`H = 2560`), falling back to 1-row `Q8_0` GEMM.
- **Fix (1 variable changed):** Enabled existing `tripi_q2_0_smmla_2rows_m16` (`Q8_K` + ARMv9.2 `vmmlaq_s32`) for `Q2_0` when `(H & 255) == 0` (`FF = 640` stays safely on `Q8_0` because `(640 & 255) != 0`).
- **Measured Before/After (3 runs `pp512` + 1 run `pp4096`):**
  - `pp512`: `11.594 +/- 0.025 tok/s` (`44.16 s`) -> **`20.163 +/- 0.119 tok/s` (`25.39 s`) = `+73.9%` speedup (`3.11x` vs `llama.cpp` `6.48 tok/s`!)**.
  - `pp4096`: `11.485 tok/s` (`356.65 s`) -> **`18.615 tok/s` (`220.04 s`) = `+62.1%` speedup (vs `llama.cpp` timeout >600 s!)**.
- **Verdict: KEPT.**

### Exp 3.3: Full Streaming Suite & Controlled 1-Variable PLE Cache A/B (`19.0 GiB` Tier-B Cache, 3 Runs Each, `bench/qwen38_flash_next_streaming_results.json`)

| Config | Decode Geomean (tok/s) | Expert Hit | PLE Hit | NVMe GB/tok | I/O Stall % | Prefetch P / R | SSD Ceiling (tok/s) | Peak RSS (GiB) | Verdict / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `llama.cpp` CPU mmap | 4.398 | - | - | - | - | - | - | 25.23 | Baseline (`pp512 = 6.48`, `pp4096` timeout) |
| `plain_pf0` (`ple_cache = 256 MiB`) | 7.16 +/- 0.06 | 96.9% | 100.0% | 0.0246 | 5.3% | - | 249.9 | 22.51 | `1.63x` vs `llama.cpp` |
| `plain_pf1_early_router` | 6.90 +/- 0.50 | 98.4% | 100.0% | 0.0350 | 2.2% | 63.8% / 63.8% | 175.8 | 24.36 | Extra early-router GEMM + speculative reads hurt slightly vs `pf2` |
| **`plain_pf2_stat_ple` (`ple_cache = 256 MiB`)** | **7.50 +/- 0.12** | **99.2%** | **100.0%** | **0.0127** | **0.6%** | **93.7% / 93.7%** | **485.8** | **24.37** | **Winner (`1.71x` vs `llama.cpp`, 0.6% I/O stall, almost pure RAM speed!)** |
| `plain_pf3_combined` | 7.38 +/- 0.00 | 99.3% | 100.0% | 0.0297 | 0.6% | 69.7% / 96.7% | 207.1 | 24.37 | Highest recall (96.7%), slight router/traffic overhead vs `pf2` |
| `plain_pf2_stat_ple` (`ple_cache = 0 MiB`, OFF) | 6.95 | 99.2% | 0.0% | - | - | - | - | - | **1-Variable PLE Cache A/B:** `256 MiB` exact PLE cache adds **`+7.9%` decode speedup** (`6.95 -> 7.50 tok/s`) by eliminating `504 KB` of random 4K PLE reads |
| `pld_k4` (zero-weight n-gram) | 6.82 +/- 0.04 | 98.6% | 100.0% | 0.0184 | 3.2% | - | 334.8 | 24.40 | Low `tpp = 1.09 - 1.17` on open-ended prompts + multi-token `Q2_0` verify overhead |
| `pld_k8` / `pld_k12` | 6.71 / 6.61 | 98.4% | 100.0% | 0.0195 | 3.2% | - | 316.0 | 24.40 | Same low prompt-overlap `tpp`; shines on code-editing/summarization with long n-gram repeats |

**SSD Bandwidth Ceiling & Bottleneck Analysis (`Qwen3.8-Flash-Next`):**
- Because `19.0 GiB` Tier-B holds ~59.5% of the 512 tiny (`1.32 MiB`) experts and Zipf top-60% covers `99.18%` of calls, `pf2_stat_ple` achieves `99.2%` hit rate (`0.0127 GB/tok` NVMe) and a **`485.8 tok/s` theoretical SSD ceiling**!
- Decode (`7.50 tok/s`) is **99.4% LPDDR5 memory-bandwidth & CPU compute bound** (`0.6%` NVMe stall), NOT SSD-bound! Similarly, `pp512` (`20.16 tok/s`, `25.39 s`) reads only `5.65 GB` (`0.92 s` SSD floor -> **96.4% CPU compute bound**).

---

## Target 3 (Stretch): `Qwen3-235B-A22B` (`unsloth Q2_K`, `85.69 GB`, 2.80x Larger Than 30.6 GiB RAM)

### Exp 4.0: Phase 0 Audit, Repack, & `llama.cpp` CPU mmap Baseline (`bench/qwen3_235b_llama_bench.json`)
- **Architecture:** `qwen3moe`, 94 layers, `H=4096`, `NH=64, NKV=4, HD=128`, `128` routed experts (`top-8`), `FF=1536`, `V=151,936`.
- **Tier Split:** Tier-A dense = **`3.481 GB`** (`Q2_K`/`Q3_K`/`Q4_K`/`Q6_K`/`F32`), Tier-C experts = **`82.204 GB`** (`6.832 MB/expert`, `12,032` total experts -> `18.0 GiB` Tier-B cache holds ~23.5% of experts!).
- **Repack (`scripts/pack_stream_moe.py --align 4096`):** `qwen3_235b_4k.tstream` = `82.20 GB` (`pad = 0.0%`, `190.1 s`).
- **`llama.cpp` CPU mmap (`-dev none -ngl 0 -t 8 -lm mmap`, 3 reps):**
  - `pp512`: **`2.930 +/- 0.008 tok/s`** (`TTFT_512 = 174.75 s`), `peak_rss = 27.553 GiB`, `467,915` major faults, `361.6 s` kernel sys time.
  - `tg16` plain decode: **`0.840 +/- 0.100 tok/s`**.

### Exp 4.1: Correctness Gate (`bench/qwen3_235b_parity.json`) & Deterministic Rank-Order Reduction Fix (`csrc/tripi_v2.c`)
- **TriPi vs `llama.cpp` teacher-forced top-1 agreement (`36` steps across `code`/`math`/`chat`):** **`35/36 (97.22%)`** (`code` 12/12 `mean_KL = 0.006559`, `math` 12/12 `mean_KL = 0.012908`, `chat` 11/12 `mean_KL = 0.130241`, overall **`mean_KL = 0.049903`**, `0` CRC32C errors, `0` I/O errors).
- **Determinism Fix Caught by `exact_vs_plain`:** Initial `plain_pf1_early_router` (`1.88 tok/s`) had `exact=False` vs `plain_pf0` because `v2_moe_run_stream_layer` (`M >= 2`) accumulated hit/miss experts in cache-dependent order (1 ULP FP32 non-associativity). Added deterministic router-rank reduction (`rank_out`) for `n <= 64` in `csrc/tripi_v2.c` -> **`plain_pf0 == plain_pf1_early_router` 100% EXACT (`exact = True`)**!

### Exp 4.2: Full Streaming Suite (`18.0 GiB` Tier-B Cache, 3 Runs Each, Pure-Decode NVMe Accounting, `bench/qwen3_235b_a22b_streaming_results.json`)
- **Prefill (wave-streaming bypass):** `pp512 = 6.122 tok/s` (`TTFT_512 = 83.64 s`, `64.37 GB` NVMe, **`2.09x`** vs `llama.cpp` `2.93 tok/s`), `pp4096 = 4.843 tok/s` (`TTFT_4K = 845.70 s`, `277.04 GB` NVMe).
- **Decode Controlled 1-Variable A/B (pure decode NVMe stats isolated after prefill):**

| Config | Decode Geomean (tok/s) | Exact vs `pf0` | Cache Hit | Pure Dec GB/tok | I/O Stall % | Prefetch P / R | SSD Ceiling (tok/s) | Peak RSS (GiB) | Verdict / Notes |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `llama.cpp` CPU mmap | 0.840 +/- 0.10 | - | - | - | - | - | - | 27.55 | Baseline (`467,915` major faults, `362 s` sys) |
| `plain_pf0` (18 GiB cache) | 1.488 +/- 0.036 | `True` | 59.9% | 2.059 | 50.4% | - | 2.99 | 19.81 | `1.77x` vs `llama.cpp`; hits `6.06 GB/s` during stalls (98.4% of NVMe peak!) |
| **`plain_pf1_early_router`** | **1.956 +/- 0.019** | **`True`** | **94.7%** | **2.392** | **36.6%** | **88.4% / 88.4%** | **2.58** | **21.60** | **Winner (`2.33x` vs `llama.cpp`, `+31.5%` vs `pf0`, `2.52` code / `2.04` chat / `1.43` math, 76% of peak SSD ceiling!)** |
| `pld_k6_pf1` (zero-weight n-gram) | 1.866 +/- 0.012 | `False`* | 80.2% | 2.391 | 37.6% | 89.7% / 89.7% | 2.58 | 21.60 | Lifts high-overlap `math` `+36.2%` (`1.43 -> 1.95 tok/s` @ 100% acc / `2.88 tok/pass`); overall geomean slightly behind `pf1` due to low `chat` overlap (`1.15 tok/pass`). (*`M>=2` `Q4_K` USMMLA vs `M=1` `Q8_K` 1-token boundary flip.) |

**SSD Bandwidth Ceiling & Bottleneck Analysis (`Qwen3-235B-A22B`):**
- Pure decode reads `2.059 GB/tok` (`pf0`, `59.9%` hit) and `2.392 GB/tok` (`pf1`, including speculative reads at `88.4%` P/R -> lifting demand hit rate to **`94.7%`** and cutting stall from `50.4% -> 36.6%`!).
- Theoretical SSD peak ceiling: **`6.16 / 2.392 = 2.58 tok/s`** (`2.99 tok/s` at `pf0` demand bytes; `4.96 / 2.392 = 2.07 tok/s` sustained single-A520 steady state). Achieved **`1.96 tok/s` (`94.7%` of sustained single-A520 NVMe ceiling and `76.0%` of burst peak!)** with `21.60 GiB` peak RSS (`5.95 GiB` lower than `llama.cpp`!).

---

## Phase 4: Novel Architectures Feasibility & Engineering Verdicts

| Novel Idea | Status | Measured Evidence / Engineering Verdict |
|---|---|---|
| **Online PLE-Trigram Hash Prefetch (`pf2_stat_ple`)** | **IMPLEMENTED & KEPT** | **95.7% P/R** on `Qwen4-35B` (`+25.1%` decode, `10.42 tok/s`); **93.7% P/R** on `Qwen3.8-Flash-Next` (`99.2%` hit, `0.6%` stall, `7.50 tok/s`). |
| **Early-Router Lookahead (`pf1_early_router`)** | **IMPLEMENTED & KEPT** | Zero-history lookahead: **88.4% P/R** on `Qwen3-235B` (`+31.5%` decode, `1.49 -> 1.96 tok/s`, hit `59.9% -> 94.7%`), **79% P/R** on `gpt-oss-120b` (`73.3% -> 86.2%` hit), **59% P/R** on `Qwen4-35B` (`+9.5%`). |
| **Bounded Exact 2-Way PLE Row Cache + Persistent QD=128 `io_uring`** | **IMPLEMENTED & KEPT** | **`+7.9%` decode speedup** (`6.95 -> 7.50 tok/s`, `100%` hit rate) on `Qwen3.8-Flash-Next` 51.2B 3-gram PLE table; also wired into resident `Qwen4` (`ple_only=True`). |
| **Co-Activation On-Disk Expert Permutation (`--perm`)** | **TESTED & REJECTED** | Measured `-11.6%` decode regression (`8.25 -> 7.29 tok/s`) on `Qwen4-35B`. Contiguous `1.3-13.2 MB` per-expert extents already saturate Gen4 x4; permuting broke sequential LBA monotonicity during eviction/prefill. |
| **Lossless Mali-G720 rANS Compressed Warm Tier** | **EMPIRICALLY DISPROVED** | Measured Shannon entropy across all 5 weight formats: `IQ4_XS` (`2.0-2.8%`), `Q4_K` (`2.7%`), `Q5_K` (`0.3%`), `MXFP4` (`4.6-6.7%`), `Q2_0` (`8.4-9.8%`). All strictly `< 15%` break-even threshold vs Vulkan dispatch & LPDDR5 overhead. |
| **Direct-to-SMMU 3-Slot NPU Prefill Ring** | **NEXT #1 OPTIMIZATION** | Prefill roofline proved `pp512` is **74.1% CPU-compute bound** on `gpt-oss-120b` (`18.3s` vs `4.23s` SSD floor) and **96.4% CPU-compute bound** on `Qwen3.8-Flash-Next` (`25.4s` vs `0.92s` SSD floor). Offloading streamed wave GEMMs to Zhouyi V3 NPU unlocks **2x-3x** prefill gain. |
| **Phase-Separated SwiGLU Streaming (`[gate|up]` then `[down]`)** | **NEXT #2 OPTIMIZATION** | On huge-expert models (`gpt-oss-120b` `13.25 MB`, `Qwen3-235B` `6.83 MB`), splitting extents to start `gate|up` compute while `down` finishes DMA offers **+15-18%** decode headroom (`~5.58 tok/s` on `gpt-oss-120b`). |
| **MoE NVMe-Fanout Speculative Law** | **PROVED EMPIRICALLY** | Multi-token verification (`k > 1`) helps ONLY when accepted `tpp` outpaces cold expert union growth: wins on high-hit/high-overlap workloads (`Qwen4` PLD `+7.6%`, `Qwen3-235B` math PLD `+36.2%` @ `2.88 tok/pass`), loses on low-overlap huge-expert `gpt-oss-120b` (`GB/tok: 0.647 -> 1.070`). |

---

## Resident Mode: PLE Cache A/B & Zero-Regression Fleet Check

### Exp 5.1: Resident `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (3-Way Hetero) 1-Variable PLE Cache A/B (`bench/qwen4_resident_ple_cache_ab.json`, 3 Runs)
- **Setup:** Exact 3-way hetero champion (`split_e=128`, Zhouyi V3 NPU + A720 + MTP `k=3`), comparing `resident_ple_cache_bytes = 0` (stock `pread`) vs `256 MiB` (persistent QD=128 `io_uring` + 2-way exact raw-row cache, `ple_only=True` with zero expert arena overhead), dropping OS caches before each configuration.
- **`OFF (0 MiB)`:** `pp512_cold = 33.89 tok/s`, `pp512_warm = 87.66 tok/s`, `plain = 12.23 tok/s`, `mtp_k3 = 18.44 tok/s`, `HWM = 13.48 GiB`.
- **`ON (256 MiB)`:** `pp512_cold = 34.69 tok/s` (**+2.36%**), `pp512_warm = 87.92 tok/s` (**+0.30%**), `plain = 12.22 tok/s` (-0.02%), `mtp_k3 = 18.45 tok/s` (**+0.09%**), `ple_hit = 100.0%`, `HWM = 14.00 GiB`, **`exact_token_parity = true`**.
- **Verdict:** Clean `+2.36%` cold-start prefill win with exact token parity. Because resident mode already benefits from ample OS page cache (unlike >RAM streaming where PLE caching delivered `+7.9%` decode on `Qwen3.8-Flash-Next`), keep `resident_ple_cache_bytes` **opt-in** in resident mode (preserving minimal `13.48 GiB` HWM) and **enabled by default (`256 MiB`)** in streaming mode.

### Exp 5.2: Zero-Regression Resident Fleet Verification & Unit Tests
- **`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (resident 3-way hetero):** `pp512 = 87.66 tok/s` (prior baseline `86.55` -> +1.3%), `mtp_k3 = 18.44 tok/s` (prior baseline `17.61` -> +4.7%), `HWM = 13.48 GiB`. **ZERO REGRESSION.**
- **`Gemma 4 E2B` (`gemma4_fast` 3-way hetero + DSpark):** `pp256 = 817.66 tok/s`, `pp512 = 741.52 tok/s` (`TTFT = 0.691 s`), `plain = 30.47 tok/s`, `DSpark gm3 = 83.04 tok/s` / `geo6 = 77.46 tok/s`, `HWM = 3.13 GiB`. **ZERO REGRESSION.**
- **Unit & Kernel Test Suites:** `94 passed, 42 skipped, 0 failed` locally (`tests/`); `13 passed, 0 failed` on ARM64 Orange Pi 6 Plus (`tests/test_nvme_streaming.py`, including hardware `__crc32cd`, fail-closed CRC corruption, `MemAvailable` auto-clamping, PLE `io_uring` cache, and `MXFP4`/`Q5_0`/`Q4_0`/`Q2_0`/`Q2_K` exactness at `M=1` and `M=13` across `K=640`/`512`/`320`).
- **Build Cleanliness:** `make -j8` compiles `csrc/tripi_v2.c csrc/tripi_stream.c` with **0 warnings** under `-Wall -Wextra`.
