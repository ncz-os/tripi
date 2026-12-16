# TriPi CIX P1 Engine: Quick Start Guide

Step-by-step guide to build, verify, and run **TriPi CIX P1 Engine (100% Pure-C11 + Vulkan SPIR-V)** on **Orange Pi 6 Plus (CIX P1 / CD8180 Sky1)**.

> **Board Safety Rules (Read First):**
> 1. **NEVER** write to Zhouyi NPU devfreq sysfs (`/sys/class/devfreq/*aipu*`): firmware boots the NPU at full `1.2 GHz` automatically, and writing NPU devfreq nodes can hang the SoC.
> 2. **NEVER** `kill -9` (`SIGKILL`) a process using the Mali-G720 GPU (`panvk`/`panthor`): always stop CLI commands and servers gracefully with `Ctrl+C` (`SIGINT`) or `SIGTERM`.

---

## 1. Prerequisites

TriPi has **zero Python runtime or build dependencies**. Plain CPU execution on the 8x Armv9.2 Cortex-A720 cores runs any supported GGUF model out of the box with only `gcc` and `make`. Adding the optional Zhouyi V3 NPU driver, Mali-G720 PanVK Vulkan stack, Linlon VPU, `liburing`, and MongrelDB `v0.70.0` unlocks full 5-complex heterogeneous acceleration.

| Component | Required? | Reference Configuration |
| :--- | :--- | :--- |
| **Board / CPU** | Required | Orange Pi 6 Plus (CIX P1 / Sky1, 8x A720 + 4x A520), 32-64 GB LPDDR5, active fan/heatsink |
| **Toolchain** | Required | `gcc` (Armv9.2 `i8mm`+`dotprod`), `make` |
| **GPU / Vulkan** | Recommended | Mainline `panthor` + Mesa `26.2.7+` `panvk` (`/dev/dri/renderD128`), `libvulkan-dev`, `glslc` |
| **NVMe io_uring** | Recommended | `liburing-dev` (enables `io_uring + O_DIRECT` out-of-core MoE streaming) |
| **Zhouyi V3 NPU Driver** | Optional (NPU offload) | [`visorcraft/sky1-zhouyi-v3-driver`](https://github.com/visorcraft/sky1-zhouyi-v3-driver) zero-copy `aipu.ko` (`/dev/aipu`) on Linux `6.19+` DT (`acpi=off`) |
| **Linlon VPU** | Optional (hardware video) | `/dev/video0` (`amvx` V4L2 M2M) for zero-copy H.264/HEVC to `RGBM` DMA-BUF decode |
| **MongrelDB `v0.70.0`** | Optional (1M+ recall) | `libmongreldb.so` placed under `vendor/mongreldb/` or set via `TRIPI_MONGRELDB_LIB` |

Install OS build dependencies on Orange Pi 6 Plus:

```bash
sudo apt update && sudo apt install -y \
  build-essential gcc make pkg-config \
  libvulkan-dev vulkan-tools glslc liburing-dev
```

For udev rules, `/dev/cpu_dma_latency`, `aipu.ko` installation (`./driver/reload_npu_driver.sh`), and troubleshooting, see [`docs/ORANGEPI6PLUS_SETUP.md`](ORANGEPI6PLUS_SETUP.md).

---

## 2. Build, Test & Peak Clocks

### Build and Test
Run the idempotent Pure-C build script (compiles all SPIR-V shaders, shared C libraries, and standalone binaries, then runs `make test`):

```bash
./scripts/install.sh
```

Or drive `make` directly:

```bash
make clean && make -j8     # Compile all libraries, SPIR-V shaders, and Pure-C binaries (0 warnings)
make test                  # Run the full Pure-C test suite (build/tripi-test)
make strict-test           # Run all 24 board-verified tests with zero skips allowed
make sanitize              # Build and run ASan + UBSan checks on core C parsers/planners
make bench                 # Run the Pure-C 14-model benchmark suite (build/tripi-bench)
```

Useful installer flags:

```bash
./scripts/install.sh --check-only   # Inspect toolchain, devices, and MongrelDB availability
./scripts/install.sh --skip-test    # Build without running make test
./scripts/install.sh --clean        # Clean build/ before rebuilding
```

### Enable Peak Performance Mode
Stock Linux boots with CPU boost off and Panthor GPU clocks down to `72 MHz` between bursts. Unlock peak clocks before benchmarking or serving:

```bash
./scripts/perf_mode.sh on
```

Restore power-saving defaults when finished:

```bash
./scripts/perf_mode.sh off
```

---

## 3. Running Models with `build/tripi-cli`

All GGUF metadata loading, single/multi-shard mmap, BPE/SPM tokenization, chat templating, inference, speculative decoding, and Direct-C `/dev/aipu` NPU replay run inside standalone zero-Python binaries:

```bash
# 1. Inspect GGUF architecture, shards, tensors, and tokenizer (~10-65 ms)
./build/tripi-cli -m /path/to/model.gguf --inspect

# 2. Run single-prompt generation with chat template
./build/tripi-cli -m /path/to/model.gguf --chat \
  -p "What is the capital of Portugal?" -n 128

# 3. Run Qwen4-35B-A3B (2-shard split) with Direct-C /dev/aipu NPU + Q8_0 KV + Hybrid PLD+MTP
./build/tripi-cli \
  -m /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-gsq-rco-npu \
  --kv-type q8_0 --mtp --pld --tmax 8192 \
  -p "Write a concise C binary search function." -n 128

# 4. Run Qwen3.5-35B-A3B with Bounded Q8_0 KV ring + Direct-C NPU + PLD
./build/tripi-cli \
  -m /path/to/Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf \
  --npu-cache /path/to/qwen35-35b-a3b-npu \
  --kv-type q8_0 --kv-window 2048 --kv-sinks 64 --pld --tmax 16384 \
  -p "Explain cache locality on ARMv9 CPUs." -n 128
```

---

## 4. Packing Weights in Pure C

### NVMe Streaming Expert Pack (`.tstream`)
Repack routed MoE experts into 4 KiB (or 2 MiB) aligned contiguous extents with CRC32C checksums using `<256 MiB` RAM:

```bash
./build/tripi-pack-stream /path/to/model.gguf -o /path/to/model_4k.tstream --align 4096
./build/tripi-cli -m /path/to/model.gguf --stream --tstream /path/to/model_4k.tstream \
  --cache-gib 16 --io-backend 0 --prefetch-mode 4 -n 128
```

### Zhouyi V3 NPU Weight Packs & `.tnpu` Bundles
Pack GGUF weights for MoE, Dense-27B, or Gemma 4 in Pure C (`build/tripi-pack-npu`), and synthesize `TNPU0002` / `TNPU0003` replay bundles directly in Pure C (`build/tripi-build-tnpu`):

```bash
# MoE q4m expert pack (e.g. Qwen3.5, Qwen4, MiniCPM5):
./build/tripi-pack-npu -m /path/to/model.gguf -o /path/to/model-npu --mode moe-q4m --split-e 144 --threads 8

# Dense-27B (dense-q4t or dense-tern) + TNPU0002 graph bundle:
./build/tripi-pack-npu -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf -o /path/to/qwen38-npu --mode dense-q4t --ff-npu 9984 --attn-npu 6144
./build/tripi-build-tnpu --mode dense27b --cache /path/to/qwen38-npu

# Gemma 4 E2B (gemma4-q4t, gemma4-rco, or gemma4-q8) + TNPU0003 split graph bundle:
./build/tripi-pack-npu -m /path/to/gemma-4-E2B-it-Q8_0.gguf -o /path/to/gemma4-npu --mode gemma4-q4t --gsq-clip
./build/tripi-build-tnpu --mode gemma4 --cache /path/to/gemma4-npu --split
```

### Offline Cortex-A520 Repository Indexing (`build/tripi-index`)
Pre-index a code repository or document tree into a `MongrelDB v0.70.0` store (with optional HNSW embeddings and Repo-PLD tokenization):

```bash
./build/tripi-index --out ~/.cache/tripi/recall_db --overwrite --embed-dim 128 \
  --model /path/to/model.gguf /path/to/repo
```

---

## 5. Serving Over HTTP/1.1 + SSE with `build/tripi-server`

Start the standalone Pure-C OpenAI-compatible HTTP/1.1 + SSE server with optional Bearer auth, Direct-C NPU offload, Hybrid PLD+MTP speculation, and Cortex-A520 `MongrelDB v0.70.0` recall:

```bash
./build/tripi-server \
  -m /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --npu-cache /path/to/qwen4-gsq-rco-npu \
  --kv-type q8_0 --mtp --pld --tmax 8192 \
  --recall-dir ~/.cache/tripi/recall_db \
  --host 127.0.0.1 --port 8000
```

Smoke-test the running server:

```bash
curl -s http://127.0.0.1:8000/health

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{"role": "user", "content": "What is the capital of Portugal?"}],
    "max_tokens": 64,
    "temperature": 0.0,
    "stream": false
  }'

# Ingest and query local Cortex-A520 MongrelDB recall:
curl -s http://127.0.0.1:8000/v1/recall/ingest \
  -H "Content-Type: application/json" \
  -d '{"doc_id":"notes.md","text":"Zhouyi V3 uses SMMU ping-pong slots for zero-copy MoE prefill."}'

curl -s http://127.0.0.1:8000/v1/recall/query \
  -H "Content-Type: application/json" \
  -d '{"query":"How does Zhouyi V3 handle MoE prefill?","top_k":4}'
```

Stop any running server gracefully with **`Ctrl+C`** (`SIGINT`) or `kill -TERM <pid>`, and **never `kill -9`**.

---

## 6. Environment Variables

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `TRIPI_MODELS_DIR` | `~/ai_models` | Root directory for GGUFs and NPU caches (used by `tripi-test` and `tripi-bench`) |
| `TRIPI_MONGRELDB_LIB` | `vendor/mongreldb/libmongreldb.so` | Path to `libmongreldb.so` (`MongrelDB v0.70.0`) for Cortex-A520 recall |
