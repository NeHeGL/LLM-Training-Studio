# Changelog

### 2026-12-31 — v2.0.0: Linux support, predictable exports, llama.cpp and package restore

See [What's New](README.md) in the README.

### 2026-12-08 — v1.3.2: llama.cpp tools work without the VC++ Redistributable

- **The llama.cpp tools (GGUF export, quality calibration, chat tester) now run on PCs that never installed the Visual C++ Redistributable.** They need Microsoft's C++ runtime, which nothing provided before: on such PCs GGUF export failed and the GPU build was silently thrown away for the slower CPU build. The download now carries the runtime DLLs and the app keeps a copy next to the tools, including tools installed by an older version. A source checkout installs the VC++ Redistributable instead when Windows does not have it.

### 2026-11-04 — v1.2.3: README install example updated for CUDA 13

- **README**: the manual PyTorch install example now uses the `cu130` build (drivers on CUDA 13.0 or newer), with a note to use `cu128` for CUDA 12.8-12.9 drivers and `cu126` for older drivers and GTX 10xx/Titan V cards. No code changes.

### 2026-11-04 — v1.2.2: Updater picks the right PyTorch build

- **Fixed the in-app updater choosing the wrong PyTorch build.** The Package Manager read the GPU's compute capability (for example 8.9 on an RTX 4090, 12.0 on an RTX 5090) as if it were a CUDA version, so it could select the long-gone `cu118` or `cu124` builds. It now uses the CUDA version your NVIDIA driver supports, plus the card generation, with the same rules as the installer: `cu130` for drivers on CUDA 13.0 or newer, `cu128` for 12.8 and newer, and `cu126` for older drivers and for GTX 10xx/Titan V cards.
- The PyTorch index list in the updater now offers `cu130`, `cu128` and `cu126` only (`cu124`, `cu121` and `cu118` are no longer published).
- Verified with CUDA 13.5 drivers: nothing else needed changing.

### 2026-10-31 — v1.2.1: GPU kernel cache kept with the project

- **No repeat of the first-load pause on RTX 50-series cards.** On the CUDA 12.4 llama.cpp build, Blackwell kernels are compiled by the NVIDIA driver the first time a model loads (about 20 s on an RTX 5090). The driver normally caches the result, so it happens once and not again after a reboot. But on machines that reset the user profile or disk on restart (rented or cloud GPU instances, some managed PCs) that cache is lost and the pause came back every time. The chat tester and the imatrix export step now keep the cache in `tools/llama-cuda/.cuda-cache` (size cap raised to 4 GB), so it survives restarts as long as the project folder does. Measured on an RTX 5090: 16 s on the first load, 0.5 s on the next. Your own `CUDA_CACHE_PATH` / `CUDA_CACHE_MAXSIZE` settings are respected.
- **If you still see it every time:** the cache is turned off (`CUDA_CACHE_DISABLE=1`), or the project folder itself is wiped on restart. A driver that reports CUDA 13.4 or newer avoids the compile entirely, because the installer then picks the 13.4 build with native Blackwell kernels.

### 2026-10-29 — v1.2.0: Modern Training Pipeline, Verified Ungated Catalog, Pre-flight Checks, GPU-Accelerated llama.cpp

- **Answer-only loss**: the model is trained on its replies, not the system prompt/question.
- **Native chat templates** end to end: training, the exported GGUF and the Ollama Modelfile all use the base model's own template (ChatML, Phi, Gemma 4 mapped for Ollama). Qwen3-style thinking is disabled consistently.
- **Verified, ungated catalog**: `tools/verify_catalog.py` checks every model against the Hugging Face API (existence, gating, license). Removed the nonexistent Qwen3-72B and outdated models; added Qwen3.5 0.8B/2B, Qwen3.6-27B, Phi-4-mini, OLMo-3-7B, Ministral-3-8B and Gemma 4 (experimental).
- **Custom models and Hugging Face token** (optional, under Model Settings > Advanced), with plain-language errors for gated or missing models.
- **LoRA layer detection** from the loaded model; optional rsLoRA, DoRA and NEFTune.
- **Checks before anything starts** (training and export): free GPU memory (including memory held by other programs), model size against memory and RAM, free disk space for downloads and exports, a basic GPU test, and a clear refusal when there is no usable NVIDIA GPU. Each refusal explains what to do. A refused or failed "Reset + Train" no longer deletes your existing trained adapter (the old adapter is only removed once the checks pass). Export no longer assumes a 7B model when deciding whether the merge fits on the GPU.
- **Automatic training schedule**: epochs and effective batch are chosen from the dataset size (3-10 epochs). With the old fixed 3 epochs / batch 8, a 45-pair dataset got only 18 optimizer steps and the model reproduced none of the trained answers; about 270 steps reproduced most of them. Type a number in Epochs to override.
- **GPU-accelerated llama.cpp** (optional, about 600 MB, installed by `install.bat` on supported NVIDIA cards): the chat tester is about 3x faster and imatrix calibration runs on the GPU. Both fall back to the small CPU build automatically if the GPU build can't start. Skip it with `LLM_SKIP_CUDA_LLAMA=1`. The installer picks CUDA 13.4 (RTX 20xx and newer, driver CUDA 13.4+) or CUDA 12.4 (older cards, and drivers 12.4-13.3). Blackwell cards on the 12.4 build compile their kernels once on first load (about 20 s, then cached; measured on an RTX 5090: 763 vs 777 tok/s).
- **Chat tester** now runs the exported GGUF with llama.cpp's `llama-server` (downloaded by the installer) using the chat template stored in the file. The old `llama-cpp-python` route could not install on current Python/CUDA versions and failed after a long wait.
- **VRAM-aware batch size** scales from 8 GB cards to 96 GB.
- **New export types**: `q5_k_m`, `q6_k`, and an imatrix "better quality" option for 4/5/6-bit files.
- **Export fixes for transformers 5**: restored `tokenizer_class` and `config.json`, patched converter config loading, and native-architecture loading instead of repository code.
- **Docs**: four new guides in `docs/` (training data, choosing a model and settings, using your model, troubleshooting).
- **Installer**: picks the PyTorch build from your card and driver (RTX 20xx-50xx get CUDA 13.0 or 12.8; GTX 10xx/Titan V get PyTorch 2.14 with CUDA 12.6), reads the newer `nvidia-smi` output, and runs a real GPU check after installing. Dependency versions updated and capped.

### 2026-08-12 — v1.1.0: iq4_xs + Importance-Matrix Quantization, Real VRAM-Aware Auto Export, Model Catalog Refresh

**Files:** `train/generate_llm.py`, `train/server.py`, `train/studio.html`, `install.bat`, `README.md`

**New GGUF export options:**

1. **`iq4_xs` quant type** — smaller than `q4_k_m` (~3.6 GB vs ~4 GB). Automatically calibrated with an importance matrix generated by `llama-imatrix` (installed alongside `llama-quantize` by `install.bat`) against the model's own training dataset, closing most of the quality gap I-quants normally lose without calibration. A standalone `--imatrix` flag also lets other types (e.g. `q4_k_m`) opt into calibration.
2. **`--gguf-type auto` now does real VRAM detection** instead of silently mapping to `q4_k_m`. It inspects the exporting machine's GPU (via the same `torch.cuda.get_device_properties()` used elsewhere in the Studio) and picks q8_0 (24+ GB), q4_k_m (12+ GB), or iq4_xs (below that) — meant for testing locally on the same GPU, not for a file you intend to share. The plain default (no flag at all) is unchanged: always `q4_k_m`, since that's the right choice when the hardware it'll run on is unknown.
3. **Studio UI updated to match** — the export panel's Format dropdown gained an `iq4_xs` option, the size/time estimate and two/three-step warning banners now reflect real detected VRAM instead of a hardcoded `auto → q4_k_m` assumption, and the generate-console phase tracker shows the new importance-matrix step when it runs.

**Fixes:**

1. **`install.bat` pointed at renamed files** — its final success message still referenced `launch_web.bat`/`launch_app.bat`, which were renamed to `start_web.bat`/`start_app.bat` in a previous release. Fixed.
2. **README overstated GGUF auto-selection** — it previously claimed `generate_llm.py` "auto-selects best GGUF type for your GPU" by default; the code actually always defaulted to `q4_k_m` regardless of VRAM. Docs now describe the real (fixed) default and the new explicit `auto` opt-in separately, instead of conflating the two.
3. **Base Model Catalog was missing an entry** — `Qwen/Qwen3-72B` was already in the Studio's live catalog (`train/server.py`) but never made it into this README table.

**Model catalog additions** (`train/server.py`): `HuggingFaceTB/SmolLM3-3B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B`, and `Qwen/Qwen3.5-27B` — all Apache 2.0, no gating, native `transformers` support (verified before adding — `microsoft/Phi-4-mini-instruct` was considered and rejected because it requires `trust_remote_code=True`, the same fragility that already excludes Phi-3-mini-4k-instruct from this catalog).

---

### 2026-06-10 — v1.0.1: Expanded Model Catalog, Silent BAT Launch Fix, CUDA Check Fix

**Files:** `train/server.py`, `launch_web.bat`, `launch_app.bat`

**New Models Added:**

Ten new models added to the catalog (all Apache 2.0 or MIT — no gating, no token required):

| New Model                           | Size  | Notes                                                      |
|-------------------------------------|-------|------------------------------------------------------------|
| `HuggingFaceTB/SmolLM2-360M`        | 360M  | Smallest practical model — rapid testing / tiny VRAM       |
| `Qwen/Qwen3-0.6B`                   | 0.6B  | Qwen3 generation — hybrid thinking mode                    |
| `Qwen/Qwen3-1.7B`                   | 1.7B  | Stronger than Qwen2.5-1.5B                                 |
| `microsoft/Phi-3.5-mini-instruct`   | 3.8B  | 128K context, outperforms many 7B models                   |
| `Qwen/Qwen3-4B`                     | 4B    | Outperforms many older 7B models                           |
| `Qwen/Qwen3-8B`                     | 8B    | Latest Qwen — strong reasoning & instruction following     |
| `allenai/OLMo-2-1124-7B`            | 7B    | Fully open (data + code + weights), great for research     |
| `mistralai/Mistral-7B-v0.3`         | 7B    | Improved tokenizer over v0.1                               |
| `allenai/OLMo-2-1124-13B`           | 13B   | Fully open mid-size model                                  |
| `Qwen/Qwen3-14B`                    | 14B   | Latest Qwen — reasoning, coding, multilingual              |
| `Qwen/Qwen3-32B`                    | 32B   | Top open-source quality, latest Qwen generation            |

**Fixes:**

1. **BAT silent-close fixed** — `launch_web.bat` and `launch_app.bat` now detect if the server is already running on port 5001 (via a socket connect test). If it is, the browser opens immediately and the window exits silently — no console flicker. If the server is not running, the window re-launches itself minimized so it sits in the background rather than taking focus on the desktop.

2. **Torch CUDA outdated false-positive fixed** — The Package Manager's CUDA version check in `server.py` was incorrectly flagging PyTorch as outdated on machines with CUDA 12.8 when the installed wheel was already built for `cu128`. The detection logic now correctly maps the installed wheel's index URL to the running CUDA version before comparing, eliminating the false "PyTorch is outdated" warning.

---

### 2026-05-13 — No Console Flashes, LoRA Folder Fix, Embedded Restart Fix

**Files:** `train/server.py`, `train/generate_llm.py`, `train/train.py`, `train/studio.html`

**Fixes:**

1. **Console/window flashes eliminated** — All `subprocess.run()` and `subprocess.Popen()` calls (26 total across the three Python files) now include `creationflags=subprocess.CREATE_NO_WINDOW` on Windows. This prevents Windows from briefly showing a black console window each time a subprocess is spawned. The flashes were most noticeable when training completed (powercfg sleep-restore calls, wmic/taskkill cleanup) and during export (ollama registration, pip install, llama-quantize, GGUF converter).

2. **LoRA folder deletion bug fixed** — The "Fresh Start" (Reset) button in `server.py` was calling `shutil.rmtree(_lora_base_dir)` — wiping the **entire** `models/<ModelName>/lora/` parent directory and destroying all LoRA subdirs for all base models in one shot. Now it surgically removes only checkpoint files (`checkpoint-N/` subdirs) and adapter files from the specific subdir matching the current model name + base model (using the same `{modelname}-{size}-{family}` naming formula as `train.py`). Other subdirs (e.g. a 14B adapter alongside a 7B adapter) are preserved.

3. **Restart works correctly in desktop/embedded mode** — When `launch_app.bat` is used, Flask runs as a daemon thread inside the PyQt6 process. Previously, clicking "Restart Server" after a package upgrade would spawn a new `launch_app.py` process (second desktop window) and then call `sys.exit(0)` — killing the original window. Now `server.py` detects embedded mode (`__name__ != '__main__'`) and returns `{restarting: true, embedded: true}` without spawning or exiting. The UI (`studio.html`) was updated to check for `embedded: true` and reload the page immediately (500 ms) rather than waiting 4 seconds for a new server process.

---

### 2026-05-12 — GGUF Metadata Patch: Fix [WinError 5] Access Denied on Windows

**File:** `train/generate_llm.py` → `_patch_gguf_metadata()`

**Problem:** After GGUF quantization, the metadata patcher (`_patch_gguf_metadata`) would fail on Windows with:

```
⚠ GGUF metadata patch skipped: [WinError 5] Access is denied:
  '...model.gguf.patching_tmp' -> '...model.gguf'
```

**Root cause:** `GGUFReader` (from the `gguf` Python package) memory-maps the GGUF file via `numpy.memmap` stored in `reader.data`. The class has **no `close()` method** — the previous `hasattr(reader, "close")` guard was silently doing nothing. On Windows, the OS keeps the underlying file handle open as long as any Python reference to the memmap exists, so `os.replace(tmp, original)` always failed with "Access is denied" because the original GGUF file remained locked.

**Fix:** Three-layer defence:
1. `reader.data._mmap.close()` — close the raw mmap handle that numpy exposes internally
2. `del reader.data` + `del reader` — drop all Python references to the memmap
3. `gc.collect()` — force CPython to finalize the mmap handle immediately

Plus a retry fallback: if `os.replace()` still fails (e.g. race condition), explicitly `os.remove()` the original then `os.rename()` the temp file, retrying up to 5 times with 0.5 s sleeps.

**Result:** GGUF metadata is now reliably patched on Windows. The model name, author, description, and system-prompt-aware chat template are baked directly into the `.gguf` file — making it fully self-contained for LM Studio and llama.cpp without requiring a Modelfile.
