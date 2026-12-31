# LLM Training Studio

**Runs on Windows and Linux** (needs an NVIDIA card). The release download is for Windows; on Linux, run from the source (tried on Ubuntu).

## Easy setup (from the source code)

Download the source (**Code**, then **Download ZIP**) and unzip it. Then:

- **Windows:** double-click `setup.bat`.
- **Linux:** run `sh setup.sh`.

A small window offers **Start app**, **Start web**, **Build single program**, **Add shortcuts** and **Install / repair**. It installs what is needed, and asks before installing Python or other tools.

**Teach an AI your own stuff, on your own PC.** No cloud, no accounts, no command line needed.

Write down questions and answers about anything: your game world, your products, your family trivia, a personality you want. Click four buttons. Get a private model that answers the way you taught it, and chat with it in Ollama or LM Studio.

- **Download and go.** Models download automatically the first time you train. Nothing to sign up for.
- **Fits your GPU.** From an 8 GB card up to 96 GB, the Studio picks safe settings for you.
- **One-file result.** Export a single `.gguf` you can share or run anywhere.
- **See what's happening.** Live progress, a GPU monitor and a built-in chat tester.

**How it works**

1. **Add** your Q&A pairs (or drop in text files).
2. **Build** the dataset.
3. **Train** - watch it learn.
4. **Export** the model and chat with it.

<p align="center">
  <a href="app_image.jpg">
    <img src="app_image.jpg" alt="LLM Training Studio" width="100%">
  </a>
</p>

**[Quick start](#quick-start)** | **[Model catalog](#base-model-catalog)** | **[Changelog](CHANGELOG.md)**

**Guides:** [Writing good training data](docs/writing-good-training-data.md) | [Choosing a model and settings](docs/choosing-a-model-and-settings.md) | [Using your model in Ollama & LM Studio](docs/using-your-model.md) | [Troubleshooting](docs/troubleshooting.md)

> **No Hugging Face account needed.** Every model in the catalog is openly licensed (Apache 2.0, MIT or Qwen license) and downloads on its own. Want a gated model like Llama? You can add one yourself - see [the catalog notes](#base-model-catalog).

*2026 Jeff Molofee (NeHe) - NeHe Productions*

---

## Download (Windows)

Download `LLM-Training-Studio-vX.Y.Z-windows-x64.zip` from the latest [Release](../../releases). It holds `LLM-Training-Studio.exe`, this README, `LICENSE` and `app_image.jpg`. Put the .exe in the folder (or on the drive) where you want the app, its models and downloads to live, and run it: it creates an `LLM Training Studio` folder beside itself, sets up Python (no separate Python install needed), runs `install.bat` the first time (PyTorch for your GPU, the packages and the llama.cpp tools, several GB), then starts the app. Later runs start the app straight away.

## Linux

Both Windows and Linux build files are included, but only Windows has been tested thoroughly. On Linux (tried on Ubuntu) installing, training and exporting work (tried with a small model). The release download is for Windows.

Clone the repository, then:

```bash
sh start_web.sh      # installs on the first run, then opens the studio in your browser
sh start_app.sh      # the same in a desktop window
```

It needs Python 3.10+ with venv (Debian/Ubuntu: `sudo apt install python3-venv`) and, for training at a usable speed, an NVIDIA driver. `sh build_linux.sh` builds a single-file program in `dist/` (needs [uv](https://docs.astral.sh/uv/)).

On Ubuntu, Debian and Mint the Linux scripts install the system packages they need (`sudo` asks for your password).

## Building from source

Run **`build_windows.bat`** (double-click it, or run it from a command prompt in this folder). It needs git and [uv](https://docs.astral.sh/uv/), and builds `dist\LLM-Training-Studio.exe`.

Releases are made the same way: the GitHub **Release** workflow (`.github/workflows/release.yml`, run from the Actions tab with a version such as `v1.2.3`) runs `build_windows.bat`, then publishes `LLM-Training-Studio-vX.Y.Z-windows-x64.zip` holding the program, `README.md`, `LICENSE` and `app_image.jpg`.

## Quick Start

1. **Download** the source — click **Code → Download ZIP** on GitHub (or clone the repo)
2. **Extract** the ZIP anywhere on your machine
3. **Launch:** double-click `start_web.bat` (browser) **or** `start_app.bat` (desktop window)

If `.venv` isn't set up yet, `start_web.bat`/`start_app.bat` automatically trigger `install.bat` first, which detects your CUDA version and installs all dependencies. You can also run `install.bat` directly ahead of time if you just want dependencies installed without launching the app.

Opens the Training Studio at **http://localhost:5001**

---

## Installation

Run `install.bat` once. It will:

1. Detect your CUDA version via `nvidia-smi` and install the matching PyTorch build
2. Install all Python dependencies from `requirements.txt`
3. Download llama.cpp's tools into `tools/llama/` (required for GGUF export), plus a GPU-accelerated build (about 600 MB, one time) into `tools/llama-cuda/` when your card and driver support it. It makes the chat tester about 3x faster and speeds up the *Better quality* export option. Skip it with `set LLM_SKIP_CUDA_LLAMA=1` before running `install.bat`; everything still works without it

> **GPU required:** an NVIDIA graphics card is required for practical training (RTX 20-series or newer
> recommended; GTX 10-series and Titan V also work, with an older PyTorch that `install.bat` picks for you).
> CPU-only mode is technically possible but 50–100× slower and not recommended.
> `bitsandbytes` (4-bit QLoRA) requires CUDA — it will not work without an NVIDIA GPU.
>
> **VRAM guide** (4-bit training; see [Choosing a model and settings](docs/choosing-a-model-and-settings.md)):
> | VRAM      | Comfortable model                          | Notes                                        |
> |-----------|--------------------------------------------|----------------------------------------------|
> | 8 GB      | up to ~4B (Qwen3 4B, Phi-4-mini)           | 7–8B possible with `--low-mem`               |
> | 12 GB     | up to ~8B (Qwen3 8B, OLMo 3 7B)            | 4-bit QLoRA                                  |
> | 16 GB     | 8–9B                                       | 14B possible                                 |
> | 24 GB     | 14B                                        | 27B possible; full BF16 up to ~8B            |
> | 32 GB     | up to ~13B full precision, 14–32B in 4-bit |                                              |
> | 48 GB+    | 32B and up                                 | 80–96 GB: 70B-class in 4-bit                 |

---

## Step-by-Step Workflow (UI)

### Step 1 — Add Training Data

Use the Training Studio to manage your Q&A pairs, or add files directly to `models/<ModelName>/knowledge/`.

The Studio lets you:
- **Browse / Add / Edit / Delete** Q&A pairs (saved to `models/<ModelName>/knowledge/manual/manual_entries.txt`)
- **Import Knowledge** — scans all `.txt` files in the model's `knowledge/` folder and shows pair counts
- **Build Dataset** — reads all training data files, clears any stale dataset files, and writes fresh JSONL training files
- **Run Training** — fine-tunes the LoRA adapter with live streaming progress
- **Generate Model** — merges LoRA into a full GGUF model (auto-registers with Ollama if installed)
- **Start Chat** — launches the chat test server at http://localhost:5000

---

### Step 2 — Build Dataset

Click **Build Dataset** in the Studio.

This reads all `models/<ModelName>/knowledge/` files, clears any stale `.jsonl` files from a previous build, runs sanity checks (duplicates, empty pairs, sequence length), and writes:
- `models/<ModelName>/dataset/train_chatml.jsonl`
- `models/<ModelName>/dataset/train_alpaca.jsonl`

Each model writes to its own subdirectory so switching between models in the Studio never mixes dataset files from different models.

---

### Step 3 — Train

Click **Run Training** in the Studio, or run directly:

```
python train/train.py
```

Output goes to `models/<ModelName>/lora/<ModelName>-<size>-<family>/`.  
Training time depends on your dataset, model and GPU: a few minutes for a small dataset on a recent card, up to hours for large ones.

**Useful flags:**

| Flag            | Effect                                                        |
|-----------------|---------------------------------------------------------------|
| `--epochs 5`    | Training passes (default: automatic, 3-10 chosen from your dataset size) |
| `--allow-cpu`   | Train on the CPU when no NVIDIA GPU is found (50-100x slower; refused by default) |
| `--batch 4`     | Larger batch (watch VRAM)                                     |
| `--no-4bit`     | Full FP16/BF16 — needs more VRAM                              |
| `--grad-ckpt`   | Save ~3 GB VRAM at ~40% slower speed                          |
| `--low-mem`     | Aggressive RAM saving (batch=1, seq=1024, grad-ckpt ON)       |
| `--fresh`       | Wipe LoRA adapter + checkpoints and start from scratch        |
| `--resume path` | Resume from a specific checkpoint                             |

The script auto-detects your GPU and scales batch size, sequence length, and gradient checkpointing accordingly. It also prevents Windows from sleeping during training.

**How training works (applied automatically):**
- **Loss on answers only** - the model is scored on its replies, not on your system prompt or the question, so it learns *what to say* instead of parroting prompts.
- **The model's own chat template** - every example is formatted exactly the way the base model was built to be prompted (Qwen, Gemma, Phi, Mistral, ...), and the exported model is prompted the same way. Thinking is switched off for models that have a thinking mode.
- **Right LoRA layers for each model** - detected from the loaded model (including models with fused layers and vision-capable models, where only the text part is trained).
- Learning rate `2e-4` with a cosine schedule and 10% warmup.
- Small model auto-scaling - for models up to 1.5B, LoRA rank is raised to r=32/alpha=64/dropout=0.1.
- Optional (Training Settings > Advanced): **rsLoRA**, **DoRA**, **NEFTune**, and a **5% validation split**. The validation split is off by default: it trains on 95% of your data, so about 5% of your facts would never be learned.

**Checkpoint behaviour:**
- Checkpoints (`checkpoint-N/` subdirs) are kept on disk after training completes — they are only removed when you press **Reset + Train** (or pass `--fresh`).
- If training is interrupted mid-run (crash, reboot), pressing **Train** again automatically resumes from the latest checkpoint. No data is lost.
- After training completes, the Studio shows a green check on Step 2. The completion signal is `adapter_config.json` at the root of the LoRA subdir — not the presence of checkpoints. Partial/interrupted runs (which only have `checkpoint-N/` subdirs, no root-level adapter) show Step 2 as incomplete until training finishes.
- Pressing **Train** again after completion will find the existing checkpoints and resume, adding more training on top of the existing adapter (extra epochs).
- If you click **Reset + Train** in the Studio (or pass `--fresh`), the **entire LoRA subdir is wiped** (adapter + all checkpoints) before training starts — use this when you want to start completely fresh.
- Each model uses a separate LoRA subdir keyed by `{ModelName}-{size}-{family}` (e.g. `popai-7.6b-qwen2.5`). Switching models or base LLMs automatically uses a different subdir — checkpoints from another model are never touched.

---

### Step 4 — Generate Model

Click **Generate Model** in the Studio, or run:

```
python train/generate_llm.py
```

Merges the LoRA adapter into the full base model and exports a `.gguf` file to `models/<ModelName>/`.  
If Ollama is installed and running, the model is automatically registered.

**GGUF types** (select in Studio or via `--gguf-type`):

| Type     | Size    | Notes                                                                                                                      |
|----------|---------|-----------------------------------------------------------------------------------------------------------------------------|
| `q4_k_m` | ~4 GB   | **Default.** Best quality/size balance. Runs on any hardware. Requires `llama-quantize`.                                   |
| `q5_k_m` | ~5 GB   | A step up: very close to the original model. Same two-step export as q4_k_m.                                               |
| `q6_k`   | ~6 GB   | Practically indistinguishable from the original; between q5_k_m and q8_0.                                                  |
| `iq4_xs` | ~3.6 GB | Smaller than q4_k_m. Calibrated against this model's own training data (`llama-imatrix`) to close most of the quality gap. |
| `q8_0`   | ~8 GB   | Near-lossless. Single-step, no extra tools.                                                                                |
| `f16`    | ~14 GB  | Lossless full precision. Needs 16+ GB VRAM to load for inference.                                                          |
| `q4_0`   | ~4 GB   | Fastest inference, lowest quality.                                                                                         |
| `auto`   | varies  | Picks q8_0/q4_k_m/iq4_xs based on **this machine's** detected VRAM — for local testing, not for sharing the file.          |

**Better quality (slower export)** - tick this box next to *Format* (or pass `--imatrix`) to calibrate the 4/5/6-bit files on your own training data, the same trick `iq4_xs` always uses. Same file size, a little more accuracy.

After export, the SafeTensors intermediate files used to build the GGUF are deleted to reclaim ~15 GB of disk space. Existing `.gguf` files for other quant types are never touched — exporting `q4_k_m` won't delete your existing `q8_0`. Pass `--keep-safetensors` to retain the SafeTensors files (needed for `chat_test/server.py` HuggingFace mode).

The LoRA adapter in `models/<ModelName>/lora/` is kept permanently — it's the record that training completed and is needed if you re-export to a different quant type later.

---

### Step 5 — Test / Chat

Click **Start Chat** in the Studio, or run:

```
python chat_test/server.py
```

Opens at **http://localhost:5000** — full chat UI to test the exported model.

The chat server automatically detects the best available format:
1. **GGUF** (`.gguf` file via llama.cpp's `llama-server`, installed by `install.bat`) — preferred, no Ollama needed
2. **SafeTensors** directory (via HuggingFace `transformers`) — requires more VRAM/RAM

---

## Adding Knowledge / Training Data

> New to this? Read **[Writing good training data](docs/writing-good-training-data.md)** - how many pairs you need, how to phrase them, and what fine-tuning can and can't do.

Training data lives in `models/<ModelName>/knowledge/`. Add files in Q:/A: text format:

```
models/
    MyModel/
        knowledge/
            manual/
                manual_entries.txt   ← Q/A pairs added via the Studio
            my_topic.txt             ← your own knowledge files (any subfolder)
            subfolder/
                more_data.txt
```

Format your files like this:

```
Q: Your question here?
A: The answer here.

Q: Another question?
A: Another answer.
```

Both single-line and multi-line answers are supported. Pairs can be separated by blank lines or run back-to-back with no gap.

---

## Base Model Catalog

All models are fully open — no HuggingFace account, no token, no gating. They download automatically on first training run.

| Model | Size | Actual | License | Min VRAM (4-bit) | Notes |
|---|---|---|---|---|---|
| `HuggingFaceTB/SmolLM2-360M` | 360M | 0.36B | Apache 2.0 | 1 GB | Smallest practical model for tiny VRAM or rapid testing. |
| `Qwen/Qwen2.5-0.5B` | 0.5B | 0.49B | Apache 2.0 | 1 GB | smallest Qwen, only for very limited VRAM. Limited knowledge. |
| `Qwen/Qwen3-0.6B` | 0.6B | 0.75B | Apache 2.0 | 1 GB | Newer architecture than Qwen2.5, hybrid thinking mode. |
| `Qwen/Qwen3.5-0.8B` | 0.8B | 0.87B | Apache 2.0 | 1 GB | Newest-generation tiny model. |
| `Qwen/Qwen2.5-1.5B` | 1.5B | 1.54B | Apache 2.0 | 2 GB | slightly more capable than average 1B models. |
| `Qwen/Qwen3-1.7B` | 1.7B | 2.03B | Apache 2.0 | 2 GB | Stronger than Qwen2.5-1.5B with hybrid thinking. |
| `HuggingFaceTB/SmolLM2-1.7B` | 1.7B | 1.71B | Apache 2.0 | 2 GB | Efficient and capable for its size. |
| `Qwen/Qwen3.5-2B` | 2B | 2.27B | Apache 2.0 | 2 GB | Strong for 4–6 GB cards. |
| `Qwen/Qwen2.5-3B` | 3B | 3.09B | Qwen | 3 GB | good balance of size and capability for fine-tuning. |
| `HuggingFaceTB/SmolLM3-3B` | 3B | 3.08B | Apache 2.0 | 3 GB | Fully open data + training recipe; long-context reasoner, punches above its weight. |
| `microsoft/Phi-3.5-mini-instruct` | 3.8B | 3.82B | MIT | 3 GB | 128K context, outperforms many 7B models. Great for fine-tuning. |
| `microsoft/Phi-4-mini-instruct` | 3.8B | 3.84B | MIT | 3 GB | Strong reasoning for 3.8B; successor to Phi-3.5-mini. |
| `Qwen/Qwen3-4B` | 4B | 4.02B | Apache 2.0 | 3 GB | Excellent quality at 4B; outperforms many older 7B models. |
| `Qwen/Qwen3.5-4B` | 4B | 4.66B | Apache 2.0 | 3 GB | Newer generation than Qwen3-4B. |
| `google/gemma-4-E2B-it` | E2B 🧪 | 5.12B | Apache 2.0 | 4 GB | (unlike Gemma 3). Experimental: multimodal architecture. |
| `Qwen/Qwen2.5-7B` | 7B | 7.62B | Apache 2.0 | 5 GB | recommended for 8–16 GB VRAM. Excellent quality with 4-bit QLoRA. |
| `allenai/OLMo-2-1124-7B` | 7B | 7.3B | Apache 2.0 | 5 GB | , fully open (data + code). Allen AI. Excellent for research fine-tuning. |
| `mistralai/Mistral-7B-v0.3` | 7B | 7.25B | Apache 2.0 | 5 GB | Improved tokenizer over v0.1. Fast inference, strong instruction following. |
| `allenai/Olmo-3-7B-Instruct` | 7B | 7.3B | Apache 2.0 | 5 GB | , fully open (data + code). Successor to OLMo 2. |
| `Qwen/Qwen3-8B` | 8B | 8.19B | Apache 2.0 | 5 GB | Latest Qwen generation; strong reasoning and instruction following. |
| `google/gemma-4-E4B-it` | E4B 🧪 | 8.0B | Apache 2.0 | 5 GB | Experimental: multimodal architecture. |
| `mistralai/Ministral-3-8B-Instruct-2512` | 8B 🧪 | 8.92B | Apache 2.0 | 6 GB | Experimental: multimodal architecture. |
| `Qwen/Qwen3.5-9B` | 9B | 9.65B | Apache 2.0 | 6 GB | Newer generation; fills the gap between 8B and 13B nicely. |
| `google/gemma-4-12B-it` | 12B 🧪 | 11.96B | Apache 2.0 | 8 GB | Experimental: multimodal architecture. |
| `allenai/OLMo-2-1124-13B` | 13B | 13.72B | Apache 2.0 | 8 GB | , fully open. Allen AI. Strong mid-size model for fine-tuning. |
| `Qwen/Qwen2.5-14B` | 14B | 14.77B | Apache 2.0 | 9 GB | excellent for 24 GB cards. Significantly better than 7B. |
| `Qwen/Qwen3-14B` | 14B | 14.77B | Apache 2.0 | 9 GB | Latest generation; strong reasoning, coding, and multilingual. |
| `Qwen/Qwen3.5-27B` | 27B | 27.78B | Apache 2.0 | 17 GB | Dense model; strong step up from 14B for 24+ GB cards, below the 32B tier. |
| `Qwen/Qwen3.6-27B` | 27B | 27.78B | Apache 2.0 | 17 GB | Newest dense Qwen; for 24+ GB cards. |
| `google/gemma-4-31B-it` | 31B 🧪 | 31.27B | Apache 2.0 | 20 GB | Experimental; for 24+ GB cards. |
| `Qwen/Qwen2.5-32B` | 32B | 32.76B | Apache 2.0 | 20 GB | near GPT-4 quality. Needs 24+ GB for 4-bit. |
| `Qwen/Qwen3-32B` | 32B | 32.76B | Apache 2.0 | 20 GB | Top open-source quality at 32B. Needs 24+ GB for 4-bit. |
| `Qwen/Qwen2.5-72B` | 72B | 72.71B | Qwen | 42 GB | top open-source quality. Multi-GPU or cloud only. |

> **ℹ️ Model sizes are calculated from actual tensor counts, not vendor marketing.**
> The Studio reads the safetensors header of each model and counts every float parameter directly —
> no formulas, no approximations. This means the size shown in the Studio UI reflects the real parameter count.
>
> Some models are marketed under a rounded name that doesn't match their actual weight count:
> - **Qwen2.5-7B** — advertised as 7B, actual count is **7.6B** (7,615,616,512 parameters, confirmed on HuggingFace)
> - **Phi-2** — advertised as 2.7B, actual count is **2.8B**
> - **Qwen2.5-3B** — advertised as 3B, actual count is **3.1B**
>
> For models that haven't been downloaded yet, the Studio fetches only the
> `model.safetensors.index.json` file (~50 KB) from HuggingFace to read the total stored byte count —
> the full model weights are never downloaded just to calculate size.

> **Why are some popular models (Llama, Gemma 3) not in the catalog?**  
> They are *gated*: Hugging Face makes you log in and accept a license before downloading. The catalog is
> deliberately limited to models that download and run immediately. Every entry is checked against the Hugging Face API
> (`python tools/verify_catalog.py`) for existence, gating, and license. Gemma 4 (Apache 2.0) *is* ungated and
> is included, marked 🧪 experimental because it is a newer multimodal architecture.
>
> **Need a gated or custom model?** In the Studio open *Model Settings → Advanced*:
> - type any Hugging Face model ID **or a local model folder** and click *Use custom model* (the Studio tells you
>   plainly if the model is gated or missing), and
> - optionally paste a Hugging Face token. It is stored locally in `.hf_token` (git-ignored) and used only for downloads.
>
> You still have to accept the model's license on huggingface.co once. Catalog models never need any of this.

---

## Multi-Model Support

The Studio supports multiple independent models in one project:

- **Add Model** — creates a new model config and `models/<ModelName>/knowledge/` folder
- **Switch Model** — changes the active model; all Studio actions apply to it
- **Delete Model** — removes the model config and its entire `models/<ModelName>/` folder
- Each model has its own base model, system prompt, and training settings (epochs, batch, LR, LoRA rank, sequence length)
- All model artifacts are consolidated under `models/<ModelName>/`: knowledge, dataset, lora adapters, and gguf exports
- Multiple quant types (q4_k_m, q8_0, f16) can coexist in `models/<ModelName>/gguf/`

> **⚠️ Only one model can train at a time.** Training loads the full base model into VRAM. Starting a second training run (even for a different model) while one is already running will immediately exhaust VRAM and crash both runs. The Studio blocks this: clicking **Train** while training is already in progress shows an error and does nothing.

---

## Pipeline State

The Studio tracks pipeline progress per model so the UI always reflects what's actually on disk:

| Step           | Complete when…                                                                                    |
|----------------|---------------------------------------------------------------------------------------------------|
| Build Dataset  | `models/<ModelName>/dataset/train_chatml.jsonl` exists and is non-empty                           |
| Train          | `adapter_config.json` exists at the root of the model's LoRA subdir (not just in a checkpoint)    |
| Export         | A `.gguf` file exists in `models/<ModelName>/gguf/`                                               |

Partial training (interrupted before completion) shows Step 2 as incomplete until the full adapter is saved.

---

## Package Manager / Updater

The Studio includes a built-in **Package Manager** tab that:
- Shows installed vs latest versions for all dependencies
- Lets you update individual packages or everything at once
- Streams pip output live in the browser
- Handles PyTorch separately (requires a CUDA-specific index URL)
- After updates, triggers a server restart so new package versions are loaded
- **Restore previous packages** puts back the versions you had before the last upgrade
- **llama.cpp** (converts and shrinks models): a tested version is installed. **Update** fetches the newest, and **Restore tested version** goes back
- On an NVIDIA PC nothing drops to the CPU unless you tick **Allow the CPU**: missing GPU tools are installed, and if that fails the export stops and says why
- An export gives you the format you asked for, or fails and keeps your training; it never substitutes another

---

## System Monitor

The Studio shows live hardware utilization in the sidebar while training:
- **CPU %** and **RAM** (used / total) via `psutil`
- **GPU %**, **VRAM** (used / total), and **GPU temperature** via `pynvml` (if installed) or `nvidia-smi`

---

## Using the Chat API

The chat server runs as a local HTTP API:

```python
import requests

response = requests.post("http://localhost:5000/chat", json={
    "message": "Your question here",
    "history": []
})
result = response.json()["response"]
```

Start the chat server first: `python chat_test/server.py`

---

## Model Identity (Ollama / LM Studio)

Each exported GGUF has its identity set in two places:

1. **Ollama Modelfile** (`models/<ModelName>/gguf/<name>.ollama`) — contains a `SYSTEM` block with the model's persona prompt (read from the model's `system_prompt` in config). Ollama uses its own Go template engine and **ignores** the GGUF's embedded Jinja2 chat template — the `SYSTEM` block in the Modelfile is required for Ollama to inject the correct identity at inference time.

2. **GGUF metadata** (`general.name`, `tokenizer.chat_template`) — patched directly into the `.gguf` file for portability with llama.cpp and LM Studio, which read the GGUF's internal fields directly.

If a model is responding with the wrong identity after re-training or updating its system prompt, re-run **Generate Model** (`python train/generate_llm.py`) — it automatically writes a fresh Modelfile with the correct SYSTEM block from config and re-registers with Ollama.

---

## Full CLI Workflow (No UI)

Every step that the Studio UI performs can also be run directly from the command line. The only step that requires the server is **Build Dataset** — but even that can be triggered headlessly via a one-line HTTP call.

### CLI Step 1 — Start the server (headless, no browser)

```
python train/server.py --no-open
```

Starts the Studio server at http://localhost:5001 without opening a browser window. Required only for the dataset build step; you can Ctrl+C it after that.

---

### CLI Step 2 — Build Dataset

```
python -c "import requests; r = requests.post('http://localhost:5001/build'); print(r.json())"
```

Reads all knowledge files for the active model, runs sanity checks, and writes `models/<ModelName>/dataset/train_chatml.jsonl` and `train_alpaca.jsonl`. Requires the server to be running (step 1 above). Once done, you can stop the server.

To scan and preview your knowledge files without building:

```
python train/import_knowledge.py
python train/import_knowledge.py --dry-run
```

---

### CLI Step 3 — Train

```
python train/train.py
```

Fine-tunes the LoRA adapter using the active model's dataset. All flags:

| Flag                      | Default | Effect                                                        |
|---------------------------|---------|---------------------------------------------------------------|
| `--epochs N`              | auto    | Training passes. Auto picks 3-10 from your dataset size so small sets still get enough steps |
| `--batch N`               | 2       | Per-device batch size (watch VRAM)                            |
| `--grad_accum N`          | 4       | Gradient accumulation steps                                   |
| `--lr FLOAT`              | 2e-4    | Learning rate                                                 |
| `--max_seq_len N`         | 2048    | Maximum token sequence length                                 |
| `--lora-r N`              | 16      | LoRA rank (auto-increased to 32 for models ≤1.5B)             |
| `--lora-alpha N`          | 16      | LoRA alpha                                                    |
| `--fmt chatml\|alpaca`    | chatml  | Dataset file to read (both are trained with the model's own chat template) |
| `--rslora`                | off     | Rank-stabilised LoRA (steadier learning at higher ranks)      |
| `--dora`                  | off     | DoRA - often slightly better quality, ~25% slower             |
| `--neftune N`             | 0 (off) | NEFTune embedding noise (5 = typical); can blur exact facts   |
| `--eval-split`            | off     | Hold out 5% to watch for overfitting                          |
| `--no-4bit`               | off     | Full FP16/BF16 — needs more VRAM                              |
| `--grad-ckpt`             | auto    | Force gradient checkpointing ON (~3 GB savings, ~40% slower)  |
| `--no-grad-ckpt`          | auto    | Force gradient checkpointing OFF                              |
| `--low-mem`               | off     | Aggressive RAM saving (batch=1, seq=1024, grad-ckpt ON)       |
| `--fresh`                 | off     | Wipe existing LoRA adapter + checkpoints and start fresh      |
| `--resume PATH`           | auto    | Resume from a specific checkpoint directory                   |

Examples:

```
# Typical run
python train/train.py

# More epochs, larger batch (24+ GB VRAM)
python train/train.py --epochs 5 --batch 4

# Low VRAM mode (6-8 GB cards)
python train/train.py --low-mem

# Start completely fresh (wipe old adapter)
python train/train.py --fresh

# Resume from a specific checkpoint
python train/train.py --resume "models/TestAI/lora/testai-7.6b-qwen2.5/checkpoint-500"
```

---

### CLI Step 4 — Generate Model (export GGUF)

```
python train/generate_llm.py
```

Merges the LoRA adapter into the full base model and exports a `.gguf` file. All flags:

| Flag                  | Default | Effect                                                                  |
|-----------------------|---------|--------------------------------------------------------------------------|
| `--gguf-type TYPE`    | q4_k_m  | GGUF quantization: `q4_k_m`, `q5_k_m`, `q6_k`, `q8_0`, `f16`, `q4_0`, `iq4_xs`, `auto`     |
| `--imatrix`           | off     | Calibrate against this model's own training data (implied by `iq4_xs`)  |
| `--no-gguf`           | off     | Skip GGUF — SafeTensors only (Ollama/LM Studio won't load it)           |
| `--keep-safetensors`  | off     | Keep SafeTensors alongside the GGUF (saves ~15 GB by default)           |
| `--no-bf16`           | off     | Force fp16 instead of bfloat16                                          |
| `--lora PATH`         | auto    | Custom LoRA adapter directory                                           |
| `--out PATH`          | auto    | Custom export destination                                               |

The plain default (no `--gguf-type` at all) is always `q4_k_m` — fixed and portable, since the point of
the default is a file that runs on hardware you don't control. `--gguf-type auto` is a separate, explicit
opt-in: it detects **this machine's** VRAM and picks the best type for testing locally on the same GPU
(24+ GB → q8_0, 12+ GB → q4_k_m, below that → iq4_xs) — don't use it for a file you intend to share,
since a bigger GPU here doesn't help whoever you send it to.

Examples:

```
# Default: portable q4_k_m, runs on any hardware
python train/generate_llm.py

# Auto-pick the best type for THIS machine's VRAM (for local testing, not sharing)
python train/generate_llm.py --gguf-type auto

# Export as q8_0 (near-lossless, ~8 GB)
python train/generate_llm.py --gguf-type q8_0

# Export as f16 (lossless, ~14 GB)
python train/generate_llm.py --gguf-type f16

# Export as iq4_xs — smaller than q4_k_m, imatrix-calibrated against the model's own training data
python train/generate_llm.py --gguf-type iq4_xs

# Keep SafeTensors files (needed for HuggingFace chat mode)
python train/generate_llm.py --keep-safetensors
```

---

### CLI Step 5 — Test / Chat

```
python chat_test/server.py
```

Opens the chat UI at **http://localhost:5000**. No flags needed — auto-detects the best available model format (GGUF preferred, SafeTensors fallback).

---

## File Overview

| File / Folder                       | Purpose                                                                          |
|-------------------------------------|----------------------------------------------------------------------------------|
| `start_web.bat`                     | Launch the Training Studio web server (port 5001)                                |
| `start_app.bat`                     | Launch the PyQt6 desktop app (no console window)                                 |
| `install.bat`                       | Install Python dependencies + PyTorch + the llama.cpp tools                      |
| `train/server.py`                   | Training Studio server (Flask)                                                   |
| `train/studio.html`                 | Training Studio UI                                                               |
| `train/studio.css`                  | Training Studio stylesheet                                                       |
| `train/train.py`                    | LoRA fine-tuning script                                                          |
| `train/generate_llm.py`             | Merges LoRA + exports GGUF model                                                 |
| `train/import_knowledge.py`         | Parses training data files into Q&A pairs                                        |
| `train/chat_format.py`              | Chat-template helpers shared by training, export and chat                        |
| `train/hf_auth.py`                  | Optional Hugging Face token, gated-model checks, native-architecture detection   |
| `train/converter_patch.py`          | Small fix applied to the GGUF converter for newer transformers releases          |
| `chat_test/server.py`               | Chat server — test your trained model (port 5000)                                |
| `chat_test/chat.html`               | Chat UI                                                                          |
| `models/<ModelName>/knowledge/`     | Source Q&A training data (txt files + manual entries)                            |
| `models/<ModelName>/dataset/`       | Generated JSONL training files — created by Build Dataset                        |
| `models/<ModelName>/lora/`          | Trained LoRA adapters — kept permanently as training artifacts                   |
| `models/<ModelName>/gguf/`          | Exported GGUF model + Modelfile — load in Ollama or LM Studio                    |
| `config.json`                       | Root index — active model name + list of all model names                         |
| `requirements.txt`                  | Python dependencies                                                              |
| `tools/install_llama_quantize.ps1`  | Download the llama.cpp CPU build and, if supported, the CUDA build (called by `install.bat`) |
| `tools/convert_hf_to_gguf.py`       | Downloaded on demand — converts SafeTensors → GGUF                               |
| `tools/verify_catalog.py`           | Checks every catalog model against the Hugging Face API (exists, ungated, license) |
| `docs/`                             | Guides: training data, model & settings, using your model, troubleshooting       |
| `tools/llama/`, `tools/llama-cuda/` | llama.cpp tools: CPU build, and the optional GPU build (installed by `install.bat`) |

---

## Requirements

Run `install.bat` — it handles everything automatically.

To install manually:

```
# PyTorch (match your CUDA version — see https://pytorch.org/get-started/locally/):
# cu130 for drivers on CUDA 13.0+; use cu128 for drivers on CUDA 12.8-12.9, cu126 for older drivers and GTX 10xx/Titan V
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

# All other dependencies:
pip install -r requirements.txt

```

**Key dependencies:**

| Package                        | Purpose                                                          |
|--------------------------------|------------------------------------------------------------------|
| `flask`, `flask-cors`          | Training Studio web server                                       |
| `psutil`                       | CPU / RAM monitoring in the Studio                               |
| `transformers`, `peft`, `trl`  | Model loading, LoRA fine-tuning                                  |
| `accelerate`, `bitsandbytes`   | 4-bit QLoRA training                                             |
| `datasets`                     | JSONL dataset loading                                            |
| `sentencepiece`, `safetensors` | Tokenizer + model serialization                                  |
| `huggingface_hub`              | Model validation + downloads                                     |
| `gguf`                         | GGUF file conversion                                             |
| `requests`, `tqdm`             | Utilities                                                        |
| `torch`                        | GPU training (installed separately — CUDA version matters)       |
| llama.cpp (`tools/llama/`)     | `llama-quantize`, `llama-imatrix` and `llama-server` (downloaded by `install.bat`) |
| `pynvml`                       | Optional — faster GPU monitoring (falls back to `nvidia-smi`)    |

---

---

## What's New

### v2.0.0

- **Added:** Linux support (tried on Ubuntu). The download is for Windows.
- **Changed:** an export gives you the format you asked for, or fails and keeps your training; it never substitutes another.
- **Changed:** on an NVIDIA PC nothing drops to the CPU unless you tick **Allow the CPU**; missing GPU tools are installed.
- **Added:** a tested llama.cpp version, with **Update** and **Restore tested version**.
- **Added:** **Restore previous packages** puts back the Python packages from before the last upgrade.
- **Fixed:** an export failed when the system prompt had an apostrophe.
- The Windows build script is now `build_windows.bat`.

## Changelog

Full history: **[CHANGELOG.md](CHANGELOG.md)**

**Latest: 2026-10-31 — v1.2.1**
- RTX 50-series cards on the CUDA 12.4 llama.cpp build no longer pay the ~20 s first-load kernel compile after every restart: the cache is now kept in the project folder (`tools/llama-cuda/.cuda-cache`), which matters on instances that reset the user profile on reboot.

**Previous: 2026-10-29 — v1.2.0**
- Training now learns your facts: answer-only loss, and an automatic schedule that gives small datasets enough steps (the old defaults reproduced none of the trained answers on a 45-pair set).
- Every model uses its own chat template end to end, so the exported GGUF and the Ollama model are prompted exactly as they were trained.
- A verified, ungated model catalog (checked against Hugging Face), plus optional custom models and a Hugging Face token.
- Checks before training and export: free GPU memory, RAM and disk, with clear messages. A refused "Reset + Train" no longer deletes your adapter.
- New installer logic for current GPUs and drivers, optional GPU-accelerated llama.cpp, q5_k_m / q6_k export, and four new guides in `docs/`.

---

## About this project

> **About this project**
> This is a passion project - I love learning new things, and this was built to scratch that itch.
> It will contain bugs and it may not be the best way to do everything. I made it to learn from and shared
> it so others can too - and hopefully make it better. Issues and pull requests are welcome.

## License

Licensed under the **GNU General Public License v3.0** (GPL-3.0). Free to use and change; if you share a modified version, you must share its source under the same license. See [LICENSE](LICENSE).

© 2026 Jeff Molofee

## Support

If you find this project useful, you can support my work on [Ko-fi](https://ko-fi.com/nehegl).

[![Support me on Ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/nehegl)
