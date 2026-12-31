"""Which llama.cpp is in use, and changing it. The same code on Windows and Linux.

The tested version is the one in llama_version.txt, with the converter script that ships in this folder. "Update" fetches
a newer llama.cpp (tools and its own converter); if anything fails, what was there before is put back.

    python tools/llama_tools.py            show the versions
    python tools/llama_tools.py tested     install the tested version
    python tools/llama_tools.py latest     install the newest one
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
NEWER = TOOLS / "llama-convert"          # the converter of an updated version; absent = the tested one that ships here
EXE = ".exe" if os.name == "nt" else ""
FOLDERS = (TOOLS / "llama", TOOLS / "llama-cuda", NEWER)


def tested() -> str:
    return (TOOLS / "llama_version.txt").read_text(encoding="utf-8").strip()


def installed() -> str:
    """The build the CPU tools came from ("b13837"), or "" when they are not there."""
    exe = TOOLS / "llama" / f"llama-server{EXE}"
    if not exe.exists():
        return ""
    try:
        r = subprocess.run([str(exe), "--version"], capture_output=True, text=True, errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ""
    text = r.stdout + r.stderr
    m = re.search(r"build (\d+)", text) or re.search(r"version: (\d+)", text)
    return "b" + m[1] if m else ""


CPU_OK = TOOLS / "allow_cpu"             # present = the user chose to carry on with the CPU when the GPU tools fail


def gpu_missing() -> bool:
    """An NVIDIA card is here but llama.cpp's GPU tools are not."""
    return bool(shutil.which("nvidia-smi")) and not (TOOLS / "llama-cuda" / f"llama-server{EXE}").exists()


def cpu_allowed() -> bool:
    return CPU_OK.exists() or bool(os.environ.get("LLM_SKIP_CUDA_LLAMA"))


def allow_cpu(yes: bool) -> None:
    if yes:
        CPU_OK.write_text("yes\n", encoding="utf-8")
    else:
        CPU_OK.unlink(missing_ok=True)


def converter() -> Path:
    newer = NEWER / "convert_hf_to_gguf.py"
    return newer if newer.exists() else TOOLS / "convert_hf_to_gguf.py"


def latest() -> str:
    """The newest release that has ready-made downloads."""
    req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10",
                                 headers={"User-Agent": "llm-training-studio"})
    with urllib.request.urlopen(req, timeout=30) as r:
        for rel in json.load(r):
            if any("-bin-" in a["name"] for a in rel["assets"]):
                return rel["tag_name"]
    raise RuntimeError("No llama.cpp release with downloads was found.")


def fetch_converter(tag: str) -> None:
    """A release's converter needs the folders beside it (conversion/, gguf-py/), so they come from its source."""
    with tempfile.TemporaryDirectory() as tmp:
        pack = Path(tmp) / "src.tar.gz"
        urllib.request.urlretrieve(f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{tag}.tar.gz", pack)
        with tarfile.open(pack) as t:
            members = []
            for m in t.getmembers():
                m.name = m.name.split("/", 1)[1] if "/" in m.name else ""
                if m.name == "convert_hf_to_gguf.py" or m.name.split("/")[0] in ("conversion", "gguf-py"):
                    members.append(m)
            t.extractall(NEWER, members=members, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    if not (NEWER / "convert_hf_to_gguf.py").exists():
        raise RuntimeError(f"llama.cpp {tag} has no converter script where one was expected.")


def _run_installer(tag: str) -> None:
    env = dict(os.environ, LLAMA_TAG=tag)
    if os.name == "nt":
        cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TOOLS / "install_llama_quantize.ps1")]
    else:
        driver = "0.0"
        if shutil.which("nvidia-smi"):
            top = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
            found = re.search(r"CUDA (?:UMD )?Version:\s*(\d+\.\d+)", top)
            driver = found[1] if found else driver
        cmd = [sys.executable, str(TOOLS / "install_llama_linux.py"), driver]
    if subprocess.run(cmd, env=env, cwd=TOOLS.parent).returncode:
        raise RuntimeError(f"The llama.cpp {tag} tools could not be installed.")


def install(which: str) -> str:
    """Install "tested", "latest" or a tag like b13837. What works now stays if the new one does not."""
    tag = tested() if which == "tested" else latest() if which == "latest" else which
    if not re.fullmatch(r"b\d+", tag):
        raise RuntimeError(f"Not a llama.cpp version: {tag}")
    moved = []
    try:
        for folder in FOLDERS:
            old = folder.with_name(folder.name + ".old")
            shutil.rmtree(old, ignore_errors=True)
            if folder.exists():
                folder.rename(old)   # fails while a tool is running (the chat tester), before anything has changed
                moved.append((folder, old))
        _run_installer(tag)
        if installed() != tag:
            raise RuntimeError(f"llama.cpp {tag} does not run on this system.")
        if any(folder.name == "llama-cuda" for folder, _ in moved) and not (TOOLS / "llama-cuda").is_dir():
            raise RuntimeError(f"llama.cpp {tag}'s GPU tools could not be installed, and the CPU ones would be much slower.")
        if tag != tested():
            fetch_converter(tag)
            # it has to load with the packages installed here, or the next export would be the one to find out
            script = str(converter())
            as_export = (f"import runpy, sys; sys.path.insert(0, {str(NEWER)!r}); sys.argv = [{script!r}, '--help']; "
                         f"runpy.run_path({script!r}, run_name='__main__')")
            r = subprocess.run([sys.executable, "-c", as_export], capture_output=True, text=True, errors="replace")
            if r.returncode:
                why = (r.stderr.strip().splitlines() or ["no message"])[-1]
                raise RuntimeError(f"llama.cpp {tag}'s converter does not work with the installed packages: {why}")
    except BaseException:
        for folder in FOLDERS:
            if any(folder == f for f, _ in moved) or not folder.with_name(folder.name + ".old").exists():
                shutil.rmtree(folder, ignore_errors=True)
        for folder, old in moved:
            old.rename(folder)
        raise
    for _, old in moved:
        shutil.rmtree(old, ignore_errors=True)
    return tag


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1:
            print(f"llama.cpp {install(sys.argv[1])} is installed.")
        else:
            print(f"installed: {installed() or 'none'}   tested: {tested()}   converter: {converter().relative_to(TOOLS.parent)}")
    except (RuntimeError, OSError) as e:
        print(f"[ERROR] {e}")
        sys.exit(1)
