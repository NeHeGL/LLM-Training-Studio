"""llama.cpp's tools into tools/llama (CPU) and tools/llama-cuda (GPU), as install_llama_quantize.ps1 does on Windows. The official
builds are made for Ubuntu: where they do not run (another distribution, an older system) they are compiled here instead. Argument: the CUDA version the NVIDIA driver supports ("0.0" without one). What is already installed is skipped."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ARCH = "arm64" if platform.machine() in ("aarch64", "arm64") else "x64"


def releases() -> list[dict]:
    """One version: the tested one (llama_version.txt), or the one llama_tools.py asks for when the user updates."""
    tag = os.environ.get("LLAMA_TAG") or (TOOLS / "llama_version.txt").read_text(encoding="utf-8").strip()
    req = urllib.request.Request(f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}", headers={"User-Agent": "installer"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return [json.load(r)]


def unpack(url: str, into: Path) -> None:
    """A .tar.gz into a folder, without the archive's own top folder."""
    into.mkdir(parents=True, exist_ok=True)
    pack = into / "_download.tar.gz"
    urllib.request.urlretrieve(url, pack)
    with tarfile.open(pack) as t:
        members = []
        for m in t.getmembers():
            m.name = m.name.split("/", 1)[1] if "/" in m.name else ""
            if m.name:
                members.append(m)
        t.extractall(into, members=members, filter="tar")
    pack.unlink()


def runs(tool: Path, *args: str) -> str:
    env = dict(os.environ, LD_LIBRARY_PATH=str(tool.parent) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))
    p = subprocess.run([str(tool), *args], capture_output=True, text=True, env=env, timeout=120)
    return p.stdout + p.stderr


def compile_here(tag: str, dest: Path, gpu: bool) -> None:
    """Build llama.cpp's three tools from its source. Needs cmake and a C++ compiler, and for the GPU build NVIDIA's CUDA toolkit."""
    need = ["cmake", "c++"] + (["nvcc"] if gpu else [])
    missing = [n for n in need if not shutil.which(n)]
    if missing:
        raise RuntimeError("to compile llama.cpp here, install: " + ", ".join(missing))
    print(f"  Compiling llama.cpp {tag} for this system{' with CUDA' if gpu else ''} (several minutes) ...")
    work = TOOLS / "_llama_src"
    unpack(f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{tag}.tar.gz", work)
    tools = ["llama-quantize", "llama-imatrix", "llama-server"]
    subprocess.run(["cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF", f"-DGGML_CUDA={'ON' if gpu else 'OFF'}"],
                   cwd=work, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["cmake", "--build", "build", "-j", str(os.cpu_count() or 4), "--target", *tools], cwd=work, check=True, stdout=subprocess.DEVNULL)
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    for t in tools:
        shutil.copy2(work / "build" / "bin" / t, dest / t)
    shutil.rmtree(work, ignore_errors=True)


def works(tool: Path) -> bool:
    try:
        return "usage" in runs(tool, "--help").lower()
    except (OSError, subprocess.SubprocessError):
        return False


def add_libgomp(dest: Path) -> None:
    """llama.cpp needs libgomp, which not every system has. PyTorch brings one: a copy beside the tools is found by them."""
    for lib in (TOOLS.parent / ".venv" / "lib").glob("python*/site-packages/torch/lib/libgomp.so.1"):
        shutil.copy2(lib, dest / "libgomp.so.1")


def cpu(rels: list[dict]) -> None:
    dest = TOOLS / "llama"
    if (dest / "llama-quantize").exists():
        add_libgomp(dest)
        print("  [OK] llama.cpp CPU tools already installed")
        return
    want = re.compile(rf"^llama-b\d+-bin-ubuntu-{ARCH}\.tar\.gz$")
    asset = next(a for r in rels for a in r["assets"] if want.match(a["name"]))
    print(f"  Downloading {asset['name']} ...")
    unpack(asset["browser_download_url"], dest)
    add_libgomp(dest)
    if not (dest / "llama-quantize").exists() or not works(dest / "llama-quantize"):
        print("  The ready-made build does not run on this system.")
        shutil.rmtree(dest, ignore_errors=True)
        compile_here(re.search(r"b\d+", asset["name"])[0], dest, gpu=False)
    print("  [OK] llama.cpp CPU tools installed")


def cuda(rels: list[dict], driver: tuple[int, ...]) -> None:
    dest = TOOLS / "llama-cuda"
    if os.environ.get("LLM_SKIP_CUDA_LLAMA") or driver < (12, 8):
        return
    if (dest / "llama-server").exists():
        add_libgomp(dest)
        print("  [OK] llama.cpp CUDA tools already installed")
        return
    want = re.compile(rf"^llama-b\d+-bin-ubuntu-cuda-(\d+)\.(\d+)-{ARCH}\.tar\.gz$")
    for r in rels:
        fits = sorted(((int(m[1]), int(m[2])), a) for a in r["assets"] if (m := want.match(a["name"])) and (int(m[1]), int(m[2])) <= driver)
        if not fits:
            continue
        main = fits[-1][1]
        runtime = next((a for a in r["assets"] if a["name"] == "cudart-" + main["name"]), None)
        if runtime is None:
            continue
        print(f"  Adding the GPU-accelerated llama.cpp build ({main['name']}) - a one-time download of roughly 600 MB...")
        try:
            unpack(main["browser_download_url"], dest)
            unpack(runtime["browser_download_url"], dest)
            add_libgomp(dest)
            out = runs(dest / "llama-server", "--list-devices")
            if "CUDA" not in out and shutil.which("nvcc"):
                compile_here(r["tag_name"], dest, gpu=True)
                out = runs(dest / "llama-server", "--list-devices")
            if "CUDA" not in out:
                raise RuntimeError("the CUDA build could not see the GPU:\n" + out)
            print("  [OK] GPU-accelerated llama.cpp installed")
        except Exception as exc:
            print(f"  [WARN] GPU llama.cpp build not installed: {exc}\n         Importance-matrix exports (iq4_xs) will stop until it is installed, or until you tick 'Allow the CPU' on the Updates tab.")
            shutil.rmtree(dest, ignore_errors=True)
        return


if __name__ == "__main__":
    try:
        found = releases()
        cpu(found)
        cuda(found, tuple(int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0.0").split(".")[:2]))
    except Exception as exc:
        print(f"  [WARN] {exc}")
        raise SystemExit(1)
