# Installs llama.cpp's official Windows binaries next to the project (called by install.bat).
#
#   tools\llama       CPU build (~25 MB). Always installed. llama-quantize, llama-imatrix, llama-server.
#   tools\llama-cuda  CUDA build (~600 MB, optional). Same tools, GPU-accelerated: faster chat tester
#                     and faster imatrix calibration. Installed only when an NVIDIA GPU + a new enough
#                     driver are found, and removed again if it cannot actually see the GPU.
#
# Safe to run repeatedly: parts that are already installed are skipped.
#   -NoCuda   skip the CUDA build (also: set LLM_SKIP_CUDA_LLAMA=1)

param(
    [string]$LlamaDir = "$PSScriptRoot\llama",
    [string]$LlamaExe = "$PSScriptRoot\llama\llama-quantize.exe",
    [string]$CudaDir  = "$PSScriptRoot\llama-cuda",
    [switch]$NoCuda,
    [string]$CudaTag = ""          # force "13.4" or "12.4" instead of choosing from the GPU/driver (testing, special cases)
)

. "$PSScriptRoot\llama_cuda_tag.ps1"

$ProgressPreference = 'SilentlyContinue'     # Windows PowerShell 5.1 downloads are ~10x slower with the progress bar
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Get-Releases {
    # /releases/latest no longer reliably points at a binary release (llama.cpp tags builds bNNNN and
    # marks them pre-release), so scan the most recent releases instead.
    # One version: the tested one (llama_version.txt), or the one llama_tools.py asks for when the user updates.
    $tag = if ($env:LLAMA_TAG) { $env:LLAMA_TAG } else { (Get-Content "$PSScriptRoot\llama_version.txt" -Raw).Trim() }
    Invoke-RestMethod "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$tag"
}

function Save-And-Extract($asset, $dest) {
    if (-not (Test-Path $dest)) { New-Item -ItemType Directory -Path $dest | Out-Null }
    $zip = Join-Path $dest "_download.zip"
    Write-Host ("  Downloading {0} ({1} MB) ..." -f $asset.name, [math]::Round($asset.size / 1MB))
    Invoke-WebRequest $asset.browser_download_url -OutFile $zip
    $z = [System.IO.Compression.ZipFile]::OpenRead($zip)
    $n = 0
    foreach ($entry in $z.Entries) {
        if ($entry.Name -eq '') { continue }
        $ext = [System.IO.Path]::GetExtension($entry.Name).ToLower()
        if ($ext -ne '.exe' -and $ext -ne '.dll') { continue }
        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, (Join-Path $dest $entry.Name), $true)
        $n++
    }
    $z.Dispose()
    Remove-Item $zip -Force
    Copy-VcRuntime $dest
    return $n
}

# llama.cpp's Windows builds need the Visual C++ runtime. The release .exe carries Microsoft's redistributable
# DLLs in tools\vcrt (app-local deployment): copy them next to the tools, which load DLLs from their own folder
# first, so nothing has to be installed. A source checkout has no tools\vcrt: there, install the VC++
# Redistributable silently when Windows does not have it yet (one administrator prompt).
function Copy-VcRuntime($dir) {
    if (-not (Test-Path $dir)) { return }
    $vcrt = Join-Path $PSScriptRoot "vcrt"
    if (Test-Path $vcrt) {
        foreach ($f in Get-ChildItem $vcrt -Filter *.dll) {
            $t = Join-Path $dir $f.Name
            if (-not (Test-Path $t) -or (Get-Item $t).Length -ne $f.Length) {
                try { Copy-Item $f.FullName $t -Force -ErrorAction Stop } catch { }  # in use: already loaded
            }
        }
        return
    }
    if (Test-Path "$env:SystemRoot\System32\msvcp140.dll") { return }
    if ($script:vcRedistTried) { return }
    $script:vcRedistTried = $true
    try {
        Write-Host "  Installing the Microsoft Visual C++ runtime (needed by the llama.cpp tools)..."
        $exe = Join-Path $env:TEMP "vc_redist.x64.exe"
        Invoke-WebRequest 'https://aka.ms/vs/17/release/vc_redist.x64.exe' -OutFile $exe
        $p = Start-Process $exe -ArgumentList '/install', '/quiet', '/norestart' -Verb RunAs -Wait -PassThru
        Remove-Item $exe -Force -ErrorAction SilentlyContinue
        if ($p.ExitCode -notin 0, 1638, 3010) { throw "the installer exited with code $($p.ExitCode)" }
        Write-Host "  [OK] Visual C++ runtime installed"
    } catch {
        Write-Host "  [WARN] Could not install the Visual C++ runtime: $_"
        Write-Host "         Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe"
    }
}

# ── 1. CPU build (required) ─────────────────────────────────────────────────────────
$cpuOk = Test-Path $LlamaExe
if ($cpuOk) {
    Write-Host "  [OK] llama.cpp CPU tools already installed"
} else {
    try {
        Write-Host "  Looking for the latest llama.cpp Windows build on GitHub..."
        $rels = Get-Releases
        $patterns = @('^llama-.*-bin-win-cpu-x64\.zip$', '^llama-.*-bin-win-avx2-x64\.zip$', '^llama-.*-bin-win-.*x64\.zip$')
        $asset = $null
        foreach ($pat in $patterns) {
            foreach ($rel in $rels) {
                $asset = $rel.assets | Where-Object { $_.name -match $pat -and $_.name -notmatch 'arm64|rocm|sycl|openvino|opencl|cudart|cuda|vulkan' } | Select-Object -First 1
                if ($asset) { break }
            }
            if ($asset) { break }
        }
        if (-not $asset) { throw "No Windows x64 build found in the recent llama.cpp releases" }
        $n = Save-And-Extract $asset $LlamaDir
        Write-Host "  Extracted $n files (exe + DLLs)"
        if (-not (Test-Path $LlamaExe)) { throw "llama-quantize.exe not found in zip" }
        Write-Host "  [OK] llama-quantize.exe installed successfully (with all required DLLs)"
        $cpuOk = $true
    } catch {
        Write-Host "  [WARN] $_"
    }
}

# ── 2. CUDA build (optional) ────────────────────────────────────────────────────────
function Install-CudaBuild {
    if ($NoCuda -or $env:LLM_SKIP_CUDA_LLAMA) { Write-Host "  (skipping the CUDA build as requested)"; return }
    if (Test-Path (Join-Path $CudaDir "llama-server.exe")) { Write-Host "  [OK] llama.cpp CUDA tools already installed"; return }
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { return }

    $line = (& nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
    if (-not $line) { return }
    $name, $ccText = $line -split ',\s*', 2
    $cc = [version]($ccText.Trim())
    $text = (& nvidia-smi 2>$null) -join "`n"
    if ($text -notmatch 'CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)') { return }
    $drv = [version]"$($Matches[1]).$($Matches[2])"

    # Which llama.cpp CUDA build can this card + driver run? (rules live in llama_cuda_tag.ps1)
    $tag = if ($CudaTag) { $CudaTag } else { Select-CudaTag $cc $drv }
    if (-not $tag) {
        Write-Host "  (GPU llama.cpp build skipped: the NVIDIA driver is too old for it - the CPU build is used. Update the driver to enable it.)"
        return
    }

    try {
        Write-Host "  Adding the GPU-accelerated llama.cpp build (CUDA $tag) for $($name.Trim()) - a one-time download of roughly 600 MB..."
        $rels = Get-Releases
        $main = $null; $rt = $null
        # llama.cpp moves its CUDA minor version (13.4, 13.5, ...): take the newest of the major one this card can run
        $major = $tag.Split('.')[0]
        foreach ($rel in $rels) {
            $m = $rel.assets | Where-Object { $_.name -match "^llama-.*-bin-win-cuda-$major\.(\d+)-x64\.zip$" } | Sort-Object name | Select-Object -Last 1
            if (-not $m) { continue }
            $full = [regex]::Match($m.name, "cuda-($major\.\d+)-x64").Groups[1].Value
            $r = $rel.assets | Where-Object { $_.name -eq "cudart-llama-bin-win-cuda-$full-x64.zip" } | Select-Object -First 1
            if ($m -and $r) { $main = $m; $rt = $r; break }
        }
        if (-not $main) { throw "no CUDA $tag build found in the recent llama.cpp releases" }
        $null = Save-And-Extract $main $CudaDir
        $null = Save-And-Extract $rt $CudaDir

        # Prove it can actually see the GPU; otherwise throw it away and stay on the CPU build.
        $out = (& (Join-Path $CudaDir "llama-server.exe") --list-devices 2>&1) -join "`n"
        if ($out -notmatch 'CUDA') { throw "the CUDA build could not see the GPU:`n$out" }
        Write-Host "  [OK] GPU-accelerated llama.cpp installed (CUDA $full)"
    } catch {
        Write-Host "  [WARN] GPU llama.cpp build not installed: $_"
        Write-Host "         Importance-matrix exports (iq4_xs) will stop until it is installed, or until you tick"
        Write-Host "         'Allow the CPU' on the Updates tab. The CPU is many times slower for those."
        if (Test-Path $CudaDir) { Remove-Item $CudaDir -Recurse -Force -ErrorAction SilentlyContinue }
    }
}
Install-CudaBuild

# Tools installed by an older version have no runtime DLLs next to them yet.
Copy-VcRuntime $LlamaDir
Copy-VcRuntime $CudaDir

if (-not $cpuOk) { exit 1 }
exit 0
