# Runs one target unattended with one scene config and collects frame times + screenshots.
# Output: <OutDir>/<config>/<target>/{frames.csv, shot.png, shot_p<k>.png, log.txt, result.json}
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Target,
    # Name of a file in verification/configs (without .json) or a path to a config.
    [Parameter(Mandatory)][string]$Config,
    [Parameter(Mandatory)][string]$OutDir,
    [string]$Preset = 'ninja-release',
    [int]$Frames = 480,
    [double]$Seconds = 0,          # > 0 switches to real-time mode (Frames is ignored)
    [int]$Warmup = 60,
    [string]$Poses = '0,195,-1',   # checkpoints to capture; '' disables screenshots
    [int]$TimeoutSec = 600,
    [string[]]$ExtraArgs = @(),
    [switch]$NoLock
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$buildDir = Join-Path $repo "out/build/$Preset"
$lockDir = 'D:\Users\Escritorio\.rs-gpu-lock'

# Executable names that differ from the CMake target name.
$exeNames = @{ seq_cylinder_proj = 'cylinder_projection_cpu' }
$exeName = if ($exeNames.ContainsKey($Target)) { $exeNames[$Target] } else { $Target }
$exe = Get-ChildItem (Join-Path $buildDir 'bin') -Recurse -Filter "$exeName.exe" -ErrorAction SilentlyContinue |
    Select-Object -First 1

# Targets that only exist when asked for (build.ps1 -Optix): not being built is not a failure.
if (-not $exe -and $Target -in @('cuda_optix_pipeline')) {
    Write-Host "SKIP ${Target}: not built (optional, see build.ps1 -Optix)"
    exit 0
}

$configPath = $Config
if (-not (Test-Path $configPath)) { $configPath = Join-Path $PSScriptRoot "configs/$Config.json" }
$configPath = (Resolve-Path $configPath).Path
$configName = [IO.Path]::GetFileNameWithoutExtension($configPath)

$dir = Join-Path ([IO.Path]::GetFullPath((Join-Path (Get-Location) $OutDir))) "$configName/$Target"
if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
New-Item -ItemType Directory -Force $dir | Out-Null

# Other workers build while this runs; the CPU load makes noisy timings recognisable.
function Get-CpuLoad { [int](Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average }
$cpuBefore = $null
$cpuAfter = $null

function Save-Result($ok, $exitCode, $note) {
    [ordered]@{ target = $Target; config = $configName; ok = $ok; exit_code = $exitCode; note = $note;
                cpu_load_before = $cpuBefore; cpu_load_after = $cpuAfter } |
        ConvertTo-Json | Set-Content -Encoding ascii (Join-Path $dir 'result.json')
    Write-Host ("RUN {0} {1}: {2} {3}" -f $configName, $Target, $(if ($ok) { 'OK' } else { 'FAILED' }), $note)
}

if (-not $exe) { Save-Result $false $null 'executable not found (not built)'; exit 1 }

$argList = @('--config', "`"$configPath`"", '--frame-csv', "`"$dir\frames.csv`"", '--warmup', $Warmup)
if ($Seconds -gt 0) { $argList += @('--seconds', $Seconds) } else { $argList += @('--frames', $Frames) }
if ($Poses) { $argList += @('--screenshot', "`"$dir\shot.bmp`"", '--poses', $Poses) }
$argList += $ExtraArgs

# The application's own profiler silently drops its CSV if the folder is missing.
foreach ($d in 'media/csv/scnd_parallel_w_cyl/gpu_cull', 'media/csv/cuda_hybrid_binning', 'media/csv/cuda_optix', 'media/csv/seq_w_cyl') {
    New-Item -ItemType Directory -Force (Join-Path $buildDir $d) | Out-Null
}

$locked = $false
try {
    if (-not $NoLock) {
        # cmd's mkdir fails atomically when the directory exists.
        $waited = 0
        while ($true) {
            cmd /c "mkdir `"$lockDir`" 2>nul"
            if ($LASTEXITCODE -eq 0) { break }
            if ($waited % 120 -eq 0) { Write-Host "Waiting for the GPU lock $lockDir ($waited s)" }
            Start-Sleep -Seconds 10
            $waited += 10
        }
        $locked = $true
    }

    $cpuBefore = Get-CpuLoad
    $p = Start-Process -FilePath $exe.FullName -ArgumentList $argList -WorkingDirectory $buildDir -PassThru `
        -RedirectStandardOutput (Join-Path $dir 'log.txt') -RedirectStandardError (Join-Path $dir 'err.txt')
    $null = $p.Handle   # keeps ExitCode readable after the process ends
    if (-not $p.WaitForExit($TimeoutSec * 1000)) {
        $p.Kill(); $p.WaitForExit()
        Save-Result $false $null "timed out after $TimeoutSec s"
        exit 1
    }
    $exitCode = $p.ExitCode
    $cpuAfter = Get-CpuLoad
}
finally {
    if ($locked) { cmd /c "rmdir `"$lockDir`"" }
}

Get-ChildItem $dir -Filter '*.bmp' | ForEach-Object {
    $png = [IO.Path]::ChangeExtension($_.FullName, '.png')
    python -I -c "import sys; from PIL import Image; Image.open(sys.argv[1]).convert('RGB').save(sys.argv[2], optimize=True)" $_.FullName $png
    if ($LASTEXITCODE -eq 0) { Remove-Item $_.FullName }
}

$haveFrames = Test-Path (Join-Path $dir 'frames.csv')
$shots = @(Get-ChildItem $dir -Filter 'shot*.png').Count
$wanted = if ($Poses) { $Poses.Split(',').Count } else { 0 }
if (-not $haveFrames -or $shots -lt $wanted) {
    Save-Result $false $exitCode "missing output (frames=$haveFrames, shots=$shots/$wanted)"
    exit 1
}
Save-Result ($exitCode -eq 0) $exitCode $(if ($exitCode) { "exit code $exitCode" } else { '' })
if ($exitCode) { exit 1 }
exit 0
