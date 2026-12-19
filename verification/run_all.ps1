# Runs the whole verification matrix (or a subset) into one output directory.
#   powershell -NoProfile -ExecutionPolicy Bypass -File verification/run_all.ps1 -OutDir out/verify
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutDir,
    [string]$Preset = 'ninja-release',
    [string[]]$Targets = @(),
    [string[]]$Configs = @()
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

# config, target, timed frames, warmup frames. cuda_outofcore needs warmup to stream blocks in.
# cuda_optix_pipeline is optional: run_one.ps1 skips it when it was not built.
$matrix = @(
    @('package_default',  'seq_cylinder_proj',            150,   5),
    @('loaded_1aga',      'seq_cylinder_proj',            150,   5),
    @('package_552k',     'fst_gpu_cylinders',            480,  60),
    @('package_552k',     'snd_gpu_cylinders',            100,   4),
    @('package_552k',     'std_gpu_cull',                 480,  60),
    @('package_552k',     'cuda_hybrid_binning_pipeline', 480,  60),
    @('package_552k',     'cuda_outofcore_pipeline',      480, 150),
    @('package_552k',     'cuda_optix_pipeline',          480,  60),
    @('loaded_1aga',      'fst_gpu_cylinders',            480,  60),
    @('loaded_1aga',      'snd_gpu_cylinders',            480,  60),
    @('loaded_1aga',      'std_gpu_cull',                 480,  60),
    @('loaded_1aga',      'cuda_hybrid_binning_pipeline', 480,  60),
    @('loaded_1aga',      'cuda_outofcore_pipeline',      480, 150),
    @('loaded_1aga',      'cuda_optix_pipeline',          480,  60),
    @('package_552k_occ', 'fst_gpu_cylinders',            480,  60),
    @('package_552k_occ', 'snd_gpu_cylinders',            100,   4),
    @('package_552k_occ', 'std_gpu_cull',                 480,  60),
    @('package_552k_ooc_none',  'cuda_outofcore_pipeline', 480, 150),
    @('package_552k_ooc_hiz',   'cuda_outofcore_pipeline', 480, 150),
    @('package_552k_ooc_evict', 'cuda_outofcore_pipeline', 480, 150)
)
# -File passes "a,b" as one string.
$Targets = @($Targets | ForEach-Object { $_ -split ',' })
$Configs = @($Configs | ForEach-Object { $_ -split ',' })

New-Item -ItemType Directory -Force $OutDir | Out-Null
$status = Join-Path $repo "out/build/$Preset/build_status.json"
if (Test-Path $status) { Copy-Item $status (Join-Path $OutDir 'build_status.json') }

$failed = 0
foreach ($row in $matrix) {
    $config, $target, $frames, $warmup = $row
    if ($Targets.Count -and $target -notin $Targets) { continue }
    if ($Configs.Count -and $config -notin $Configs) { continue }
    & (Join-Path $PSScriptRoot 'run_one.ps1') -Target $target -Config $config -OutDir $OutDir `
        -Preset $Preset -Frames $frames -Warmup $warmup
    if ($LASTEXITCODE -ne 0) { $failed++ }
}
Write-Host "Failed runs: $failed"
if ($failed) { exit 1 }
exit 0
