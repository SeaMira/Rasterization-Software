# Frame times of the pipelines drawing the SAME primitives, for comparing them with each other.
#   powershell -NoProfile -ExecutionPolicy Bypass -File verification/run_comparable.ps1 -OutDir out/comparable
# Then: python verification/comparable_report.py out/comparable
#
# cuda_outofcore has no cylinders, so there are two groups: "spheres" (every pipeline, cylinders
# switched off) and "both" (the pipelines that draw both). Passes are interleaved, so that a
# slow period of the machine does not fall on one pipeline only.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutDir,
    [int]$Passes = 3,
    [string]$Preset = 'ninja-release'
)
$ErrorActionPreference = 'Stop'
# cuda_optix_pipeline is optional: run_one.ps1 skips it when it was not built (custom primitives here).
$all = 'fst_gpu_cylinders', 'snd_gpu_cylinders', 'std_gpu_cull', 'cuda_hybrid_binning_pipeline', 'cuda_optix_pipeline'
$ooc = 'cuda_outofcore_pipeline'
$seq = 'seq_cylinder_proj'
# group, config, targets
$matrix = @(
    @('spheres', 'package_552k',          $all),
    @('spheres', 'package_552k_ooc_none', @($ooc)),
    @('spheres', 'package_552k_occ',      @('fst_gpu_cylinders', 'snd_gpu_cylinders', 'std_gpu_cull')),
    @('spheres', 'package_552k',          @($ooc)),
    @('spheres', 'loaded_1aga',           ($all + $ooc + $seq)),
    @('both',    'package_552k',          $all),
    @('both',    'package_552k_occ',      @('fst_gpu_cylinders', 'snd_gpu_cylinders', 'std_gpu_cull')),
    @('both',    'loaded_1aga',           ($all + $seq))
)
$failed = 0
for ($pass = 1; $pass -le $Passes; $pass++) {
    foreach ($row in $matrix) {
        $group, $config, $targets = $row
        $extra = @{}
        if ($group -eq 'spheres') { $extra.ExtraArgs = '--toggle', 'cylinders' }
        foreach ($target in $targets) {
            $warmup = if ($target -eq $ooc) { 60 } else { 20 }
            $frames = if ($target -eq $seq) { 120 } else { 240 }
            & (Join-Path $PSScriptRoot 'run_one.ps1') -Target $target -Config $config -Preset $Preset `
                -OutDir "$OutDir/pass$pass/$group" -Frames $frames -Warmup $warmup -Poses '' @extra
            if ($LASTEXITCODE -ne 0) { $failed++ }
        }
    }
}
Write-Host "Failed runs: $failed"
if ($failed) { exit 1 }
exit 0
