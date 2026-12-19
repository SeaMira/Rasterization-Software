param([int]$First = 1, [int]$Passes = 3, [string]$Out = 'out/perf')
Set-Location (Resolve-Path "$PSScriptRoot\..\..\..")
$env:RS_STAGE_TIMES = '480'
$variants = [ordered]@{
  hybrid  = @('cuda_hybrid_binning_pipeline', @())
  custom  = @('cuda_optix_pipeline', @())
  nsph    = @('cuda_optix_pipeline', @('--builtin-spheres'))
  curves  = @('cuda_optix_pipeline', @('--builtin-cylinders'))
  both    = @('cuda_optix_pipeline', @('--builtin-spheres','--builtin-cylinders'))
}
for ($p = $First; $p -le $Passes; $p++) {
  foreach ($scope in 'both','spheres') {
    foreach ($cfg in 'package_552k','loaded_1aga') {
      foreach ($v in $variants.Keys) {
        $target, $extra = $variants[$v]
        if ($scope -eq 'spheres') { $extra = @($extra) + @('--toggle','cylinders') }
        & verification/run_one.ps1 -Target $target -Config $cfg -OutDir "$Out/pass$p/$scope/$v" -Frames 480 -Warmup 60 -Poses '' -ExtraArgs $extra
      }
    }
  }
}
Write-Host 'ALLDONE'
