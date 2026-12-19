Set-Location (Resolve-Path "$PSScriptRoot\..\..\..")
$variants = [ordered]@{ custom = @(); spheres = @('--builtin-spheres'); curves = @('--builtin-cylinders'); both = @('--builtin-spheres','--builtin-cylinders') }
foreach ($tog in 'spheres','cylinders','cylinder_caps') {
  foreach ($cfg in 'loaded_1aga','package_552k') {
    & verification/run_one.ps1 -Target cuda_hybrid_binning_pipeline -Config $cfg -OutDir out/tog/$tog/hybrid -Frames 30 -Warmup 20 -Poses '0,195,-1' -ExtraArgs @('--toggle',$tog)
    foreach ($v in $variants.Keys) {
      & verification/run_one.ps1 -Target cuda_optix_pipeline -Config $cfg -OutDir out/tog/$tog/$v -Frames 30 -Warmup 20 -Poses '0,195,-1' -ExtraArgs (@($variants[$v]) + @('--toggle',$tog))
    }
  }
}
Write-Host ALLDONE
