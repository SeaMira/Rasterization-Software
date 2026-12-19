Set-Location (Resolve-Path "$PSScriptRoot\..\..\..")
$variants = [ordered]@{ custom = @(); curves = @('--builtin-cylinders') }
foreach ($caps in 0,1) {
  $t = if ($caps) { @('--toggle','cylinder_caps') } else { @('--vsync','off') }
  & verification/run_one.ps1 -Target cuda_hybrid_binning_pipeline -Config free_ends -OutDir out/free/caps$caps/hybrid -Frames 10 -Warmup 20 -Poses '0,195,-1' -ExtraArgs $t
  foreach ($v in $variants.Keys) { & verification/run_one.ps1 -Target cuda_optix_pipeline -Config free_ends -OutDir out/free/caps$caps/$v -Frames 10 -Warmup 20 -Poses '0,195,-1' -ExtraArgs (@($variants[$v]) + $t) }
}
