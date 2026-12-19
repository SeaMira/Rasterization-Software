Set-Location (Resolve-Path "$PSScriptRoot\..\..\..")
$env:RS_OPTIX_WIDE_BOXES = '1'
foreach ($cfg in 'package_552k','loaded_1aga') {
  & verification/run_one.ps1 -Target cuda_optix_pipeline -Config $cfg -OutDir out/wide/all -Frames 10 -Warmup 20 -Poses '0,195,-1'
  & verification/run_one.ps1 -Target cuda_optix_pipeline -Config $cfg -OutDir out/wide/nosph -Frames 10 -Warmup 20 -Poses '0,195,-1' -ExtraArgs '--toggle','spheres'
  & verification/run_one.ps1 -Target cuda_optix_pipeline -Config $cfg -OutDir out/wide/nocyl -Frames 10 -Warmup 20 -Poses '0,195,-1' -ExtraArgs '--toggle','cylinders'
}
