# Builds block_bench.cpp. Usage: build_block_bench.ps1 -OptixInclude <folder with optix.h>
# (the headers that the OptiX build downloads: out/build/ninja-release/_deps/optix_headers-src/include).
param([Parameter(Mandatory)][string]$OptixInclude)
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && set" | ForEach-Object { $i = $_.IndexOf('='); if ($i -gt 0) { Set-Item -Path "env:$($_.Substring(0,$i))" -Value $_.Substring($i+1) } }
Set-Location $PSScriptRoot
nvcc -O2 -allow-unsupported-compiler -Xcompiler=/Zc:preprocessor -I $OptixInclude block_bench.cpp -o block_bench.exe cfgmgr32.lib advapi32.lib
