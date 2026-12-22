param([ValidateSet('build','rule','shapes','layer','model','all')][string]$Mode='all',[string]$Lengths='16,64',[switch]$Npu)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
Set-Location -LiteralPath $root
$vs = & 'C:/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe' -latest -products '*' -property installationPath
& "$vs/Common7/Tools/Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
if ($Mode -eq 'build') {
    New-Item -ItemType Directory -Force '빌드/npu/next-stage' | Out-Null
    & cl /nologo /LD /O2 /arch:AVX2 /fp:strict /MD "$PSScriptRoot/cpu_layer.c" '/Fo:빌드/npu/next-stage/cpu_layer.obj' /link '/OUT:빌드/npu/next-stage/cpu_layer.dll' '/IMPLIB:빌드/npu/next-stage/cpu_layer.lib'
    if ($LASTEXITCODE -ne 0) { throw "Build failed: $LASTEXITCODE" }
    exit 0
}
. "$root/빌드/npu/dev/mlir-aie/iron_env.ps1"
$arguments=@('-X','utf8',"$PSScriptRoot/check_cpu_layer.py",'--part',$Mode,'--lengths',$Lengths)
if ($Npu) { $arguments+='--npu' }
& "$root/빌드/npu/dev/mlir-aie/ironenv/Scripts/python.exe" @arguments
exit $LASTEXITCODE
