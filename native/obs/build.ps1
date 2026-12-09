<#
.SYNOPSIS
  OBS のフィルタ (compositesim.dll) をビルドし、OBS のプラグインの形 (build\compositesim\) に並べる (PLAN §13)。

.DESCRIPTION
  - libobs のヘッダは、入っている OBS と同じ版のタグの obs-studio から libobs だけを取る (deps\obs-studio、git 管理外)。
  - 取り込み用の obs.lib は、入っている OBS の obs.dll の公開名から作る。
  - compositesim_rt.dll (native\runtime) を cargo でビルドし、プラグインの DLL と同じ場所に置く (OBS はプラグインの
    場所から依存の DLL を探す)。
  - プリセットのバンドルは make_bundles.py の出力 (既定 build\bundles) を data\bundles に写す。
  - -Install で %ProgramData%\obs-studio\plugins\compositesim に入れる (OBS 28 以降のプラグインの場所)。OBS を閉じてから。
  - GUI なしの確認用のホスト build\obs_smoke.exe (test\obs_smoke.c、tests/test_obs.py が使う) も作る。

.EXAMPLE
  python native\obs\make_bundles.py
  powershell -ExecutionPolicy Bypass -File native\obs\build.ps1 -Install
#>
param(
    [string]$Obs = "C:\Program Files\obs-studio",
    [string]$Bundles = "",
    [switch]$Install,
    [string]$InstallDir = "$env:ProgramData\obs-studio\plugins\compositesim"
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$build = Join-Path $root "build"
New-Item -ItemType Directory -Force $build | Out-Null

function Assert-Ok([string]$what) {
    if ($LASTEXITCODE -ne 0) { throw "$what に失敗しました (終了コード $LASTEXITCODE)" }
}

# libobs のヘッダ (OBS と同じ版)
$obsDll = Join-Path $Obs "bin\64bit\obs.dll"
$ver = (Get-Item $obsDll).VersionInfo.ProductVersion
$src = Join-Path $root "deps\obs-studio"
if (-not (Test-Path (Join-Path $src "libobs\obs-module.h"))) {
    git clone --depth 1 --filter=blob:none --sparse --branch $ver https://github.com/obsproject/obs-studio.git $src
    Assert-Ok "obs-studio の取得"
    git -C $src sparse-checkout set libobs
    Assert-Ok "libobs の取り出し"
}
$have = (git -C $src describe --tags 2>$null)
if ($have -and $have -ne $ver) { Write-Warning "libobs のヘッダは $have、OBS は $ver (deps\obs-studio を消すと取り直す)" }

# MSVC の環境 (vcvars64)
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "MSVC (Visual Studio Build Tools の C++) が見つかりません" }
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($matches[1])" $matches[2] }
}

# obs.dll の公開名 → obs.lib (引数は文字列にしてから渡す。"/out:(...)" は式として評価されない)
$def = Join-Path $build "obs.def"
$obsLib = Join-Path $build "obs.lib"
$names = dumpbin /nologo /exports $obsDll | ForEach-Object {
    if ($_ -match '^\s+\d+\s+[0-9A-F]+\s+[0-9A-F]{8}\s+(\S+)') { $matches[1] }
}
if (-not $names) { throw "obs.dll の公開名が読めません" }
Set-Content -Encoding ascii $def (@("LIBRARY obs", "EXPORTS") + $names)
lib /nologo "/def:$def" /machine:x64 "/out:$obsLib" | Out-Null
Assert-Ok "obs.lib の作成"

# ランタイム
$rt = (Resolve-Path (Join-Path $root "..\runtime")).Path
cargo build --release --manifest-path "$rt\Cargo.toml"
Assert-Ok "compositesim_rt のビルド"

# プラグイン
$obj = Join-Path $build "obj"
New-Item -ItemType Directory -Force $obj | Out-Null
cl /nologo /O2 /W3 /utf-8 /std:c11 /LD /I "$src\libobs" /I "$root\include" /I "$rt\include" `
    "$root\src\compositesim-obs.c" "/Fo$obj\\" "/Fe$build\compositesim.dll" `
    /link $obsLib "$rt\target\release\compositesim_rt.dll.lib" ws2_32.lib
Assert-Ok "プラグインのビルド"
# GUI なしの確認用のホスト (tests/test_obs.py)
cl /nologo /O2 /W3 /utf-8 /std:c11 /I "$src\libobs" /I "$root\include" "$root\test\obs_smoke.c" "/Fo$obj\\" `
    "/Fe$build\obs_smoke.exe" /link $obsLib ws2_32.lib
Assert-Ok "確認用のホストのビルド"

# プラグインの形
$pkg = Join-Path $build "compositesim"
$bin = Join-Path $pkg "bin\64bit"
$data = Join-Path $pkg "data"
New-Item -ItemType Directory -Force $bin, $data | Out-Null
Copy-Item (Join-Path $build "compositesim.dll") $bin -Force
Copy-Item (Join-Path $rt "target\release\compositesim_rt.dll") $bin -Force
Copy-Item (Join-Path $root "data\locale") $data -Recurse -Force
if (-not $Bundles) { $Bundles = Join-Path $build "bundles" }
if (Test-Path $Bundles) {
    $dst = Join-Path $data "bundles"
    if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
    Copy-Item $Bundles $dst -Recurse
} else {
    Write-Warning "プリセットのバンドル ($Bundles) がありません。python native\obs\make_bundles.py で作ります"
}
Write-Host "プラグイン: $pkg"

if ($Install) {
    if (Get-Process obs64 -ErrorAction SilentlyContinue) { throw "OBS を閉じてから入れてください (DLL が使われています)" }
    New-Item -ItemType Directory -Force $InstallDir | Out-Null
    Copy-Item (Join-Path $pkg "*") $InstallDir -Recurse -Force
    Write-Host "入れた場所: $InstallDir"
}
