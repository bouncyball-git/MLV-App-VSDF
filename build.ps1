<#
.SYNOPSIS
    Command-line build for the MLV App Qt application on Windows (no Qt Creator needed).

.DESCRIPTION
    Builds out-of-source into build\qt<5|6>-<release|debug>\ so the source tree
    stays clean and Qt5/Qt6 or debug/release builds can coexist without full
    rebuilds. Windows port of build.sh; uses the MinGW toolchain that
    MLVApp.pro expects.

    qmake is looked up in PATH first, then under $env:QTDIR, C:\Qt and D:\Qt
    (e.g. D:\Qt\5.15.2\mingw81_64\bin\qmake.exe). The matching MinGW compiler
    from <QtRoot>\Tools is added to PATH for this session if g++ isn't found.

.PARAMETER Qt
    Qt major version: 5 or 6. Default: the newest one found.

.PARAMETER Mode
    release (default) or debug.

.PARAMETER Clean
    Delete the build directory first (full rebuild).

.PARAMETER Deploy
    After building, run windeployqt and unpack ffmpeg.exe and raw2mlv.exe
    next to MLVApp.exe so the build folder is self-contained.
    (Windows counterpart of build.sh --install; MLVApp.pro has no Windows
    install targets.)

.PARAMETER Run
    Start the app after a successful build.

.PARAMETER Jobs
    Parallel jobs. Default: number of logical processors.

.PARAMETER Qmake
    Explicit path to qmake.exe; skips the search.

.PARAMETER AppArgs
    Any remaining arguments are passed to the app when -Run is used.

.EXAMPLE
    .\build.ps1
.EXAMPLE
    .\build.ps1 -Qt 5 -Mode debug -Clean -Run
.EXAMPLE
    .\build.ps1 -Deploy -Run -- C:\clips\M01-1234.MLV
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet(0, 5, 6)] [int] $Qt = 0,
    [ValidateSet('release', 'debug')] [string] $Mode = 'release',
    [switch] $Clean,
    [Alias('Install')] [switch] $Deploy,
    [switch] $Run,
    [ValidateRange(1, 1024)] [int] $Jobs = [Environment]::ProcessorCount,
    [string] $Qmake,
    [Parameter(ValueFromRemainingArguments = $true)] [string[]] $AppArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Root = $PSScriptRoot
$Pro = Join-Path $Root 'platform\qt\MLVApp.pro'

# Accept a literal '--' separator like build.sh does.
$AppArgs = @($AppArgs | Where-Object { $_ -ne '--' })

function Invoke-Native {
    param([string] $Exe, [string[]] $Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "'$Exe $($Arguments -join ' ')' failed with exit code $LASTEXITCODE"
    }
}

function Get-QtVersion([string] $q) {
    try { (& $q -query QT_VERSION 2>$null | Select-Object -First 1).Trim() } catch { $null }
}

# Find all qmake.exe candidates: PATH first, then standard Qt installer roots.
function Find-QmakeCandidates {
    $found = [System.Collections.Generic.List[string]]::new()
    foreach ($name in 'qmake6', 'qmake-qt6', 'qmake-qt5', 'qmake5', 'qmake') {
        Get-Command $name -CommandType Application -ErrorAction SilentlyContinue |
            ForEach-Object { $found.Add($_.Source) }
    }
    $roots = @($env:QTDIR, 'C:\Qt', 'D:\Qt') | Where-Object { $_ -and (Test-Path $_) }
    foreach ($r in $roots) {
        # QTDIR may point at a kit (…\5.15.2\mingw81_64) or an installer root (…\Qt).
        $direct = Join-Path $r 'bin\qmake.exe'
        if (Test-Path $direct) { $found.Add($direct) }
        Get-ChildItem $r -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^\d+\.\d+' } |
            ForEach-Object { Get-ChildItem $_.FullName -Directory -Filter 'mingw*' -ErrorAction SilentlyContinue } |
            ForEach-Object { Join-Path $_.FullName 'bin\qmake.exe' } |
            Where-Object { Test-Path $_ } |
            ForEach-Object { $found.Add($_) }
    }
    $found | Select-Object -Unique
}

if ($Qmake) {
    if (-not (Test-Path $Qmake)) { throw "qmake not found: $Qmake" }
    $QtVersion = Get-QtVersion $Qmake
    if ($Qt -and -not $QtVersion.StartsWith("$Qt.")) { throw "$Qmake is Qt $QtVersion, not Qt$Qt" }
} else {
    $pick = Find-QmakeCandidates |
        ForEach-Object { [pscustomobject]@{ Path = $_; Version = (Get-QtVersion $_) } } |
        Where-Object { $_.Version -and (-not $Qt -or $_.Version.StartsWith("$Qt.")) } |
        Sort-Object { [version]$_.Version } -Descending |
        Select-Object -First 1
    if (-not $pick) {
        $want = if ($Qt) { "Qt$Qt" } else { 'Qt5 or Qt6' }
        throw "No qmake for $want found in PATH, `$env:QTDIR, C:\Qt or D:\Qt. Use -Qmake <path>."
    }
    $Qmake = $pick.Path
    $QtVersion = $pick.Version
}
$Qmake = (Resolve-Path $Qmake).Path
$Qt = [int]$QtVersion.Split('.')[0]
$QtBin = Split-Path $Qmake

# Qt's bin dir must be in PATH for moc/uic/rcc at build time and Qt DLLs at run time.
$env:PATH = "$QtBin;$env:PATH"

# Use the MinGW the kit was built with. The Qt installer puts it in
# <QtRoot>\Tools\mingw<maj><min><patch>_64 (GCC 8.1.0 -> mingw810_64, 13.1.0 -> mingw1310_64);
# the kit records its GCC version in mkspecs\qconfig.pri.
$kitDir = Split-Path $QtBin                     # e.g. D:\Qt\6.8.3\mingw_64
$qtRoot = Split-Path (Split-Path $kitDir)       # e.g. D:\Qt
$tools = @(Get-ChildItem (Join-Path $qtRoot 'Tools') -Directory -Filter 'mingw*_64' -ErrorAction SilentlyContinue |
    Where-Object { Test-Path (Join-Path $_.FullName 'bin\g++.exe') })
$qconfig = Join-Path $kitDir 'mkspecs\qconfig.pri'
$gccVer = if (Test-Path $qconfig) {
    $cfg = Get-Content $qconfig -Raw
    $parts = 'MAJOR', 'MINOR', 'PATCH' | ForEach-Object {
        if ($cfg -match "QT_GCC_${_}_VERSION\s*=\s*(\d+)") { $Matches[1] }
    }
    if (@($parts).Count -eq 3) { $parts -join '' }
}
$mingw = $tools | Where-Object { $gccVer -and $_.Name -eq "mingw${gccVer}_64" } | Select-Object -First 1
if (-not $mingw -and -not (Get-Command g++ -ErrorAction SilentlyContinue)) {
    # No exact match and nothing in PATH: take the newest toolchain (numeric, not string, order).
    $mingw = $tools | Sort-Object { [int]($_.Name -replace '\D', '') } -Descending | Select-Object -First 1
}
if ($mingw) {
    $env:PATH = "$(Join-Path $mingw.FullName 'bin');$env:PATH"
} elseif (-not (Get-Command g++ -ErrorAction SilentlyContinue)) {
    throw "g++ not found in PATH or under $qtRoot\Tools. Install the MinGW toolchain from the Qt installer."
}
$GccVersion = (& g++ -dumpfullversion 2>$null | Select-Object -First 1)

$Make = Get-Command mingw32-make -ErrorAction SilentlyContinue
if (-not $Make) { throw 'mingw32-make not found in PATH.' }
$Make = $Make.Source

$Build = Join-Path $Root "build\qt$Qt-$Mode"
$Exe = Join-Path $Build 'MLVApp.exe'

# Qt on Windows defaults to debug_and_release, which builds into release\ / debug\
# subfolders. Drop it so the exe lands directly in the build dir, as on Linux.
if ($Mode -eq 'debug') {
    $QmakeConfig = @('CONFIG+=debug', 'CONFIG-=release', 'CONFIG-=debug_and_release')
} else {
    $QmakeConfig = @('CONFIG+=release', 'CONFIG-=debug', 'CONFIG-=debug_and_release')
}
# Unlike Linux, MLVApp.pro already selects C++17 for Qt6 on win32, so no -after override is needed.

Write-Host "==> Qt $QtVersion ($Qmake), GCC $GccVersion, $Mode, $Jobs jobs"
Write-Host "==> Build dir: $Build"

if ($Clean -and (Test-Path $Build)) {
    Write-Host '==> Cleaning'
    Remove-Item $Build -Recurse -Force
}
New-Item -ItemType Directory -Force $Build | Out-Null

Push-Location $Build
try {
    # qmake only on first configure; the generated Makefile re-runs qmake itself
    # whenever MLVApp.pro changes.
    if (-not (Test-Path 'Makefile')) {
        Write-Host '==> Running qmake'
        Invoke-Native $Qmake (@($Pro, '-spec', 'win32-g++') + $QmakeConfig)
    }

    Write-Host '==> Building'
    Invoke-Native $Make @("-j$Jobs")
} finally {
    Pop-Location
}

if ($Deploy) {
    Write-Host '==> Deploying'
    $deployQt = @('windeployqt6.exe', 'windeployqt.exe') |
        ForEach-Object { Join-Path $QtBin $_ } | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $deployQt) { throw "windeployqt not found in $QtBin" }
    Invoke-Native $deployQt @("--$Mode", '--no-translations', $Exe)

    # windeployqt copies libgcc/libstdc++/libwinpthread but not other toolchain
    # DLLs the exe imports, e.g. libgomp-1.dll (OpenMP). Copy those from the
    # compiler's bin dir.
    $gccBin = Split-Path (Get-Command g++).Source
    $objdump = Join-Path $gccBin 'objdump.exe'
    if (Test-Path $objdump) {
        & $objdump -p $Exe | Select-String 'DLL Name: (\S+)' | ForEach-Object {
            $dll = $_.Matches[0].Groups[1].Value
            $src = Join-Path $gccBin $dll
            if (-not (Test-Path (Join-Path $Build $dll)) -and (Test-Path $src)) {
                Copy-Item $src $Build
                Write-Host "    $dll"
            }
        }
    }

    # Bundled helper tools (zips contain ffmpeg.exe / raw2mlv.exe + libraw.dll at top level).
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    foreach ($zip in 'FFmpeg\ffmpegWin64.zip', 'raw2mlv\raw2mlvWin64.zip') {
        $archive = [IO.Compression.ZipFile]::OpenRead((Join-Path $Root "platform\qt\$zip"))
        try {
            foreach ($entry in $archive.Entries) {
                if (-not $entry.Name -or $entry.FullName -like '__MACOSX/*') { continue }
                $dest = Join-Path $Build $entry.Name
                [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dest, $true)
                Write-Host "    $($entry.Name)"
            }
        } finally {
            $archive.Dispose()
        }
    }
}

Write-Host "==> Done: $Exe"

if ($Run) {
    & $Exe @AppArgs
}
