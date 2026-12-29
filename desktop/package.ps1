[CmdletBinding()]
param(
    [string] $Destination,
    [switch] $Test,
    [switch] $NoZip
)
. "$PSScriptRoot\env.ps1"
$root = Split-Path -Parent $PSScriptRoot
$manifest = Join-Path $PSScriptRoot 'Cargo.toml'
$deps = cargo metadata --format-version 1 --offline --locked --filter-platform x86_64-pc-windows-msvc --manifest-path $manifest | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) {throw 'Could not inventory dependencies'}
$version = ($deps.packages | Where-Object { $_.id -eq $deps.resolve.root }).version
if (!$version) {throw 'Missing desktop version'}
if (!$Destination) { $Destination = Join-Path $root "release\HopBox-Infer-Rust-$version-Windows-x64" }
$dest = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if ((Test-Path -LiteralPath $dest) -or (Test-Path -LiteralPath "$dest.zip") -or (Test-Path -LiteralPath "$dest.zip.sha256")) {
    throw "Choose a new package destination. The directory, ZIP or checksum already exists."
}
# Avoid publishing absolute profile, crate cache and source paths in diagnostics.
# Encoded flags preserve paths containing spaces. Restore the caller's environment.
$portableTarget = Join-Path $env:CARGO_TARGET_DIR 'portable'
$savedFlags = $env:CARGO_ENCODED_RUSTFLAGS
try {
    $sep = [char]31
    $flags = if ($savedFlags) { $savedFlags.Split($sep) } elseif ($env:RUSTFLAGS) { $env:RUSTFLAGS -split '\s+' }
    $flags = @($flags | Where-Object { $_ })
    if ($env:USERPROFILE) { $flags += "--remap-path-prefix=$env:USERPROFILE=home" }
    if ($env:CARGO_HOME) { $flags += "--remap-path-prefix=$env:CARGO_HOME=cargo" }
    $flags += "--remap-path-prefix=$root=hopbox"
    $flags += '-Clink-arg=/PDBALTPATH:%_PDB%'
    $env:CARGO_ENCODED_RUSTFLAGS = $flags -join $sep
    cargo build --release --locked --offline --features portable --manifest-path $manifest --target-dir $portableTarget
    if ($LASTEXITCODE -ne 0) {throw 'Rust build failed'}
    if ($Test) {
        cargo test --release --locked --offline --features portable --lib --test measurement --manifest-path $manifest --target-dir $portableTarget
        if ($LASTEXITCODE -ne 0) {throw 'Desktop tests failed'}
    }
} finally {
    $env:CARGO_ENCODED_RUSTFLAGS = $savedFlags
}
$binary = Join-Path $portableTarget 'release\HopBox-Infer.exe'
if ((Get-Item -LiteralPath $binary).VersionInfo.ProductVersion -ne $version) {throw 'Executable version mismatch'}
$image = [Text.Encoding]::UTF8.GetString([IO.File]::ReadAllBytes($binary))
foreach ($privatePath in @($env:USERPROFILE, $env:CARGO_HOME, $root)) {
    if ($privatePath -and ($image.IndexOf($privatePath, [StringComparison]::OrdinalIgnoreCase) -ge 0 -or
        $image.IndexOf($privatePath.Replace('\','/'), [StringComparison]::OrdinalIgnoreCase) -ge 0)) {
        throw 'Executable still contains a private build path'
    }
}
if ($image.Contains('HOPBOX_FAULT') -or $image.Contains('HOPBOX_TRIAL') -or $image.Contains('HOPBOX_CHECK_PNG') -or $image.Contains('../.build-env')) {
    throw 'Developer-only functionality present in the portable executable'
}
function Copy-HopBoxInput([string]$source,[string]$target,[string]$expected) {
    if ($expected -and (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -ne $expected) {
        throw "Unexpected contents of $source"
    }
    $targetPath = Join-Path $dest $target
    [IO.Directory]::CreateDirectory((Split-Path -Parent $targetPath)) | Out-Null
    Copy-Item -LiteralPath $source -Destination $targetPath
}
Copy-HopBoxInput $binary 'HopBox-Infer.exe'
$inputs = Get-Content "$root\docs\build-inputs-1.0.0.json" -Raw | ConvertFrom-Json
$models = @($inputs.files | Where-Object { $_.path -like 'app/models/portable/*' })
if ($models.Count -ne 11) {throw 'Unexpected model manifest'}
foreach ($model in $models) {
    Copy-HopBoxInput "$root\$($model.path)" $model.path.Substring(4) $model.sha256
}
foreach ($name in 'neutrals.json','digital_sg_lab_d50.json') {
    Copy-HopBoxInput "$root\app\resources\refs\$name" "resources\refs\$name"
}
$ort = "$root\.build-env\Lib\site-packages\onnxruntime"
Copy-HopBoxInput "$ort\capi\onnxruntime.dll" 'onnxruntime.dll' '302C69F9779D63EF4AB90316E59444C4ACBACA7FE3455020D79D10BCFCB00715'
Copy-HopBoxInput "$ort\capi\DirectML.dll" 'DirectML.dll' 'B73972115320E906A49602F2027A3266622881B0D325BA685E0F165A9482A8D7'
Copy-HopBoxInput "$ort\capi\onnxruntime_providers_shared.dll" 'onnxruntime_providers_shared.dll' 'F6BBAE3AF4C0673B0D1E6CA8DB900DC85AD959A395B69D361038EC7995CC2652'
$crt = "$root\development\installer\vc-runtime"
foreach ($item in (Get-Content "$crt\inventory.json" -Raw | ConvertFrom-Json)) {
    Copy-HopBoxInput "$crt\$($item.name)" $item.name $item.sha256
}
Copy-HopBoxInput "$cvRoot\bin\opencv_world4.dll" 'opencv_world4.dll' '52D6CA0B2874B83A45DC77DEBBAED78D5848196C987E3A0B03BAA5FC52E3878E'
foreach ($lib in 'libprotobuf','jpeg62','libwebpdecoder','libwebp','libwebpdemux','libwebpmux','libpng16','z','tiff','abseil_dll','libsharpyuv','liblzma') {
    Copy-HopBoxInput "$cvRoot\bin\$lib.dll" "$lib.dll"
}
foreach ($file in 'LICENSE','NOTICE','THIRD_PARTY_NOTICES.md') {Copy-HopBoxInput "$root\$file" $file}
Copy-Item -LiteralPath "$root\licenses" -Destination "$dest\licenses" -Recurse
foreach ($file in 'LICENSE','ThirdPartyNotices.txt') {Copy-HopBoxInput "$ort\$file" "licenses\ort\$file"}
foreach ($file in Get-ChildItem "$cvRoot\share\*\copyright" -File) {
    Copy-HopBoxInput $file.FullName "licenses\vcpkg\$($file.Directory.Name).txt"
}
foreach ($pkg in $deps.packages) {
    if (!$pkg.source) {continue}
    $dir=Split-Path -Parent $pkg.manifest_path
    foreach ($lic in Get-ChildItem -LiteralPath $dir -File | Where-Object { $_.Name -match '^(LICEN[SC]E|COPYING|NOTICE)' }) {
        Copy-HopBoxInput $lic.FullName "licenses\rust\$($pkg.name)-$($pkg.version)\$($lic.Name)"
    }
}
$deps.packages | Select-Object name,version,license,repository | ConvertTo-Json | Set-Content "$dest\licenses\crates.json" -Encoding UTF8
foreach ($file in 'README.md','VALIDATION.md','PERFORMANCE.md') {
    if (Test-Path "$PSScriptRoot\$file") {Copy-HopBoxInput "$PSScriptRoot\$file" $file}
}
$files=Get-ChildItem -LiteralPath $dest -Recurse -File | Sort-Object FullName | ForEach-Object {
    [ordered]@{path=$_.FullName.Substring($dest.Length+1).Replace('\','/');sha256=(Get-FileHash -LiteralPath $_.FullName).Hash}
}
[ordered]@{app='HopBox Infer';version=$version;onnxruntime='1.24.4';opencv='4.12.0';files=$files} | ConvertTo-Json -Depth 4 | Set-Content "$dest\portable.json" -Encoding UTF8
if (!$NoZip) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::CreateFromDirectory($dest,"$dest.zip",[IO.Compression.CompressionLevel]::Fastest,$true)
    $hash = (Get-FileHash -LiteralPath "$dest.zip" -Algorithm SHA256).Hash.ToLowerInvariant()
    "$hash  $([IO.Path]::GetFileName($dest)).zip" | Set-Content -LiteralPath "$dest.zip.sha256" -Encoding ASCII
    Write-Output "ZIP SHA-256 $hash"
}
Write-Output "Portable folder: $dest"
