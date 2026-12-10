param(
    [Parameter(Mandatory)][string]$InputPath,
    [string]$Executable = 'F:\Program Files\ASitus\asiExe.exe',
    [string]$OutputDirectory = "$PSScriptRoot/../work/runs/analysis-situs/current",
    [switch]$ExportGeometry,
    [ValidateRange(1, 86400)][int]$TimeoutSeconds = 60
)
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath $InputPath).Path
$exe = (Resolve-Path -LiteralPath $Executable).Path
$output = [IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Force -Path $output | Out-Null
# This release's batch argument parser requires a path without spaces.
$scratch = Join-Path $env:TEMP ('cdcy-asitus-' + [guid]::NewGuid().ToString('N'))
if ($scratch -match '[^\x00-\x7F]|\s') { throw 'TEMP must have an ASCII path without spaces.' }
New-Item -ItemType Directory -Path $scratch | Out-Null
$oldScripts = $env:ASI_TCL_SCRIPTS
$oldExport = $env:CDCY_EXPORT_GEOMETRY
try {
    Copy-Item -LiteralPath $source -Destination "$scratch/input.step"
    @'
set base [file dirname [info script]]
set f [open "$base/results.txt" w]
if {[catch {load-step "$base/input.step"} err]} {
    puts $f "LOAD_ERROR: $err"
    close $f
    exit 1
}
puts $f "VALID: [check-validity]"
foreach cmd {recognize-shafts recognize-holes recognize-cavities recognize-blends} {
    set rc [catch {$cmd} result]
    puts $f "$cmd|$rc|$result"
    flush $f
}
close $f
if {$env(CDCY_EXPORT_GEOMETRY) eq "1"} {
    dump-aag-json "$base/aag.json"
    save-brep "$base/model.brep"
}
exit
'@ | Set-Content -LiteralPath "$scratch/probe.tcl" -Encoding utf8
    $env:ASI_TCL_SCRIPTS = (Join-Path (Split-Path $exe) 'tcl').Replace('\','/')
    $env:CDCY_EXPORT_GEOMETRY = if ($ExportGeometry) { '1' } else { '0' }
    $process = Start-Process -FilePath $exe -ArgumentList ('/runscript=' + "$scratch/probe.tcl".Replace('\','/')) -WorkingDirectory (Split-Path $exe) -WindowStyle Hidden -RedirectStandardOutput "$scratch/stdout.log" -RedirectStandardError "$scratch/stderr.log" -PassThru
    if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
        $process.Kill(); $process.WaitForExit()
        throw 'Analysis Situs probe timed out.'
    }
    $process.WaitForExit()
    Get-Content "$scratch/stdout.log","$scratch/stderr.log" | Set-Content "$output/probe.log" -Encoding utf8
    if ($process.ExitCode -ne 0) {
        $detail = (Get-Content -LiteralPath "$output/probe.log" -Tail 12) -join "`n"
        throw "Analysis Situs exited with $($process.ExitCode). $detail"
    }
    $lines = @(Get-Content "$scratch/results.txt")
    if ($lines[0] -notmatch '^VALID: [01]$') { throw "Unexpected load/validity result: $($lines[0])" }
    $sets = [ordered]@{}
    foreach ($line in $lines | Select-Object -Skip 1) {
        $parts = $line -split '\|',3
        if ($parts.Count -ne 3 -or $parts[1] -ne '0') { throw "Recognition failed: $line" }
        $ids = @()
        if ($parts[2].Trim()) { $ids = @($parts[2].Trim() -split '\s+' | ForEach-Object { [int]$_ }) }
        $sets[$parts[0]] = @{face_ids=$ids; face_count=$ids.Count}
    }
    if ($sets.Count -ne 4) { throw 'Missing recognition results.' }
    $result = [ordered]@{
        schema='cdcy.analysis-situs-probe.v1'
        source_file=[IO.Path]::GetFileName($source)
        source_sha256=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
        executable_sha256=(Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash
        shape_valid=($lines[0] -eq 'VALID: 1')
        result_kind='candidate_face_sets_not_individual_features'
        recognition=$sets
    }
    if ($ExportGeometry) {
        Copy-Item -LiteralPath "$scratch/aag.json","$scratch/model.brep" -Destination $output -Force
        $result['geometry_export'] = @{
            brep_sha256=(Get-FileHash "$output/model.brep" -Algorithm SHA256).Hash
            aag_sha256=(Get-FileHash "$output/aag.json" -Algorithm SHA256).Hash
        }
    }
    $result | ConvertTo-Json -Depth 6 | Set-Content "$output/result.json" -Encoding utf8
    Write-Output "$output/result.json"
} finally {
    $env:ASI_TCL_SCRIPTS = $oldScripts
    $env:CDCY_EXPORT_GEOMETRY = $oldExport
    $resolvedScratch = [IO.Path]::GetFullPath($scratch)
    $tempRoot = [IO.Path]::GetFullPath($env:TEMP).TrimEnd('\') + '\'
    if ($resolvedScratch.StartsWith($tempRoot,[StringComparison]::OrdinalIgnoreCase) -and (Split-Path $resolvedScratch -Leaf) -like 'cdcy-asitus-*') {
        Remove-Item -LiteralPath $resolvedScratch -Recurse -Force
    }
}
