<#
.SYNOPSIS
    调用本地 Analysis Situs（asiExe.exe）对单个 STEP 模型执行有效性检查与候选面识别。

.DESCRIPTION
    职责：
        1. 将目标 STEP 复制到无空格、纯 ASCII 的临时工作目录，生成无 BOM 的 Tcl 探测脚本；
        2. 依次运行 check-validity 与 4 个特征候选面命令（recognize-shafts / recognize-holes /
           recognize-cavities / recognize-blends），可选导出 model.brep 与 aag.json；
        3. 校验进程退出码与输出格式，计算源文件、可执行文件及导出件的 SHA-256，写出 result.json。

    输入参数：
        -InputPath       原始 STEP 文件路径（必填）。
        -Executable      Analysis Situs 可执行文件（asiExe.exe）路径。
        -OutputDirectory 结果输出目录。
        -ExportGeometry  开启后导出 model.brep 与 aag.json，供下游跨内核面映射使用。
        -TimeoutSeconds  子进程超时秒数（1～86400）。

    输出产物：
        - <OutputDirectory>/result.json：结构化候选面集合与完整性哈希（并在标准输出打印其路径）。
        - <OutputDirectory>/probe.log：Analysis Situs 标准输出与标准错误合并日志。
        - <OutputDirectory>/model.brep、aag.json：仅在指定 -ExportGeometry 时输出。
#>
param(
    [Parameter(Mandatory)][string]$InputPath,
    [string]$Executable = 'F:\Program Files\ASitus\asiExe.exe',
    [string]$OutputDirectory = "$PSScriptRoot/../work/runs/analysis-situs/current",
    [switch]$ExportGeometry,
    [ValidateRange(1, 86400)][int]$TimeoutSeconds = 60
)
$ErrorActionPreference = 'Stop'

# 流式计算文件 SHA-256（大写十六进制，无连字符），并在 finally 中释放文件流与算法句柄
function Get-Sha256([string]$Path) {
    $stream = [IO.File]::OpenRead($Path)
    $algorithm = [Security.Cryptography.SHA256]::Create()
    try { return [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace('-', '') }
    finally { $algorithm.Dispose(); $stream.Dispose() }
}
$source = (Resolve-Path -LiteralPath $InputPath).Path
$exe = (Resolve-Path -LiteralPath $Executable).Path
$output = [IO.Path]::GetFullPath($OutputDirectory)
New-Item -ItemType Directory -Force -Path $output | Out-Null
# 该版本 Analysis Situs 的 /runscript= 批处理参数解析器不支持含空格或非 ASCII 字符的路径，
# 因此在 %TEMP% 下创建纯 ASCII 临时目录并把源 STEP 复制为 input.step 再加载。
# This release's batch argument parser requires a path without spaces.
$scratch = Join-Path $env:TEMP ('cdcy-asitus-' + [guid]::NewGuid().ToString('N'))
if ($scratch -match '[^\x00-\x7F]|\s') { throw 'TEMP must have an ASCII path without spaces.' }
New-Item -ItemType Directory -Path $scratch | Out-Null
# 备份将被临时覆盖的环境变量，确保 finally 中无副作用恢复
$oldScripts = $env:ASI_TCL_SCRIPTS
$oldExport = $env:CDCY_EXPORT_GEOMETRY
try {
    Copy-Item -LiteralPath $source -Destination "$scratch/input.step"
    $scriptText = @'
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
'@
    # Windows PowerShell 5.1 的 Set-Content -Encoding utf8 会默认写入 UTF-8 BOM；
    # Tcl 8.6 解析脚本时会把开头的 BOM 字节当成第一条命令名的一部分导致语法失败，
    # 因此必须显式使用 UTF8Encoding($false) 写出无 BOM 的 UTF-8 文件。
    # Windows PowerShell 5.1's -Encoding utf8 adds a BOM; Tcl 8.6 treats
    # those bytes as part of the first command. Write explicitly without BOM.
    [IO.File]::WriteAllText("$scratch/probe.tcl", $scriptText, [Text.UTF8Encoding]::new($false))
    # Tcl 侧路径统一使用正斜杠，避免反斜杠被当成转义符
    $env:ASI_TCL_SCRIPTS = (Join-Path (Split-Path $exe) 'tcl').Replace('\','/')
    $env:CDCY_EXPORT_GEOMETRY = if ($ExportGeometry) { '1' } else { '0' }
    $process = Start-Process -FilePath $exe -ArgumentList ('/runscript=' + "$scratch/probe.tcl".Replace('\','/')) -WorkingDirectory (Split-Path $exe) -WindowStyle Hidden -RedirectStandardOutput "$scratch/stdout.log" -RedirectStandardError "$scratch/stderr.log" -PassThru
    # 提前读取并持有原生进程句柄：在 Windows PowerShell 5.1/.NET Framework 中，
    # 若子进程重定向了标准流且退出很快，不提前访问 .Handle 可能导致退出后 ExitCode 为 $null。
    # Keep the native handle open: Windows PowerShell/.NET Framework may
    # otherwise return a null ExitCode for a short-lived redirected process.
    $processHandle = $process.Handle
    if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
        $process.Kill(); $process.WaitForExit()
        throw 'Analysis Situs probe timed out.'
    }
    # 无参 WaitForExit() 确保异步重定向的 stdout/stderr 缓冲区完全刷盘
    $process.WaitForExit()
    if ($null -eq $process.ExitCode) { throw 'Cannot obtain Analysis Situs process exit code' }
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
        source_sha256=Get-Sha256 $source
        executable_sha256=Get-Sha256 $exe
        shape_valid=($lines[0] -eq 'VALID: 1')
        result_kind='candidate_face_sets_not_individual_features'
        recognition=$sets
    }
    if ($ExportGeometry) {
        Copy-Item -LiteralPath "$scratch/aag.json","$scratch/model.brep" -Destination $output -Force
        $result['geometry_export'] = @{
            brep_sha256=Get-Sha256 "$output/model.brep"
            aag_sha256=Get-Sha256 "$output/aag.json"
        }
    }
    $result | ConvertTo-Json -Depth 6 | Set-Content "$output/result.json" -Encoding utf8
    Write-Output "$output/result.json"
} finally {
    # 无论成功或异常都恢复环境变量，并仅在严格命中 %TEMP%\cdcy-asitus-* 前缀时递归清理临时目录
    $env:ASI_TCL_SCRIPTS = $oldScripts
    $env:CDCY_EXPORT_GEOMETRY = $oldExport
    $resolvedScratch = [IO.Path]::GetFullPath($scratch)
    $tempRoot = [IO.Path]::GetFullPath($env:TEMP).TrimEnd('\') + '\'
    if ($resolvedScratch.StartsWith($tempRoot,[StringComparison]::OrdinalIgnoreCase) -and (Split-Path $resolvedScratch -Leaf) -like 'cdcy-asitus-*') {
        Remove-Item -LiteralPath $resolvedScratch -Recurse -Force
    }
}
