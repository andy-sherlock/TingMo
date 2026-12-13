<#
仅供获批的 Windows 真机复测。单独运行，听墨不会启动它。使用系统自带的 PowerShell。
同一素材、同一模型，首次和重复运行各用新的输出文件。采样中途可按 Ctrl+C 结束。
  .\measure_windows.ps1 -Seconds 600 | Out-File -Encoding utf8 -NoClobber .\first.jsonl
另开 PowerShell 窗口，发生事件时手动标记。只接受数字，不监听输入或抓取屏幕。
  .\measure_windows.ps1 -Mark 1 | Out-File -Encoding utf8 -Append .\first-events.jsonl
1 点击开始或继续保存，2 鼠标正常，3 鼠标卡顿，4 打字正常，5 打字卡顿，
6 打开任务管理器，7 任务管理器可用，8 恢复响应，9 任务结束。手动标记会有人为延迟。
start_ms 与调试日志 tm_perf 的 UTC 毫秒对照。采集目标间隔 1 秒，实际间隔看相邻时间戳。
空数组或 null 表示没有可用读数。首个磁盘样本没有速率，无传输时没有延迟。
drive 1 为 C 盘、2 为 D 盘。读写单位为字节/秒，transfer_ms 为平均每次传输毫秒数。
backend_pct 汇总听墨后台，defender_pct 汇总系统防护进程，均按全部逻辑处理器折算。
gpu.kind 1 为匹配到的 GTX 1660 SUPER，2 其他 PCI 显卡，3 虚拟或远程显示，0 无法确认。
gpu.id 仅在这次采集中稳定。busy_pct 是最忙引擎的占用，compute_pct 仅含标明计算的引擎。
两个值都按整张卡计，不代表某一进程。采集不保存设备名称、系统标识、路径或进程明细。
#>
param(
    [ValidateRange(1, 3600)][int]$Seconds = 600,
    [ValidateRange(0, 9)][int]$Mark = 0
)

if ($Mark) {
    @{start_ms = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds(); mark = $Mark} |
        ConvertTo-Json -Compress
    return
}

function Read-PerfRows($ClassName, $Filter) {
    $query = @{ClassName = $ClassName; OperationTimeoutSec = 3; ErrorAction = 'Stop'}
    if ($Filter) { $query.Filter = $Filter }
    try { Get-CimInstance @query } catch { return }
}

# 系统按适配器的 LUID 区分引擎与显存。只在内存里关联，绝不按显卡列举顺序推断。
$kinds = @{}
$adapterIds = @{}
$class = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\*'
foreach ($driver in Get-ItemProperty -Path $class -Name AdapterLuid,DriverDesc,MatchingDeviceId -ErrorAction SilentlyContinue) {
    if ($null -eq $driver.AdapterLuid) { continue }
    try {
        $bytes = $driver.AdapterLuid
        if ($bytes -isnot [byte[]]) { $bytes = [BitConverter]::GetBytes([long]$bytes) }
        if ($bytes.Length -ne 8) { continue }
        $key = 'luid_0x{0:x8}_0x{1:x8}' -f [BitConverter]::ToUInt32($bytes, 4), [BitConverter]::ToUInt32($bytes, 0)
    } catch { continue }
    $kind = 0
    if ($driver.DriverDesc -match 'virtual|remote|indirect|mirror|vmware|parsec|虚拟|远程') {
        $kind = 3
    } elseif ($driver.MatchingDeviceId -like 'PCI\VEN_10DE*' -and $driver.DriverDesc -match 'GTX\s+1660\s+SUPER') {
        $kind = 1
    } elseif ($driver.MatchingDeviceId -like 'PCI\VEN_*') {
        $kind = 2
    }
    if ($kinds.ContainsKey($key) -and $kinds[$key] -ne $kind) { $kind = 0 }
    $kinds[$key] = $kind
}

function Read-Graphics {
    $cards = @{}
    $engines = @{}
    $pattern = '(luid_0x[0-9a-f]+_0x[0-9a-f]+)_phys_\d+'
    foreach ($row in Read-PerfRows 'Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory') {
        if ($row.Name -notmatch $pattern) { continue }
        $key = $Matches[0]
        if (-not $adapterIds.ContainsKey($key)) { $adapterIds[$key] = $adapterIds.Count + 1 }
        $cards[$key] = @{
            id = $adapterIds[$key]; kind = [int]$kinds[$Matches[1]]
            dedicated_bytes = $row.DedicatedUsage; shared_bytes = $row.SharedUsage
            busy_pct = $null; compute_pct = $null
        }
    }
    foreach ($row in Read-PerfRows 'Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine') {
        if ($row.Name -notmatch "($pattern)_eng_(\d+)_engtype_(.+)$" -or
            $null -eq $row.UtilizationPercentage) { continue }
        $key = $Matches[1]
        if (-not $cards.ContainsKey($key)) { continue }
        # 同一引擎先跨进程求和，再在各引擎之间取最大值，避免混加不同类型的引擎。
        $engine = $key + '_' + $Matches[3]
        $engines[$engine] += [int]$row.UtilizationPercentage
        $pct = [Math]::Min(100, [int]$engines[$engine])
        $card = $cards[$key]
        $card.busy_pct = [Math]::Max([int]$card.busy_pct, $pct)
        if ($Matches[4] -match 'compute|cuda') {
            $card.compute_pct = [Math]::Max([int]$card.compute_pct, $pct)
        }
    }
    $cards.Values
}

$previous = @{}
function Read-Disks {
    foreach ($disk in Read-PerfRows 'Win32_PerfRawData_PerfDisk_LogicalDisk' "Name='C:' OR Name='D:'") {
        $last = $previous[$disk.Name]
        $previous[$disk.Name] = $disk
        $values = @{
            drive = [int]($disk.Name -eq 'D:') + 1
            queue = $disk.CurrentDiskQueueLength
            read_bps = $null; write_bps = $null; transfer_ms = $null
        }
        if ($last -and $disk.Frequency_PerfTime -gt 0 -and $disk.Timestamp_PerfTime -gt $last.Timestamp_PerfTime) {
            $delta = ($disk.Timestamp_PerfTime - $last.Timestamp_PerfTime) / $disk.Frequency_PerfTime
            if ($null -ne $last.DiskReadBytesPersec -and $disk.DiskReadBytesPersec -ge $last.DiskReadBytesPersec) {
                $values.read_bps = [Math]::Round(($disk.DiskReadBytesPersec - $last.DiskReadBytesPersec) / $delta)
            }
            if ($null -ne $last.DiskWriteBytesPersec -and $disk.DiskWriteBytesPersec -ge $last.DiskWriteBytesPersec) {
                $values.write_bps = [Math]::Round(($disk.DiskWriteBytesPersec - $last.DiskWriteBytesPersec) / $delta)
            }
            $count = $disk.AvgDisksecPerTransfer_Base - $last.AvgDisksecPerTransfer_Base
            if ($count -gt 0 -and $null -ne $last.AvgDisksecPerTransfer -and
                $disk.AvgDisksecPerTransfer -ge $last.AvgDisksecPerTransfer) {
                $ticks = $disk.AvgDisksecPerTransfer - $last.AvgDisksecPerTransfer
                $values.transfer_ms = [Math]::Round($ticks * 1000.0 / $disk.Frequency_PerfTime / $count, 3)
            }
        }
        $values
    }
}

$watch = [Diagnostics.Stopwatch]::StartNew()
while ($watch.Elapsed.TotalSeconds -lt $Seconds) {
    $tick = $watch.ElapsedMilliseconds
    $utc = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    $cores = @(foreach ($cpu in Read-PerfRows 'Win32_PerfFormattedData_PerfOS_Processor') {
        if ($cpu.Name -match '^\d+$') { @{id = [int]$cpu.Name; pct = $cpu.PercentProcessorTime} }
    })
    $memory = Read-PerfRows 'Win32_PerfFormattedData_PerfOS_Memory'
    $processes = Read-PerfRows 'Win32_PerfFormattedData_PerfProc_Process' "Name LIKE 'MsMpEng%' OR Name LIKE 'tingmo-backend%'"
    $loads = @{}
    foreach ($proc in $processes) {
        if (-not $cores.Count -or $null -eq $proc.PercentProcessorTime) { continue }
        $group = if ($proc.Name -like 'MsMpEng*') { 1 } else { 2 }
        $loads[$group] += [double]$proc.PercentProcessorTime / $cores.Count
    }
    $disks = @(Read-Disks)
    $gpu = @(Read-Graphics)
    @{
        start_ms = $utc; collect_ms = $watch.ElapsedMilliseconds - $tick
        cores = $cores; free_mb = $memory.AvailableMBytes; pages_in_s = $memory.PagesInputPersec
        defender_pct = $loads[1]; backend_pct = $loads[2]; disks = $disks; gpu = $gpu
    } | ConvertTo-Json -Compress -Depth 4
    $wait = 1000 - ($watch.ElapsedMilliseconds - $tick)
    if ($wait -gt 0) { Start-Sleep -Milliseconds $wait }
}
