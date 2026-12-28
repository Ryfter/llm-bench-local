# Log what a Windows inference box is doing while a run is going: one CSV row per sample.
# Read-only. GPU numbers come from nvidia-smi; fan speeds and board temperatures come from
# the Alienware WMI interface when the machine has it (other boxes leave those columns empty).
# Sensor and fan ids are reported as numbers because the board does not name them.
# On the Area-51 AAT2250, sensor 1 is the CPU, sensor 6 the GPU, and fan 0x32 is the one tied
# to the CPU sensor alone. The board has no percentage call there, so it is RPM over maximum
# RPM (operation 9), which matched Dell's own app.
#
#   powershell -ExecutionPolicy Bypass -File telemetry.ps1 -Every 10 -Minutes 60 > run.csv
#
# It also stops when the process that started it, or that one's parent, goes away. Over SSH
# that is what ends it: Windows stops the SSH session but leaves the script running.
#
# Reading the Alienware interface needs an administrator session.
param([int]$Every = 10, [int]$Minutes = 60, [int[]]$SensorIds = @(1,2,4,5,6,7,8,9,10),
      [int[]]$FanIds = @(0x32,0x36,0x3A,0x3D,0x3E,0x3F,0x40,0x41),
      [int]$CpuFanId = 0x32, [int]$CpuSensorId = 1,
      [string]$LMStudio = 'http://localhost:1234')

$ErrorActionPreference = 'SilentlyContinue'
$awcc = Get-CimInstance -Namespace root/WMI -ClassName AWCCWmiMethodFunction
$ramTotal = (Get-CimInstance Win32_OperatingSystem).TotalVisibleMemorySize

function Read-Board($op, $id) {
  if (-not $awcc) { return '' }
  $v = (Invoke-CimMethod -InputObject $awcc -MethodName Thermal_Information `
        -Arguments @{ arg2 = [uint32](($id -shl 8) -bor $op) }).argr
  if ($null -eq $v -or $v -eq 4294967295) { '' } else { $v }
}

$cpuFanMax = Read-Board 9 $CpuFanId

$head = 'time,model,gpu_temp_c,gpu_util_pct,vram_used_mb,gpu_power_w,gpu_fan_pct,cpu_load_pct,ram_used_gb'
$head += ',' + (($SensorIds | ForEach-Object { "board_temp${_}_c" }) -join ',')
$head += ',' + (($FanIds | ForEach-Object { 'fan{0:x2}_rpm' -f $_ }) -join ',')
$head += ',cpu_fan_pct,cpu_temp_c'
[Console]::Out.WriteLine($head)

$ancestors = @()
$id = $PID
foreach ($up in 1..2) {
  $id = (Get-CimInstance Win32_Process -Filter "ProcessId=$id").ParentProcessId
  if ($id -and (Get-Process -Id $id)) { $ancestors += $id }
}
function Test-Abandoned { @(Get-Process -Id $ancestors).Count -lt $ancestors.Count }

$end = (Get-Date).AddMinutes($Minutes)
while ((Get-Date) -lt $end -and -not ($ancestors -and (Test-Abandoned))) {
  $started = Get-Date
  $gpu = (& nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.used,power.draw,fan.speed `
          --format=csv,noheader,nounits | Select-Object -First 1) -replace ' ', ''
  if (-not $gpu) { $gpu = ',,,,' }
  # Which model is loaded, so samples can be grouped by model afterwards.
  $loaded = (Invoke-RestMethod "$LMStudio/api/v1/models" -TimeoutSec 3).models |
    Where-Object { $_.loaded_instances } | ForEach-Object { $_.key }
  $cpu = (Get-CimInstance Win32_Processor).LoadPercentage
  $ram = [math]::Round(($ramTotal - (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory) / 1MB, 2)
  $row = @($started.ToString('s'), ($loaded -join '+'), $gpu, $cpu, $ram)
  $row += $SensorIds | ForEach-Object { Read-Board 4 $_ }
  $row += $FanIds | ForEach-Object { Read-Board 5 $_ }
  $rpm = Read-Board 5 $CpuFanId
  $row += if ($rpm -ne '' -and $cpuFanMax -gt 0) { [math]::Round(100 * $rpm / $cpuFanMax) } else { '' }
  $row += Read-Board 4 $CpuSensorId
  [Console]::Out.WriteLine($row -join ',')
  [Console]::Out.Flush()
  $left = $Every - ((Get-Date) - $started).TotalSeconds
  if ($left -gt 0) { Start-Sleep -Milliseconds ([int]($left * 1000)) }
}
