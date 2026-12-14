param(
    [Parameter(Mandatory)] [string] $OutputCsv,
    [Parameter(Mandatory)] [string] $StopAfterFile,
    [int] $IntervalSeconds = 15
)

Add-Type -AssemblyName System.Windows.Forms
if (Test-Path -LiteralPath $OutputCsv) { throw "Existing observation log: $OutputCsv" }
do {
    $observed = [Windows.Forms.SystemInformation]::PowerStatus
    [pscustomobject]@{
        local_time = Get-Date -Format o
        power_line = $observed.PowerLineStatus.ToString()
        battery_charge_status = $observed.BatteryChargeStatus.ToString()
        battery_percent = [math]::Round(100 * $observed.BatteryLifePercent, 1)
    } | Export-Csv -NoTypeInformation -Encoding utf8 -Append -Path $OutputCsv
    if (Test-Path -LiteralPath $StopAfterFile) { break }
    Start-Sleep -Seconds $IntervalSeconds
} while ($true)
