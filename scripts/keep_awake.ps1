# Keep Windows (including Modern Standby laptops) from sleeping while a
# process is alive. The display may still turn off; the system won't suspend.
#   powershell -File scripts/keep_awake.ps1 -WatchPid 1234
param([Parameter(Mandatory = $true)][int]$WatchPid)

Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]"0x80000000"
$ES_SYSTEM_REQUIRED = [uint32]"0x00000001"

[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null
try {
    while (Get-Process -Id $WatchPid -ErrorAction SilentlyContinue) {
        [Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null
        Start-Sleep -Seconds 30
    }
}
finally {
    [Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
}
