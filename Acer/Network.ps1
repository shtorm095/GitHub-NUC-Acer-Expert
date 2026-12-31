#Requires -RunAsAdministrator
param([ValidateSet("lan","usb4")][string]$Link)
$ErrorActionPreference="Stop"
$usb=$Link -eq "usb4"
$prefix=if ($usb) {"10.77.78."} else {"10.77.77."}
$ip=$prefix+"2"
$peer=$prefix+"1"
$exe=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "Acer09.exe")).Path
$adapters=@(Get-NetAdapter | Where-Object {
    $_.Status -eq "Up" -and (($usb -and $_.InterfaceDescription -match '(USB4|Thunderbolt).*(Net|P2P|Peer)') -or
    (!$usb -and $_.Name -eq "Ethernet" -and $_.InterfaceDescription -match 'ASIX AX88179'))
})
if ($adapters.Count -ne 1) {throw "Connect exactly one matching cable adapter. No changes."}
$dev=$adapters[0]
$id=$dev.ifIndex
if (Get-NetRoute -InterfaceIndex $id -DestinationPrefix "0.0.0.0/0" -ErrorAction SilentlyContinue) {throw "Default route on adapter. Stop."}
$all=@(Get-NetIPAddress -AddressFamily IPv4)
if ($all | Where-Object {($_.IPAddress.StartsWith($prefix) -and $_.InterfaceIndex -ne $id) -or
   ($_.InterfaceIndex -eq $id -and $_.IPAddress -notlike '169.254.*' -and ($_.IPAddress -ne $ip -or $_.PrefixLength -ne 30))}) {throw "Conflicting IPv4 configuration."}
if (!($all | Where-Object {$_.IPAddress -eq $ip})) {
    New-NetIPAddress -InterfaceIndex $id -IPAddress $ip -PrefixLength 30 | Out-Null
}
for ($i=0;$i -lt 12;$i++) {
    if (Get-NetIPAddress -IPAddress $ip -InterfaceIndex $id -AddressState Preferred -ErrorAction SilentlyContinue) {break}
    Start-Sleep -Seconds 1
}
if ($i -ge 12) {throw "IP not ready"}
$name="NUC-Expert09-"+$Link
$old=Get-NetFirewallRule -Name $name -ErrorAction SilentlyContinue
if ($old) {
    if ($old.DisplayName -ne $name) {throw "Rule name conflict"}
    Remove-NetFirewallRule -Name $name
}
New-NetFirewallRule -Name $name -DisplayName $name -Program $exe -Action Allow -Direction Inbound -Protocol TCP -LocalPort 50778 -LocalAddress $ip -RemoteAddress $peer -InterfaceAlias $dev.Name -Profile Any | Out-Null
Write-Host "OK" $dev.Name $ip $dev.LinkSpeed
