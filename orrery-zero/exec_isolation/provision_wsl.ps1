<#
.SYNOPSIS
  Creates the dedicated, locked-down WSL2 distro used by the `wsl` isolation backend (default name orrery-exec).

.DESCRIPTION
  * Imports a pinned Ubuntu rootfs (you supply the file AND its SHA-256; a mismatch aborts).
  * Writes /etc/wsl.conf with interop disabled, no Windows PATH, no drive automount, no fstab mounts and no generated
    resolv.conf, and adds an unprivileged user `orrery` that has no sudo.
  * Installs only the toolchains the multilang eval needs plus bubblewrap. NO runner is installed in the distro: the backend
    sends the host's own runner sources on every call, so the distro has no runner a compromised distro could swap.
  * Clears the interop / append-PATH / drive-mounting flags in the distro's registry entry (the host-side, non-spoofable copy
    of the wsl.conf settings; the backend refuses to run unless they are cleared) and prints the `.wslconfig` memory cap to set.
  * Prints the runner hash to pin in exec_isolation.json (wsl.runner_sha256, computed from the files the host sends).
  It never touches an existing distro: if a distro with the chosen name exists it stops. Every command is addressed with
  `-d <DistroName>`; nothing is run inside any other distro. Run it yourself, once, from an elevated or normal prompt.

.EXAMPLE
  .\provision_wsl.ps1 -RootfsPath D:\images\ubuntu-24.04-wsl-rootfs.tar.gz -RootfsSha256 <hash> -InstallDir D:\wsl\orrery-exec
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [Parameter(Mandatory = $true)][string]$RootfsPath,
    [Parameter(Mandatory = $true)][ValidatePattern('^[0-9a-fA-F]{64}$')][string]$RootfsSha256,
    [Parameter(Mandatory = $true)][string]$InstallDir,
    [ValidatePattern('^[A-Za-z0-9._-]+$')][string]$DistroName = 'orrery-exec',
    [string]$DnsServer = '1.1.1.1',
    [string]$GuestSourceDir = (Join-Path $PSScriptRoot '..\..\orrery\exec_isolation\guest')
)
$ErrorActionPreference = 'Stop'

function Invoke-Wsl {
    param([string[]]$WslArgs)
    $out = & wsl.exe @WslArgs 2>&1
    if ($LASTEXITCODE -ne 0) { throw "wsl.exe $($WslArgs -join ' ') failed ($LASTEXITCODE): $out" }
    return $out
}

function Get-DistroNames {
    $previous = [Console]::OutputEncoding
    [Console]::OutputEncoding = [Text.Encoding]::Unicode
    try { $raw = & wsl.exe -l -q } finally { [Console]::OutputEncoding = $previous }
    return @($raw | ForEach-Object { ([string]$_).Trim([char]0xFEFF).Trim() } | Where-Object { $_ })
}

function Invoke-InDistro {
    param([string]$ShellCommand, [string]$User = 'root')
    Invoke-Wsl -WslArgs @('-d', $DistroName, '-u', $User, '--exec', '/bin/sh', '-c', $ShellCommand)
}

function Write-GuestFile {
    param([string]$Path, [byte[]]$Bytes)
    $b64 = [Convert]::ToBase64String($Bytes)
    Invoke-InDistro ": > '$Path'" | Out-Null
    for ($i = 0; $i -lt $b64.Length; $i += 6000) {
        $chunk = $b64.Substring($i, [Math]::Min(6000, $b64.Length - $i))
        Invoke-InDistro "printf '%s' '$chunk' | base64 -d >> '$Path'" | Out-Null
    }
    Invoke-InDistro "chown root:root '$Path' && chmod 0644 '$Path'" | Out-Null
}

if ($DistroName -match '^(?i)(ubuntu|debian|kali|docker)') { throw "Refusing the distro name '$DistroName': use a dedicated name (default orrery-exec)." }
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) { throw 'wsl.exe is not available.' }
if (-not (Test-Path -LiteralPath $RootfsPath -PathType Leaf)) { throw "Rootfs not found: $RootfsPath" }
$actual = (Get-FileHash -LiteralPath $RootfsPath -Algorithm SHA256).Hash
if ($actual -ne $RootfsSha256.ToUpperInvariant()) { throw "Rootfs SHA-256 mismatch (expected $RootfsSha256, got $actual). Aborting." }
if ((Get-DistroNames) -contains $DistroName) { throw "A distro named '$DistroName' already exists; this script never modifies existing distros." }
$runnerFiles = 'seccomp.py', 'bundle.py', 'jobcore.py', 'linux_runner.py'  # order matters: it is the order the host sends them
foreach ($name in $runnerFiles) {
    if (-not (Test-Path -LiteralPath (Join-Path $GuestSourceDir $name))) { throw "Missing runner file: $name (GuestSourceDir=$GuestSourceDir)" }
}
$others = @(Get-DistroNames)

if (-not $PSCmdlet.ShouldProcess($DistroName, "import $RootfsPath into $InstallDir and install toolchains")) { return }

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
Invoke-Wsl -WslArgs @('--import', $DistroName, $InstallDir, $RootfsPath, '--version', '2') | Out-Null

# 1. lock the distro down before anything else runs in it
$wslConf = @"
[boot]
systemd=false
command=/bin/sh -c 'echo 2 > /proc/sys/kernel/io_uring_disabled'
[interop]
enabled=false
appendWindowsPath=false
[automount]
enabled=false
mountFsTab=false
[network]
generateResolvConf=false
[user]
default=orrery
"@
$confB64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(($wslConf -replace "`r`n", "`n")))
Invoke-InDistro "printf '%s' '$confB64' | base64 -d > /etc/wsl.conf"
# io_uring can create AF_VSOCK sockets in-kernel (IORING_OP_SOCKET) and bypasses the per-job seccomp socket() rule: turn it off
# at every distro start with the [boot] command above (procps/sysctl is not installed, so it writes /proc directly; the self-check
# reports the result). The setting belongs to the WSL2 kernel, so it affects EVERY WSL2 distro on this machine until `wsl --shutdown`.
Invoke-InDistro "rm -f /etc/resolv.conf && printf 'nameserver $DnsServer\n' > /etc/resolv.conf"
Invoke-Wsl -WslArgs @('--terminate', $DistroName) | Out-Null

# 2. unprivileged user without sudo, then the toolchains
Invoke-InDistro "id orrery >/dev/null 2>&1 || useradd -m -s /bin/bash orrery; passwd -l orrery; gpasswd -d orrery sudo 2>/dev/null; true"
$packages = 'bubblewrap python3 bash coreutils git nodejs gcc g++ rustc golang-go default-jdk-headless lua5.4 php-cli ruby'
Invoke-InDistro "export DEBIAN_FRONTEND=noninteractive; apt-get update && apt-get install -y --no-install-recommends $packages && apt-get purge -y sudo 2>/dev/null; apt-get clean; true"
Invoke-InDistro "command -v lua >/dev/null || update-alternatives --install /usr/bin/lua lua /usr/bin/lua5.4 1; true"

# 3. host-side registry flags: interop (1), append Windows PATH (2) and drive mounting (4) must be OFF. wsl.conf says so inside the
#    distro, but the backend trusts only this registry copy (a compromised distro cannot spoof it). Only the entry of THIS distro is changed.
$lxss = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss'
$entry = Get-ChildItem -LiteralPath $lxss | Where-Object { (Get-ItemProperty -LiteralPath $_.PSPath).DistributionName -eq $DistroName } | Select-Object -First 1
if (-not $entry) { throw "Could not find the registry entry of '$DistroName' under $lxss." }
$flags = [int](Get-ItemProperty -LiteralPath $entry.PSPath).Flags
$cleared = $flags -band (-bnot 7)
Set-ItemProperty -LiteralPath $entry.PSPath -Name Flags -Value $cleared -Type DWord
Write-Host "registry Flags of ${DistroName}: $flags -> $cleared (interop, append-PATH and automount cleared)"
Invoke-Wsl -WslArgs @('--terminate', $DistroName) | Out-Null

# 4. pin and next steps. The runner is not installed; the backend verifies the distro (self-check, bubblewrap hardening flags,
#    seccomp and user-namespace probes) with the host's own sources at every batch start.
$hashes = foreach ($name in $runnerFiles) { ,([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes((Join-Path $GuestSourceDir $name)))) }
$all = New-Object System.Collections.Generic.List[byte]
foreach ($digest in $hashes) { $all.AddRange([byte[]]$digest) }
$combined = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($all.ToArray())).Replace('-', '').ToLowerInvariant()
Write-Host "Pin in exec_isolation.json -> wsl.runner_sha256: $combined"
Write-Host 'Verify with:  set ORRERY_WSL_E2E=1 && python -m pytest -p no:cacheprovider orrery/tests/test_exec_isolation_wsl_e2e.py -q -s'
Write-Host ''
Write-Host 'Recommended: cap the WSL2 utility VM so a job cannot starve the host. Add to %UserProfile%\.wslconfig, then run `wsl --shutdown`:'
Write-Host '    [wsl2]'
Write-Host '    memory=8GB'
Write-Host '    processors=4'
Write-Host '    swap=0'
Write-Host '(The cap is shared by ALL WSL2 distros of this user. /tmp and /dev/shm inside jobs are separately limited to 64 MiB each.)'
$now = @(Get-DistroNames)
if ($others.Count -eq 0) {
    Write-Warning "$DistroName is now the only (hence default) distro. The backend refuses the default distro; install or set another default with 'wsl --set-default <name>'."
}
Write-Host "Done. Distro '$DistroName' is ready; set wsl.distro in exec_isolation.json if you used another name."
