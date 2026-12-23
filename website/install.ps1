<#
.SYNOPSIS
    Zest toolchain installer for Windows (x86_64).

.DESCRIPTION
    Downloads, SHA-256 verifies, and installs the Zest compiler and standard library.
    Compatible with Windows PowerShell 5.1 and PowerShell 7+.

.EXAMPLE
    irm https://zestlang.org/install.ps1 | iex

.NOTES
    Environment variables:
      ZEST_VERSION            Overrides default version (0.2.0)
      ZEST_INSTALL_DIR        Overrides default install directory (%LOCALAPPDATA%\Zest)
      ZEST_NO_MODIFY_PATH=1   Skips adding bin directory to User PATH
      ZEST_RELEASE_BASE_URL   Overrides release download base URL
#>

& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'

    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    if ($PSVersionTable.PSVersion.Major -ge 6 -and -not $IsWindows) {
        throw 'install.ps1 is for Windows only. On Linux or macOS, use install.sh instead.'
    }

    $arch = $env:PROCESSOR_ARCHITECTURE
    if ($env:PROCESSOR_ARCHITEW6432) {
        $arch = $env:PROCESSOR_ARCHITEW6432
    }
    if ($arch -ne 'AMD64' -and $arch -ne 'x86_64') {
        throw "Unsupported Windows architecture '$arch'. Prebuilt Windows binaries currently support x86_64 (AMD64) only."
    }

    $rawVersion = if ($env:ZEST_VERSION) { $env:ZEST_VERSION } else { '0.2.0' }
    if ($rawVersion.StartsWith('zest-')) {
        $version = $rawVersion.Substring(5)
    } elseif ($rawVersion.StartsWith('v')) {
        $version = $rawVersion.Substring(1)
    } else {
        $version = $rawVersion
    }

    if ([string]::IsNullOrWhiteSpace($version) -or ($version -notmatch '^[0-9A-Za-z._+-]+$') -or $version.Contains('..') -or $version.StartsWith('.')) {
        throw "Invalid Zest version '$rawVersion': expected semver characters [0-9A-Za-z._+-]."
    }

    if ($null -ne $env:ZEST_INSTALL_DIR -and $env:ZEST_INSTALL_DIR -ne '') {
        $rawInstallDir = $env:ZEST_INSTALL_DIR
    } elseif ($env:LOCALAPPDATA) {
        $rawInstallDir = Join-Path $env:LOCALAPPDATA 'Zest'
    } elseif ($HOME) {
        $rawInstallDir = Join-Path $HOME '.zest'
    } else {
        throw 'Cannot determine default install directory: LOCALAPPDATA and HOME are unset.'
    }

    $trimmedRaw = $rawInstallDir.Trim()
    $trimmedNoSlash = $trimmedRaw.TrimEnd('\', '/')
    if ([string]::IsNullOrWhiteSpace($trimmedRaw) -or $trimmedNoSlash -eq '' -or $trimmedNoSlash -eq '.' -or $trimmedNoSlash -eq '..') {
        throw "Invalid install directory '$rawInstallDir': cannot be empty, '.', or '..'."
    }

    $installDir = [System.IO.Path]::GetFullPath($trimmedRaw).TrimEnd('\', '/')
    if ([string]::IsNullOrWhiteSpace($installDir)) {
        throw 'Invalid install directory: cannot be empty or a drive root.'
    }

    $pathRoot = [System.IO.Path]::GetPathRoot($installDir)
    if ($pathRoot -and $installDir.Equals($pathRoot.TrimEnd('\', '/'), [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Invalid install directory '$installDir': cannot be a filesystem root."
    }

    foreach ($protected in @($env:USERPROFILE, $HOME)) {
        if (-not [string]::IsNullOrWhiteSpace($protected)) {
            $canonProtected = [System.IO.Path]::GetFullPath($protected).TrimEnd('\', '/')
            if ($installDir.Equals($canonProtected, [System.StringComparison]::OrdinalIgnoreCase)) {
                throw "Invalid install directory '$installDir': cannot be the user profile directory."
            }
        }
    }

    $releaseBaseUrl = if ($env:ZEST_RELEASE_BASE_URL) { $env:ZEST_RELEASE_BASE_URL.TrimEnd('/') } else { 'https://github.com/phildrip/zest/releases/download' }
    $target = 'x86_64-windows'
    $archiveName = "zest-$version-$target.zip"
    $sumsName = "SHA256SUMS-$target.txt"
    $releaseUrl = "$releaseBaseUrl/zest-$version"

    $tempDir = Join-Path ([System.IO.Path]::GetTempPath()) ('zest-install-' + [System.Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tempDir -Force | Out-Null

    $parentDir = Split-Path -Path $installDir -Parent
    if ($parentDir -and -not (Test-Path $parentDir)) {
        New-Item -ItemType Directory -Path $parentDir -Force | Out-Null
    }
    $stageDir = Join-Path $parentDir ('.zest-stage-' + [System.Guid]::NewGuid().ToString('N'))

    try {
        $archivePath = Join-Path $tempDir $archiveName
        $sumsPath = Join-Path $tempDir $sumsName

        Write-Host "Downloading Zest $version ($target)..."
        Invoke-WebRequest -UseBasicParsing -Uri "$releaseUrl/$archiveName" -OutFile $archivePath
        Invoke-WebRequest -UseBasicParsing -Uri "$releaseUrl/$sumsName" -OutFile $sumsPath

        Write-Host 'Verifying SHA-256 checksum...'
        $expectedHash = $null
        foreach ($line in (Get-Content -Path $sumsPath)) {
            $trimmed = $line.Trim()
            if (-not $trimmed) { continue }
            if ($trimmed -match '^([0-9A-Fa-f]{64})\s+\*?(.+)$') {
                $candidateHash = $Matches[1]
                $candidateFile = $Matches[2].Trim()
                if ($candidateFile -eq $archiveName) {
                    $expectedHash = $candidateHash
                    break
                }
            }
        }

        if (-not $expectedHash) {
            throw "No SHA-256 checksum entry found for '$archiveName' in $sumsName."
        }

        $actualHash = (Get-FileHash -Path $archivePath -Algorithm SHA256).Hash
        if (-not $actualHash.Equals($expectedHash, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "SHA-256 checksum mismatch for $archiveName (expected $expectedHash, got $actualHash)."
        }

        New-Item -ItemType Directory -Path $stageDir -Force | Out-Null
        Expand-Archive -Path $archivePath -DestinationPath $stageDir -Force

        $nestedRoot = Join-Path $stageDir "zest-$version-$target"
        if (Test-Path (Join-Path $nestedRoot 'bin\zest.exe')) {
            $sourceRoot = $nestedRoot
        } elseif (Test-Path (Join-Path $stageDir 'bin\zest.exe')) {
            $sourceRoot = $stageDir
        } else {
            throw 'Extracted archive is missing bin\zest.exe.'
        }

        $backupDir = $null
        try {
            if (Test-Path $installDir) {
                $backupDir = Join-Path $parentDir ('.zest-backup-' + [System.Guid]::NewGuid().ToString('N'))
                Move-Item -Path $installDir -Destination $backupDir
            }

            Move-Item -Path $sourceRoot -Destination $installDir
        } catch {
            if ($backupDir -and (Test-Path $backupDir) -and -not (Test-Path $installDir)) {
                Move-Item -Path $backupDir -Destination $installDir -ErrorAction SilentlyContinue
            }
            throw
        }

        if ($backupDir -and (Test-Path $backupDir)) {
            try {
                Remove-Item -Path $backupDir -Recurse -Force
            } catch {
                Write-Warning "Could not remove backup directory '$backupDir': $_"
            }
        }

        $binDir = Join-Path $installDir 'bin'
        $zestExe = Join-Path $binDir 'zest.exe'
        $installedVersion = & $zestExe version
        if ($LASTEXITCODE -ne 0) {
            throw "Installed zest.exe failed version check (exit code $LASTEXITCODE)."
        }
        Write-Host "Installed $installedVersion to $installDir"

        if ($env:ZEST_NO_MODIFY_PATH -ne '1') {
            $envKey = $null
            try {
                $envKey = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $true)
                if ($null -eq $envKey) {
                    $envKey = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
                }
                $userPath = $envKey.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
                $valueKind = [Microsoft.Win32.RegistryValueKind]::String
                try {
                    $valueKind = $envKey.GetValueKind('Path')
                } catch {
                    $valueKind = [Microsoft.Win32.RegistryValueKind]::String
                }

                $entries = @()
                if ($userPath) {
                    $entries = @($userPath -split ';' | Where-Object { $_ -and $_.Trim() -ne '' })
                }

                $alreadyInUserPath = $false
                foreach ($entry in $entries) {
                    if ($entry.TrimEnd('\').Equals($binDir.TrimEnd('\'), [System.StringComparison]::OrdinalIgnoreCase)) {
                        $alreadyInUserPath = $true
                        break
                    }
                }

                if (-not $alreadyInUserPath) {
                    $newUserPath = if ($entries.Count -gt 0) { ($entries -join ';') + ';' + $binDir } else { $binDir }
                    if ($valueKind -ne [Microsoft.Win32.RegistryValueKind]::ExpandString -and $newUserPath.Contains('%')) {
                        $valueKind = [Microsoft.Win32.RegistryValueKind]::ExpandString
                    }
                    $envKey.SetValue('Path', $newUserPath, $valueKind)
                    Write-Host "Added $binDir to User PATH"

                    try {
                        if (-not ('ZestInstaller.NativeMethods' -as [type])) {
                            Add-Type -Namespace 'ZestInstaller' -Name 'NativeMethods' -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("user32.dll", SetLastError = true, CharSet = System.Runtime.InteropServices.CharSet.Auto)]
public static extern System.IntPtr SendMessageTimeout(
    System.IntPtr hWnd, uint Msg, System.UIntPtr wParam, string lParam,
    uint fuFlags, uint uTimeout, out System.UIntPtr lpdwResult);
'@
                        }
                        $result = [System.UIntPtr]::Zero
                        [void][ZestInstaller.NativeMethods]::SendMessageTimeout(
                            [System.IntPtr]0xffff, 0x001A, [System.UIntPtr]::Zero, 'Environment', 2, 5000, [ref]$result)
                    } catch {
                    }
                }
            } finally {
                if ($envKey) {
                    $envKey.Close()
                }
            }

            $sessionEntries = @()
            if ($env:PATH) {
                $sessionEntries = @($env:PATH -split ';' | Where-Object { $_ -and $_.Trim() -ne '' })
            }
            $alreadyInSession = $false
            foreach ($entry in $sessionEntries) {
                if ($entry.TrimEnd('\').Equals($binDir.TrimEnd('\'), [System.StringComparison]::OrdinalIgnoreCase)) {
                    $alreadyInSession = $true
                    break
                }
            }
            if (-not $alreadyInSession) {
                if ($env:PATH) {
                    $env:PATH = "$binDir;$env:PATH"
                } else {
                    $env:PATH = $binDir
                }
            }
        }
    } finally {
        if (Test-Path $stageDir) {
            Remove-Item -Path $stageDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        if (Test-Path $tempDir) {
            Remove-Item -Path $tempDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}
