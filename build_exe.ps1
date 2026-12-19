# Build DriveMind.exe using Windows built-in .NET C# compiler
$csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path $csc)) {
    throw "Built-in .NET compiler not found at $csc"
}

& $csc /nologo /target:winexe /platform:x64 /optimize+ `
    /r:System.Windows.Forms.dll `
    /out:"$PSScriptRoot\DriveMind.exe" `
    "$PSScriptRoot\scripts\DriveMindLauncher.cs"

if ($LASTEXITCODE -ne 0) {
    throw "Build failed with exit code $LASTEXITCODE"
}

Get-Item "$PSScriptRoot\DriveMind.exe" | Select-Object Name, Length, LastWriteTime
