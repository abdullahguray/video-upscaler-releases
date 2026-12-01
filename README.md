# Video Upscaler for Windows: installers

This repository publishes **only the installers** of Video Upscaler. The source code is
not published here, except `ravu_cpu/`: the source of the LGPL-3.0 library `ravu_cpu.dll`
that the app ships, published as its license requires.

## Download

Open **[Releases](../../releases/latest)** and download `VideoUpscaler-Setup-<version>.exe`.

**Requirements**
- Windows 10 or 11, 64-bit.
- Offline installer: everything the app needs is inside, and nothing is downloaded during
  installation.

**Updating**
- The installed app checks this page for a newer release when it starts. If there is one,
  it asks you to update and installs it for you.
- Running a newer installer over an older version replaces the old version completely, so
  you do not need to uninstall first.

## Verify the download

Each release lists the installer's SHA-256 checksum. To check your copy in PowerShell:

```powershell
Get-FileHash .\VideoUpscaler-Setup-<version>.exe -Algorithm SHA256
```

The app's own updater runs the installer only if this checksum matches.

## Third-party components

The installer bundles FFmpeg (GPL v3), ncnn (BSD-3-Clause), the 4x Nomos8k SPAN OTF models
by Helaman (CC-BY-4.0), AMD FidelityFX Super Resolution 1 (MIT) and the Microsoft Visual
C++ runtime. Their licenses and source links are installed in the app's `licenses` folder
(`THIRD_PARTY_NOTICES.txt`).
