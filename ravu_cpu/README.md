# ravu_cpu (LGPL-3.0)

CPU port of the RAVU-Zoom-AR r3 upscaling shader (bjin/mpv-prescalers, LGPL-3.0), used by
Video Upscaler's "Enhanced" engine in CPU mode as `ravu_cpu.dll`.

It is published here because the LGPL requires its source to be available. The rest of the app
is not open source.

- Build (Visual Studio 2022, x64): `build.cmd` produces `ravu_cpu.dll` (OpenMP, vcomp140).
- API (`ravu_cpu.h`): `ravu_api_version() == 1`, `ravu_load(hook_path)`, `ravu_zoom_luma(...)`.
- The filter tables are read at run time from `ravu-zoom-ar-r3.hook`, which the app installs in
  its `shaders` folder.
- To use a modified build, replace `ravu_cpu.dll` in the app folder.
