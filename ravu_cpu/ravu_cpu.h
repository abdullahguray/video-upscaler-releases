// ravu_cpu - CPU port of the RAVU-Zoom-AR (r3, luma) upscaling shader.
//
// Copyright (C) 2026 Video Upscaler contributors.
// Derived from "ravu-zoom-ar-r3.hook" of mpv-prescalers by bjin
// (https://github.com/bjin/mpv-prescalers, commit b3f0a59d68f33b7162051ea5970a5169558f0ea2),
// which is licensed under the GNU Lesser General Public License v3.0 or later.
//
// This library is free software: you can redistribute it and/or modify it under the terms
// of the GNU Lesser General Public License as published by the Free Software Foundation,
// either version 3 of the License, or (at your option) any later version. It is distributed
// WITHOUT ANY WARRANTY; see the GNU Lesser General Public License for more details
// (LICENSE.txt next to this file, or <https://www.gnu.org/licenses/>).
//
// The application loads this DLL at run time (LoadLibrary); it can be replaced by a
// modified build of this source.
#pragma once
#ifdef RAVU_CPU_BUILD
#define RAVU_API extern "C" __declspec(dllexport)
#else
#define RAVU_API extern "C" __declspec(dllimport)
#endif

// Loads the filter tables (the two //!TEXTURE blocks) from the shader file itself, so the
// GPU and CPU paths use the same weights. UTF-16 path. Returns 0 on success, < 0 on error.
RAVU_API int ravu_load(const wchar_t* hook_path);

// Upscales one luma plane (float, 0..1) from iw x ih to ow x oh (ow >= iw, oh >= ih).
// Strides are in floats. threads <= 0 = all logical processors. Returns 0 on success.
RAVU_API int ravu_zoom_luma(const float* src, int iw, int ih, int src_stride,
                            float* dst, int ow, int oh, int dst_stride, int threads);

// Version of this library's API (currently 1).
RAVU_API int ravu_api_version(void);
