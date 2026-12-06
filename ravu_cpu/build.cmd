@echo off
REM Build ravu_cpu.dll (LGPL-3.0, CPU port of RAVU-Zoom-AR r3). MSVC x64, OpenMP (vcomp140).
setlocal
if "%VCVARS%"=="" set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul || (echo [build] vcvars64 not found & exit /b 1)
set "OUTDIR=%~dp0..\build"
if not exist "%OUTDIR%" mkdir "%OUTDIR%"
cl /nologo /O2 /fp:precise /EHsc /std:c++17 /MD /W4 /permissive- /sdl /guard:cf /openmp /LD "%~dp0ravu_cpu.cpp" /Fe:"%OUTDIR%\ravu_cpu.dll" /Fo:"%OUTDIR%\\" /link /guard:cf /NOIMPLIB /NOEXP || (echo [build] ravu_cpu FAILED & exit /b 1)
echo [build] OK -^> %OUTDIR%\ravu_cpu.dll
endlocal
