@echo off
setlocal
cd /d "%~dp0"
where cl >nul 2>nul
if errorlevel 1 (
  if not exist "%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" (
    echo Install Visual Studio Build Tools with Desktop development with C++.
    exit /b 1
  )
  for /f "usebackq delims=" %%V in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%%V\VC\Auxiliary\Build\vcvars64.bat" >nul
)
where cl >nul 2>nul
if errorlevel 1 exit /b 1
if /i not "%VSCMD_ARG_TGT_ARCH%"=="x64" (
  echo An x64 Native Tools environment is required.
  exit /b 1
)
if not exist "build" mkdir "build"
cl /nologo /O2 /MD /std:c++17 /EHsc /LD pbf_gpu_sheets.cpp /Fo:build\pbf_gpu_sheets.obj /Fe:pbf_gpu_filmzero.dll /link /IMPLIB:build\pbf_gpu_filmzero.lib d3d11.lib d3dcompiler.lib dxgi.lib
if errorlevel 1 exit /b 1
cl /nologo /O2 /MD /std:c++17 /EHsc /LD filmtest_gpu.cpp /Fo:build\filmtest_gpu.obj /Fe:filmtest_gpu.dll /link /IMPLIB:build\filmtest_gpu.lib d3d11.lib d3dcompiler.lib dxgi.lib
if errorlevel 1 exit /b 1
cl /nologo /O2 /MD /std:c++17 /EHsc /LD pbf_core.cpp /Fo:build\pbf_core.obj /Fe:pbf_core.dll /link /IMPLIB:build\pbf_core.lib
if errorlevel 1 exit /b 1
echo Build complete. Start-Demo.cmd starts Blender with a freshly generated scene.
