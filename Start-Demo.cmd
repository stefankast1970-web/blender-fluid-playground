@echo off
setlocal
cd /d "%~dp0"
if not exist "pbf_gpu_filmzero.dll" (
  echo Run build.cmd first, or use the prepared Windows demo package.
  pause
  exit /b 1
)
if defined BLENDER_EXE if exist "%BLENDER_EXE%" goto launch
set "BLENDER_EXE=%ProgramFiles%\Blender Foundation\Blender 4.5\blender.exe"
if exist "%BLENDER_EXE%" goto launch
set "BLENDER_EXE=%ProgramFiles%\Blender Foundation\Blender 5.2\blender.exe"
if exist "%BLENDER_EXE%" goto launch
for /f "delims=" %%B in ('where blender 2^>nul') do set "BLENDER_EXE=%%B"
if exist "%BLENDER_EXE%" goto launch
echo Blender not found. Set BLENDER_EXE to the full blender.exe path.
pause
exit /b 1
:launch
start "Blender Fluid Playground" "%BLENDER_EXE%" --factory-startup --python "%~dp0wasserfall_fluid_sheets.py"
