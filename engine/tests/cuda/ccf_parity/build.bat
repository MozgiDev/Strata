@echo off
rem STRATA_CCF parity + timing (see ccf_parity.cu). Builds from this folder into .\out, with the engine's own kernel sources:
rem ref_a.cu (copy_rows_from_mapped, no fast-math, as the engine builds elementwise.cu) and ref_b.cu (moe_hit_add + combine_k10_vec4,
rem --use_fast_math, as the engine builds s2_expert_grouped.cu and native_moe.cu), against src\kernels\cuda\combine_mapped.cu (--use_fast_math).
rem Needs: MSVC 2022, CUDA 12.x in CUDA_PATH (default below), and a configured engine build for the strata_geometry header
rem (argument 1: that build folder; default <tree>\build-q4lite, else <tree>\build-q4lite-dev).
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if "%CUDA_PATH%"=="" set "CUDA_PATH=C:\dev\llm\edge0\cuda-12.9.1"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "T=%~dp0..\..\..\.."
set "G=%~1"
if "%G%"=="" set "G=%T%\build-q4lite"
if not exist "%G%\strata_geometry" set "G=%T%\build-q4lite-dev"
if not exist "%G%\strata_geometry" (echo no strata_geometry header: configure the engine first or pass its build folder as argument 1 & exit /b 1)
set "INC=-I%G%\strata_geometry -I%T%\engine\include"
set "O=%~dp0build"
if not exist "%O%" mkdir "%O%"
nvcc -std=c++17 -O3 -arch=sm_61 %INC% -c "%~dp0ref_a.cu" -o "%O%\ref_a.obj" || exit /b 1
nvcc -std=c++17 -O3 -arch=sm_61 --use_fast_math %INC% -c "%~dp0ref_b.cu" -o "%O%\ref_b.obj" || exit /b 1
nvcc -std=c++17 -O3 -arch=sm_61 --use_fast_math %INC% -c "%T%\engine\src\kernels\cuda\combine_mapped.cu" -o "%O%\combine_mapped.obj" || exit /b 1
nvcc -std=c++17 -O3 -arch=sm_61 %INC% "%~dp0ccf_parity.cu" "%O%\ref_a.obj" "%O%\ref_b.obj" "%O%\combine_mapped.obj" -o "%O%\ccf_parity.exe" || exit /b 1
echo BUILD OK: %O%\ccf_parity.exe
