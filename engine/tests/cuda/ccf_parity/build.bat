@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set PATH=C:\dev\llm\edge0\cuda-12.9.1\bin;%PATH%
set D=%~dp0..\..\..\..
set INC=-I%D%\build-q4lite\strata_geometry -I%D%\engine\include
cd /d %D%\build-agents\verify-fusion
nvcc -std=c++17 -O3 -arch=sm_61 %INC% -c ref_a.cu -o ref_a.obj || exit /b 1
nvcc -std=c++17 -O3 -arch=sm_61 --use_fast_math %INC% -c ref_b.cu -o ref_b.obj || exit /b 1
nvcc -std=c++17 -O3 -arch=sm_61 --use_fast_math %INC% -c %D%\engine\src\kernels\cuda\combine_mapped.cu -o combine_mapped.obj || exit /b 1
nvcc -std=c++17 -O3 -arch=sm_61 %INC% ccf_parity.cu ref_a.obj ref_b.obj combine_mapped.obj -o ccf_parity.exe || exit /b 1
echo BUILD OK
