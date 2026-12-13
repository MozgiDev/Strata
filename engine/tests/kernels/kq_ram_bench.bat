@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
set E=%~dp0..\..
set Q=%E%\src\quant
set CF=/nologo /c /EHsc /O2 /Ob2 /DNDEBUG /Zi -std:c++20 -MT /DSTRATA_QUANT_X86_TIERS=1 /DSTRATA_SK_X86_TIERS=1 /I%E%\include /I%Q% /I%E%\third_party\ggml
cl %CF% /arch:AVX2 /Foobj\ %E%\src\kernels\cpu\kq_avx2.cpp %E%\src\kernels\cpu\kq_dots_avx2.cpp || exit /b 1
cl %CF% /arch:AVX512 /Foobj\ %E%\src\kernels\cpu\kq_avx512.cpp kq_ram_bench.cpp || exit /b 1
link /nologo /DEBUG /OUT:kq_ram_bench.exe obj\*.obj || exit /b 1
echo BUILD OK
