@echo off
setlocal
if "%~2"=="" (
    echo usage: build-microsoft-oracle.cmd BITNET_SOURCE OUTPUT_EXE 1>&2
    exit /b 2
)
set "BITNET_LLAMA=%~f1\3rdparty\llama.cpp"
set "BITNET_LIB=%~f1\build-static\3rdparty\llama.cpp"
if not defined CLANG_CL set "CLANG_CL=clang-cl.exe"
"%CLANG_CL%" /nologo /std:c++17 /EHsc /MD /O2 /DNDEBUG /I"%BITNET_LLAMA%\include" /I"%BITNET_LLAMA%\ggml\include" /c "%~dp0microsoft-oracle.cpp" /Fo"%~f2.obj"
if errorlevel 1 exit /b 1
"%CLANG_CL%" /nologo "%~f2.obj" "%BITNET_LIB%\src\llama.lib" "%BITNET_LIB%\ggml\src\ggml.lib" "%BITNET_LIB%\ggml\src\ggml-cpu.lib" "%BITNET_LIB%\ggml\src\ggml-base.lib" /Fe"%~f2" /link /INCREMENTAL:NO advapi32.lib
exit /b %errorlevel%
