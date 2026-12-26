@echo off
rem Builds BFuzed on Windows: build\bfuzed.exe (the server with its interface, and the terminal), build\bfuzed-engine.exe (the engine) and build\BFuzed Studio.exe.
rem Run it from an "x64 Native Tools Command Prompt for VS 2022", with CUDA 13.1, CMake and Ninja. Studio fetches one small package of Microsoft (WebView2).
rem   build.bat            all three
rem   build.bat server     bfuzed.exe alone: no CUDA needed, half a minute
rem   build.bat engine     bfuzed-engine.exe alone
rem   build.bat studio     BFuzed Studio.exe alone
setlocal
cd /d "%~dp0"
set "WHAT=%~1"
if "%WHAT%"=="" set "WHAT=server engine studio"
for %%w in (%WHAT%) do call :%%w || (echo The build of %%w failed.& exit /b 1)
exit /b 0

:server
cmake -S engine -B build\server -G Ninja -DCMAKE_BUILD_TYPE=Release -DBFUZED_ENGINE=OFF || exit /b 1
cmake --build build\server --target bfuzed || exit /b 1
copy /y "build\server\bfuzed.exe" "build\bfuzed.exe" >nul || exit /b 1
echo Built: %CD%\build\bfuzed.exe
exit /b 0

:engine
cmake -S engine -B build\engine -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
cmake --build build\engine --target bfuzed-engine || exit /b 1
copy /y "build\engine\bfuzed-engine.exe" "build\bfuzed-engine.exe" >nul || exit /b 1
echo Built: %CD%\build\bfuzed-engine.exe
exit /b 0

:studio
cmake -S studio -B build\studio -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
cmake --build build\studio || exit /b 1
copy /y "build\studio\BFuzed Studio.exe" "build\BFuzed Studio.exe" >nul || exit /b 1
echo Built: %CD%\build\BFuzed Studio.exe
exit /b 0
