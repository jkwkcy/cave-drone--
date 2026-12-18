@echo off
chcp 65001 >nul
rem Double-click launcher: activates the cave-drone env and runs the sim from a menu.
cd /d "%~dp0"
call "%USERPROFILE%\miniforge3\condabin\conda.bat" activate cave-drone
if errorlevel 1 (
  echo [오류] cave-drone 환경을 켜지 못했습니다. README 1장 설치를 먼저 하세요.
  pause
  exit /b 1
)

:menu
cls
echo ==========================================
echo         Cave Drone Sim 실행기
echo ==========================================
echo   1. 기본 실행 (드론 3대 탐사)
echo   2. 텀 프로젝트 데모 보기 (vDEMO, rescue_easy)
echo   3. 키보드로 직접 날리기 (rescue_easy)
echo   4. 내 에이전트 실행 (agents\정광웅_권순수.py, rescue_easy)
echo   5. 내 에이전트 결과만 보기 (화면 없이, 빠름)
echo      4, 5번 결과는 runs 폴더에 team_날짜_시간.json 으로 저장됩니다
echo   6. 설치 확인
echo   0. 끝내기
echo ------------------------------------------
echo  끝낼 때는 이 창에서 Ctrl+C 를 누르세요.
echo  "일괄 작업을 끝내시겠습니까?" 가 나오면 N 을 누르면 메뉴로 돌아옵니다.
echo ==========================================
set "choice="
echo 번호를 입력하고 Enter 를 누르세요.
set /p "choice=> "

rem Viewer runs open the browser themselves once the server is up, with the light layout
rem (no small inset view), because the page does not reconnect if it loads too early.
set "RUN=python -m cavesim.run --no-browser --wait"
set "EASY=--map rescue_easy --drones 1 --lidar lite"
rem Team runs save the flown trails and the score to runs/team_<date>_<time>.json
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "TS=%%t"
set "REC=--record runs/team_%TS%.json"
if "%choice%"=="1" call :viewer && %RUN%
if "%choice%"=="2" call :viewer && %RUN% --agent agents.planner %EASY%
if "%choice%"=="3" call :viewer && %RUN% --agent agents.manual %EASY%
if "%choice%"=="4" call :viewer && %RUN% --agent agents.정광웅_권순수 %EASY% %REC%
if "%choice%"=="5" python -m cavesim.run --agent agents.정광웅_권순수 %EASY% --headless %REC%
if "%choice%"=="6" python -m cavesim.check
if "%choice%"=="0" exit /b 0
pause
goto menu

:viewer
rem A simulator left running from an earlier run still holds the viewer ports: the browser
rem would show that old run and the new one could not start.
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8000,8765 -State Listen -ErrorAction SilentlyContinue) { exit 1 }" <nul
if errorlevel 1 (
  echo.
  echo [안내] 전에 실행한 시뮬레이터가 아직 켜져 있어서 새로 시작할 수 없습니다.
  echo        그 검은 창에서 Ctrl+C 로 끄거나, 작업 관리자에서 python.exe 를 끝낸 뒤 다시 고르세요.
  exit /b 1
)
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "while ($true) { try { (New-Object Net.Sockets.TcpClient('127.0.0.1', 8765)).Close(); break } catch { Start-Sleep 1 } }; Start-Process 'http://localhost:8000/viewer/?ws=8765&inset=off'"
exit /b 0
