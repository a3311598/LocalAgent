@echo off
cd /d "%~dp0"
set PORT=%LOCALAGENT_PORT%
if "%PORT%"=="" set PORT=8765
python -c "import numpy" 2>nul
if errorlevel 1 (
  echo [LocalAgent] 缺少 numpy，请先执行: pip install numpy
  pause
  exit /b 1
)
python -c "import json,sys,urllib.request; d=json.loads(urllib.request.urlopen(sys.argv[1],timeout=1.5).read().decode('utf-8')); sys.exit(0 if d.get('name')=='LocalAgent' else 1)" "http://127.0.0.1:%PORT%/v1/runtime/info" 2>nul
if not errorlevel 1 (
  echo [LocalAgent] 已在运行: http://127.0.0.1:%PORT%
  echo 已打开浏览器，无需重复启动
  start "" "http://127.0.0.1:%PORT%"
  exit /b 0
)
start "" "http://127.0.0.1:%PORT%"
python -m runtime.server
if errorlevel 1 (
  echo [LocalAgent] 启动失败：端口 %PORT% 可能被其他程序占用，可设置 LOCALAGENT_PORT 换端口
  pause
  exit /b 1
)
pause
