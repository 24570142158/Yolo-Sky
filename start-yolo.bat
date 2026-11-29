@echo off
setlocal
set "launcher=D:\Program_Files\Anaconda\condabin\conda.bat"
if not exist "%launcher%" set "launcher=conda.bat"
call "%launcher%" activate yolo-sky
if errorlevel 1 goto failed
python "%~dp0realtime.py" %*
if errorlevel 1 goto failed
exit /b 0

:failed
echo Failed to start or run YOLO. See the error above.
pause
exit /b 1
