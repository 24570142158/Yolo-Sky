@echo off
rem Optional: allow the RTX 3050 to assist CPU on this machine (DXGI adapter 1).
call "%~dp0start-yolo.bat" --gpu-device 1 %*
exit /b %errorlevel%
