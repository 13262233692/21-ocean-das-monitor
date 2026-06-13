@echo off
chcp 65001 >nul
echo ===============================================
echo   深海 DAS 监测大屏 - 一键启动
echo ===============================================
echo.

cd /d "%~dp0"

echo [1/2] 启动后端服务 (端口 8000)...
start "DAS-BACKEND" cmd /k call start-backend.bat

timeout /t 5 /nobreak >nul

echo [2/2] 启动前端服务 (端口 5173)...
start "DAS-FRONTEND" cmd /k call start-frontend.bat

timeout /t 3 /nobreak >nul

echo.
echo ===============================================
echo   启动完成！请在浏览器访问:
echo   http://localhost:5173
echo ===============================================
echo.
pause
