@echo off
chcp 65001 >nul
echo ===============================================
echo   深海 DAS 监测大屏 - 前端服务启动
echo ===============================================
echo.

cd /d "%~dp0frontend"

if not exist "node_modules" (
    echo [INFO] 首次运行，正在安装前端依赖...
    call npm install
)

echo [INFO] 启动 Vite 开发服务器 (端口 5173)
echo [INFO] 访问地址: http://localhost:5173
echo.
echo   按 Ctrl+C 停止服务
echo.

call npm run dev
