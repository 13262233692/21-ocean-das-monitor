@echo off
chcp 65001 >nul
echo ===============================================
echo   深海 DAS 监测大屏 - 后端服务启动
echo ===============================================
echo.

cd /d "%~dp0backend"

if not exist ".venv" (
    echo [INFO] 首次运行，正在创建虚拟环境...
    python -m venv .venv
    call .venv\Scripts\activate.bat
    echo [INFO] 正在安装依赖包...
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)

echo [INFO] 启动 FastAPI 服务  (端口 8000)
echo [INFO] 服务地址: http://localhost:8000
echo [INFO] API 文档:  http://localhost:8000/docs
echo.
echo   按 Ctrl+C 停止服务
echo.

uvicorn server:app --host 0.0.0.0 --port 8000 --ws-max-size 16777216 --reload
