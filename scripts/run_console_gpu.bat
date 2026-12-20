@echo off
setlocal
set "ROOT=%~dp0.."
python "%ROOT%\console.py" --device gpu %*
exit /b %ERRORLEVEL%
