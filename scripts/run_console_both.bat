@echo off
setlocal
set "ROOT=%~dp0.."
python "%ROOT%\console.py" --device both %*
exit /b %ERRORLEVEL%
