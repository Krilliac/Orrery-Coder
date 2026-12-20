@echo off
setlocal
set "ROOT=%~dp0.."
set "CUDA_VISIBLE_DEVICES="
set "HIP_VISIBLE_DEVICES="
set "ROCR_VISIBLE_DEVICES="
python "%ROOT%\console.py" --device cpu %*
exit /b %ERRORLEVEL%
