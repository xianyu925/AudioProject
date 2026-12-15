@echo off
cd /d "%~dp0"
title YingMusic Studio - Local
echo Open http://127.0.0.1:7861 after startup. Keep this window open.
python -B -u demo/app.py %*
pause
