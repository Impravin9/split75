@echo off
setlocal
python "%~dp0" %*
if errorlevel 1 (
  echo.
  echo Split75 exited with an error. Read the message above.
  pause
)
