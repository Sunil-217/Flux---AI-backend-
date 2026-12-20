@echo off
rem Builds dist\Friday\Friday.exe (unsigned; Windows SmartScreen may warn on first run).
cd /d "%~dp0"
if not exist .venv ( py -3 -m venv .venv )
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-dev.txt || exit /b 1
.venv\Scripts\python -m PyInstaller --noconfirm --windowed --name Friday ^
  --exclude-module PySide6.QtWebEngineCore --exclude-module PySide6.QtWebEngineWidgets ^
  --exclude-module PySide6.QtQml --exclude-module PySide6.QtQuick --exclude-module PySide6.Qt3DCore ^
  --collect-submodules keyring.backends --hidden-import keyring.backends.Windows ^
  launcher.py || exit /b 1
echo Built dist\Friday\Friday.exe
