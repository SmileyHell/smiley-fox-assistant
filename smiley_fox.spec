# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec file for Smiley Fox Assistant (--onedir, --noconsole)."""

import importlib.util
from pathlib import Path
import sys

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

PROJECT_ROOT = Path(SPECPATH).resolve()

# Explicit application assets and Piper voice model (never bundle .env, logs, or usage DB).
datas = [
    (str(PROJECT_ROOT / "assets" / "smiley_fox_icon.ico"), "assets"),
    (str(PROJECT_ROOT / "assets" / "smiley_fox_icon.png"), "assets"),
    (str(PROJECT_ROOT / "models" / "piper" / "en_US-lessac-medium.onnx"), "models/piper"),
    (str(PROJECT_ROOT / "models" / "piper" / "en_US-lessac-medium.onnx.json"), "models/piper"),
]

# Bundle OAuth desktop credentials fallback if present in project root.
_credentials_file = PROJECT_ROOT / "credentials.json"
if _credentials_file.is_file():
    datas.append((str(_credentials_file), "."))

# Collect package data files.
for pkg in (
    "piper_tts",
    "piper",
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "sounddevice",
    "_sounddevice_data",
    "certifi",
    "tzdata",
):
    datas += collect_data_files(pkg)

# Collect dynamic libraries for TTS, Whisper/CTranslate2, ONNX Runtime, and PortAudio.
binaries = []
for pkg in ("piper_tts", "ctranslate2", "onnxruntime", "_sounddevice_data"):
    binaries += collect_dynamic_libs(pkg)

# Collect bundled NVIDIA CUDA 12 runtime DLLs (cublas, cuda_nvrtc) preserving nvidia/*/bin layout.
site_packages_dirs = [Path(sys.prefix) / "Lib" / "site-packages"]
venv_site = PROJECT_ROOT / ".venv" / "Lib" / "site-packages"
if venv_site not in site_packages_dirs:
    site_packages_dirs.append(venv_site)

seen_nvidia_dlls = set()
for sp_dir in site_packages_dirs:
    nvidia_root = sp_dir / "nvidia"
    if not nvidia_root.is_dir():
        continue
    for dll_path in sorted(nvidia_root.glob("*/bin/*.dll")):
        key = str(dll_path.resolve()).lower()
        if key in seen_nvidia_dlls:
            continue
        seen_nvidia_dlls.add(key)
        subpkg = dll_path.parent.parent.name
        binaries.append((str(dll_path), f"nvidia/{subpkg}/bin"))

hiddenimports = [
    "pynput.keyboard._win32",
    "pynput.mouse._win32",
    "PyQt6.QtNetwork",
    "piper",
    "piper_tts",
    "sounddevice",
    "_sounddevice_data",
    "mss",
    "mss.windows",
    "mss.tools",
    "PIL",
    "PIL.Image",
    "sqlite3",
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "pyperclip",
    "google.genai",
    "googleapiclient",
    "googleapiclient.discovery",
    "google_auth_oauthlib.flow",
    "google.auth.transport.requests",
    "google_auth_httplib2",
    "httplib2",
    "httpx2",
    "uritemplate",
    "pydantic",
    "certifi",
    "dotenv",
    "tzdata",
]
if importlib.util.find_spec("httpx") is not None:
    hiddenimports.append("httpx")
hiddenimports += collect_submodules("piper_tts")

excludes = [
    "PyQt6.QtWebEngineWidgets",
    "PyQt6.QtWebEngineCore",
    "PyQt6.QtWebEngineQuick",
    "PyQt6.QtWebChannel",
    "smartflow.fox_avatar",
]

a = Analysis(
    [str(PROJECT_ROOT / "run_smiley_fox.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SmileyFoxAssistant",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(PROJECT_ROOT / "assets" / "smiley_fox_icon.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SmileyFoxAssistant",
)
