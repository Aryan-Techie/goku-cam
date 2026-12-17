"""Build Goku Cam with PyInstaller for the current OS. Usage: python build.py"""
import os
import subprocess
import sys

sep = os.pathsep  # ';' on Windows, ':' on macOS/Linux
cmd = [
    sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
    "--name", "GokuCam",
    "--collect-all", "mediapipe",
    "--add-data", f"models{sep}models",
    "--add-data", f"assets{sep}assets",
    "crow_vanish.py",
]
subprocess.check_call(cmd)
print("Built: dist/GokuCam")
