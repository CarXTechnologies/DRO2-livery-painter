"""
Run by Setup.exe with the embedded Python after the program files are copied:
installs the downloaded libraries (no internet access here), checks that they import and writes a marker,
so that reinstalling / updating the program with the same libraries skips the 2 GB download.

  python\\python.exe setup_deps.py --wheels <folder with .whl> --variant cu130 --lock-id <id> --log <file>
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = Path(sys.executable).parent
SITE = PY / "Lib" / "site-packages"
MARKER = PY / "libraries.txt"
FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wheels", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--lock-id", required=True)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    log = open(a.log, "a", encoding="utf-8")

    def run(cmd):
        log.write(time.strftime("\n%H:%M:%S > ") + " ".join(cmd) + "\n")
        log.flush()
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=FLAGS).returncode

    MARKER.unlink(missing_ok=True)
    pip = [str(PY / "python.exe"), str(PY / "pip.whl") + "/pip", "install", "--no-index", "--find-links", a.wheels,
           "--no-warn-script-location", "--disable-pip-version-check", "--no-cache-dir", "--upgrade"]
    if run(pip + ["torch", "numpy", "pillow", "PySide6_Essentials"]) != 0:
        return 2
    # PyTorch needs the Microsoft C++ runtime; PySide6 ships it - put it next to python.exe so a PC without the
    # "Visual C++ Redistributable" works too
    for dll in (SITE / "shiboken6").glob("*.dll"):
        if dll.name.lower().startswith(("msvcp140", "vcomp140", "concrt140", "vcruntime140")) and not (PY / dll.name).exists():
            shutil.copy2(dll, PY / dll.name)
    check = ("import numpy, PIL, torch; from PySide6 import QtWidgets, QtSvg; "
             "print('torch', torch.__version__, 'cuda', torch.cuda.is_available())")
    if run([str(PY / "python.exe"), "-c", check]) != 0:
        return 3
    MARKER.write_text(f"{a.variant}|{a.lock_id}\n", encoding="utf-8")
    log.write("\nOK\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
