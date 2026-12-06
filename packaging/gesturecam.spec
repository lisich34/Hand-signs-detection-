# PyInstaller recipe: pyinstaller packaging/gesturecam.spec
# Run main3.py once first, so that both models are in models/.
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).parent
datas, binaries, hiddenimports = collect_all("mediapipe")
for model in ("hand_landmarker.task", "naruto_yolox_nano.onnx"):
    datas.append((str(ROOT / "models" / model), "models"))

analysis = Analysis(
    [str(ROOT / "packaging" / "app.py")],
    pathex=[str(ROOT)],
    datas=datas,
    binaries=binaries,
    hiddenimports=hiddenimports,
    excludes=["tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "IPython", "pytest"],
)
exe = EXE(
    PYZ(analysis.pure),
    analysis.scripts,
    exclude_binaries=True,
    name="GestureCam",
    icon=str(ROOT / "packaging" / "gesturecam.ico"),
    console=False,
    upx=False,
)
COLLECT(exe, analysis.binaries, analysis.datas, name="GestureCam", upx=False)
