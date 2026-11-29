# PyInstaller spec: the Deidentifier desktop app (macOS .app / Windows folder).
# Build: see desktop/README.md. Run from the repository root.
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = Path(SPECPATH).parent
datas = [
    (str(ROOT / "frontend" / "dist"), "frontend_dist"),
    (str(ROOT / "backend" / "src" / "utils" / "data"), "backend/src/utils/data"),
]
binaries = []
hiddenimports = collect_submodules("backend") + collect_submodules("uvicorn")

for package in ("pymupdf", "pymupdf_fonts", "pypdfium2", "pypdfium2_raw", "reportlab", "pypdf"):
    d, b, h = collect_all(package)
    datas += d
    binaries += b
    hiddenimports += h

if sys.platform == "darwin":
    for package in ("ocrmac",):
        d, b, h = collect_all(package)
        datas += d
        binaries += b
        hiddenimports += h
    hiddenimports += ["Vision", "Quartz", "Foundation", "AppKit", "objc"]
else:
    # RapidOCR (+ its Cyrillic model, fetched into the package at build time)
    # reads the dark or uneven scans Tesseract cannot.
    for package in ("tesserocr", "rapidocr", "onnxruntime"):
        d, b, h = collect_all(package)
        datas += d
        binaries += b
        hiddenimports += h
    tessdata = ROOT / "desktop" / "tessdata"
    if tessdata.is_dir():
        datas.append((str(tessdata), "tessdata"))

a = Analysis(
    [str(ROOT / "desktop" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["pytest", "IPython", "matplotlib", "pandas", "torch"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Deidentifier",
    console=False,
    disable_windowed_traceback=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Deidentifier")
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Deidentifier.app",
        bundle_identifier="local.deidentifier.desktop",
        info_plist={
            "CFBundleDisplayName": "Deidentifier",
            "CFBundleShortVersionString": "0.6.0",
            "LSMinimumSystemVersion": "13.0",
            "NSHighResolutionCapable": True,
        },
    )
