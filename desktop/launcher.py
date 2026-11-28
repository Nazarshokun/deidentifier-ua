"""Desktop launcher: the whole app as one double-clickable program.

One local process serves the built interface and the API on 127.0.0.1 (never
reachable from the network), opens the default browser, and shows a small
window to reopen the page or quit. Settings are fixed for colleagues:
on-device OCR, Ukrainian, PDF only, names-only policy. An optional
`deidentifier.env` in the user's home folder (or next to the app) can enable
a local LLM in LM Studio — see desktop/README.md.

Documents are processed in memory and never written to disk by the app.
"""

import multiprocessing
import os
import socket
import sys
import threading
import webbrowser
from pathlib import Path

APP_NAME = "Deidentifier"

# Content-Security-Policy of the interface, as nginx sends it in the Docker
# deployment (frontend/nginx.conf), so the desktop page is just as locked down.
SPA_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'sha256-ozG+wVMVkF/HnLHsyDc5Ap3TdAznfxbR9vyilq9Sfdo='; "
    "style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; "
    "connect-src 'self'; frame-src 'self' blob:; object-src 'none'; "
    "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
)


def resource_dir() -> Path:
    """Where bundled files live: PyInstaller's unpack dir, or the repo."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent.parent


def _user_config_files() -> list[Path]:
    exe_dir = Path(sys.executable).parent if getattr(sys, "frozen", False) else resource_dir()
    return [Path.home() / "deidentifier.env", exe_dir / "deidentifier.env"]


def log_dir() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Logs" / APP_NAME
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP_NAME / "logs"
    return Path.home() / ".local" / "state" / APP_NAME


def configure_logging() -> None:
    """A rotating log file for debugging. The app logs through its safe logger:
    event names, counts, error types and code locations — never document
    text, file names or exception messages."""
    import logging
    from logging.handlers import RotatingFileHandler

    folder = log_dir()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            folder / "deidentifier.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
        )
    except OSError:
        return
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def configure_environment() -> None:
    """Fixed defaults first; a user's deidentifier.env may override them."""
    base = resource_dir()
    defaults = {
        "APP_ENV": "production",  # no API docs; unsafe settings refuse to start
        "ENV_PATH": str(base / "no-env-file"),  # never pick up a stray .env
        "DETECTORS": "rules",
        "OCR_ENGINE": "local",
        "APP_INPUT_FORMATS": "pdf",
        "DOCUMENT_LANGUAGE": "uk",
        "LLM_RECHECK_ENABLED": "false",
        "APP_MAX_UPLOAD_MB": "100",
        "DISABLE_EXTERNAL_ENDPOINT_WARNING": "false",
    }
    tessdata = base / "tessdata"
    if tessdata.is_dir():
        defaults["TESSERACT_DATA_PATH"] = str(tessdata)
    for key, value in defaults.items():
        os.environ.setdefault(key, value)
    for path in _user_config_files():
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ[key.strip()] = value.strip()


# --- Optional on-device language model ---------------------------------------
#
# When a Gemma model file and llama.cpp's `llama-server` are available, the
# launcher starts the model on this computer (127.0.0.1 only) and enables the
# LLM name detector next to the rules. Nothing is sent anywhere. Without them
# the app runs with rules only, exactly as before.

MODEL_NAMES = ("gemma-4-E4B_q4_0-it.gguf",)


def _model_dirs() -> list[Path]:
    exe_dir = Path(sys.executable).parent if getattr(sys, "frozen", False) else resource_dir()
    return [
        resource_dir() / "models",
        exe_dir / "models",
        Path.home() / "Deidentifier" / "models",
        resource_dir() / "desktop" / "models",
    ]


def find_model() -> Path | None:
    configured = os.environ.get("DEIDENTIFIER_MODEL")
    if configured and Path(configured).is_file():
        return Path(configured)
    for folder in _model_dirs():
        for name in MODEL_NAMES:
            if (folder / name).is_file():
                return folder / name
    return None


def find_llama_server() -> str | None:
    import shutil

    name = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    for candidate in (resource_dir() / "llama" / name, resource_dir() / "desktop" / "llama" / name):
        if candidate.is_file():
            return str(candidate)
    return shutil.which(name)


def start_local_model():
    """Start llama-server with the model; returns (process, port) or None."""
    if os.environ.get("DEIDENTIFIER_LLM", "auto") == "off":
        return None
    model, server = find_model(), find_llama_server()
    if not model or not server:
        return None
    import subprocess
    import time
    import urllib.request

    port = free_port(47816)
    args = [
        server,
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        "8192",
        "--n-gpu-layers",
        "999",
        "--alias",
        "local-gemma",
        "--jinja",
        # Gemma 4 "thinks" before answering by default: slow, and it can spend
        # the whole answer budget on it. Name detection needs a direct answer.
        "--chat-template-kwargs",
        '{"enable_thinking": false}',
        "--no-webui",
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process = subprocess.Popen(
        args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=creationflags
    )
    for _ in range(240):  # loading a 5 GB model can take a while
        if process.poll() is not None:
            return None
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as reply:
                if reply.status == 200:
                    break
        except OSError:
            pass
        time.sleep(0.5)
    else:
        process.terminate()
        return None
    os.environ.update(
        {
            "DETECTORS": "rules,llm",
            "OPENAI_API_BASE": f"http://127.0.0.1:{port}/v1",
            "OPENAI_API_KEY": "local",
            "LLM_MODEL": "local-gemma",
            "LLM_DETECTION_PASSES": "1",
            "LLM_MAX_CONCURRENT_REQUESTS": "1",
            "LLM_CHUNK_CHARS": os.environ.get("LLM_CHUNK_CHARS", "6000"),
        }
    )
    return process, port


def build_app():
    if not getattr(sys, "frozen", False):
        sys.path.insert(0, str(resource_dir()))
    from fastapi.staticfiles import StaticFiles

    from backend.src.main import app

    class SpaFiles(StaticFiles):
        async def get_response(self, path, scope):
            response = await super().get_response(path, scope)
            response.headers["Content-Security-Policy"] = SPA_CSP
            response.headers["X-Frame-Options"] = "DENY"
            return response

    dist = resource_dir() / "frontend_dist"
    if not dist.is_dir():
        dist = resource_dir() / "frontend" / "dist"
    app.mount("/", SpaFiles(directory=dist, html=True), name="spa")
    return app


def free_port(preferred: int = 47815) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return sock.getsockname()[1]
    raise RuntimeError("no free port")


def run_server(app, port: int, ready: threading.Event):
    import uvicorn

    # log_config=None: the app logs to its own file (configure_logging). Uvicorn's
    # default console config fails in a windowed Windows app, which has no
    # console ("Unable to configure formatter 'default'").
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None)
    server = uvicorn.Server(config)

    original = server.startup

    async def startup(*args, **kwargs):
        await original(*args, **kwargs)
        ready.set()

    server.startup = startup
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server


def main() -> None:
    configure_environment()
    configure_logging()
    model = start_local_model()
    app = build_app()
    port = free_port()
    url = f"http://127.0.0.1:{port}/"
    ready = threading.Event()
    server = run_server(app, port, ready)
    ready.wait(timeout=60)
    print(f"{APP_NAME} running at {url} (local model: {'on' if model else 'off'})", flush=True)
    webbrowser.open(url)

    try:
        if os.environ.get("DEIDENTIFIER_HEADLESS") == "1":
            # For automated checks: no window, serve until killed.
            threading.Event().wait()
            return
        show_window(url, server, model_on=bool(model))
    finally:
        if model:
            model[0].terminate()


def open_log_folder() -> None:
    import subprocess

    folder = log_dir()
    folder.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)])
    elif sys.platform == "win32":
        os.startfile(str(folder))  # noqa: S606
    else:
        subprocess.Popen(["xdg-open", str(folder)])


def show_window(url: str, server, model_on: bool = False) -> None:
    import tkinter as tk
    from tkinter import font

    root = tk.Tk()
    root.title(APP_NAME)
    root.geometry("520x170")
    root.resizable(False, False)
    bold = font.Font(size=14, weight="bold")
    tk.Label(root, text="Анонімізатор медичних документів", font=bold).pack(pady=(16, 4))
    tk.Label(root, text="Працює на цьому комп'ютері. Документи нікуди не надсилаються.").pack()
    status = "Локальна модель Gemma: увімкнена" if model_on else "Режим: правила (без моделі)"
    tk.Label(root, text=f"{url}  ·  {status}", fg="#555").pack(pady=(2, 10))
    buttons = tk.Frame(root)
    buttons.pack()

    def quit_app():
        server.should_exit = True
        root.destroy()

    tk.Button(buttons, text="Відкрити", width=12, command=lambda: webbrowser.open(url)).pack(
        side=tk.LEFT, padx=6
    )
    tk.Button(buttons, text="Журнал", width=10, command=open_log_folder).pack(side=tk.LEFT, padx=6)
    tk.Button(buttons, text="Завершити", width=12, command=quit_app).pack(side=tk.LEFT, padx=6)
    root.protocol("WM_DELETE_WINDOW", quit_app)
    if sys.platform == "darwin":
        # Cmd+Q and Dock → Quit go through Tk's Apple-event handler.
        root.createcommand("::tk::mac::Quit", quit_app)
    root.mainloop()
    # The server thread is a daemon; give it a moment to close its socket.
    server.should_exit = True


def ensure_streams() -> None:
    """A windowed (no-console) app has sys.stdout/sys.stderr = None on Windows;
    anything that writes to them would crash. Send them to the null device."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115


if __name__ == "__main__":
    ensure_streams()
    # Required for the OCR helper process in a frozen app.
    multiprocessing.freeze_support()
    main()
