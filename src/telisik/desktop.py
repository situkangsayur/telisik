"""Telisik desktop: a native window around a private local server.

The server binds to 127.0.0.1 on a free port with a random per-session token, so the text
never leaves the machine and other local users cannot use the API. The window uses
pywebview (WebKitGTK on Linux, WebView2 on Windows, WKWebView on macOS); without it, the app
opens in a browser window in app mode.
"""
from __future__ import annotations

import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
import webbrowser


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_server(port: int) -> threading.Thread:
    import uvicorn

    from .server import app

    cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    th = threading.Thread(target=uvicorn.Server(cfg).run, daemon=True)
    th.start()
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/info", timeout=0.2)
            break
        except Exception:
            time.sleep(0.1)
    return th


def main() -> None:
    os.environ.setdefault("TELISIK_TOKEN", secrets.token_urlsafe(24))
    port = _free_port()
    th = _start_server(port)
    url = f"http://127.0.0.1:{port}/#token={os.environ['TELISIK_TOKEN']}"
    try:
        import webview

        webview.create_window("Telisik", url, width=1280, height=860, min_size=(900, 600))
        webview.start()
        return
    except ImportError:
        pass
    for browser in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "brave-browser"):
        exe = shutil.which(browser)
        if exe:
            subprocess.Popen([exe, f"--app={url}", "--new-window"])
            break
    else:
        webbrowser.open(url)
    print(f"Telisik berjalan di {url.split('#')[0]} (tekan Ctrl+C untuk berhenti)")
    try:
        th.join()
    except KeyboardInterrupt:
        pass
