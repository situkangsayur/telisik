"""Command line: ``telisik desktop | serve | check``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LBL = {"ai": "AI-generated", "ai_assisted": "AI-assisted", "human": "Human"}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="telisik", description="Telisik: periksa porsi teks yang dibuat atau disunting AI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("desktop", help="buka aplikasi desktop (jendela native, server lokal privat)")
    s = sub.add_parser("serve", help="jalankan server web")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    c = sub.add_parser("check", help="periksa berkas dari terminal")
    c.add_argument("file", help=".txt/.md/.tex/.pdf/.docx, atau - untuk stdin")
    c.add_argument("--model", default=None)
    c.add_argument("--window", default="default", choices=["default", "medium"])
    c.add_argument("--segments", action="store_true")
    c.add_argument("--json")
    m = sub.add_parser("models", help="daftar model deteksi")
    m.add_argument("--all", action="store_true", help="tampilkan semua model yang dikenal, termasuk yang belum diunduh")
    pl = sub.add_parser("pull", help="unduh bobot sebuah model dari Hugging Face")
    pl.add_argument("model", help="nama model, mis. editlens-v3 (lihat: telisik models --all)")
    a = ap.parse_args(argv)

    if a.cmd == "desktop":
        from .desktop import main as desktop
        desktop()
    elif a.cmd == "serve":
        import os
        import secrets

        import uvicorn
        if a.host not in ("127.0.0.1", "localhost") and not os.environ.get("TELISIK_TOKEN"):
            os.environ["TELISIK_TOKEN"] = secrets.token_urlsafe(18)
            print("Server terbuka ke jaringan; token dibuat untuk sesi ini.", file=sys.stderr)
        if os.environ.get("TELISIK_TOKEN") and a.host not in ("127.0.0.1", "localhost"):
            print(f"Buka: http://{a.host}:{a.port}/#token={os.environ['TELISIK_TOKEN']}", file=sys.stderr)
        uvicorn.run("telisik.server:app", host=a.host, port=a.port)
    elif a.cmd == "models":
        if a.all:
            from .detector import registry_status
            for r in registry_status():
                mark = "✓ siap" if r["available"] else ("· gated, belum punya akses" if r["gated"] else "· belum diunduh")
                print(f"{r['name']:20s} {mark:28s} {', '.join(r['repos'])}")
        else:
            from .detector import available_backends
            av = available_backends()
            if not av:
                print("Belum ada model. Unduh satu dengan: telisik pull editlens-v3", file=sys.stderr)
            for k, v in av.items():
                print(f"{k:20s} {v}")
    elif a.cmd == "pull":
        from .detector import pull
        print(f"Mengunduh {a.model}…", file=sys.stderr)
        for repo in pull(a.model):
            print(f"  selesai: {repo}")
        print("Siap dipakai. Jalankan: telisik models", file=sys.stderr)
    else:
        from .detector import analyze, available_backends
        from .server import extract_text
        text = sys.stdin.read() if a.file == "-" else extract_text(a.file, Path(a.file).read_bytes())
        model = a.model or next(iter(available_backends()))
        r = analyze(text, model, a.window)
        s = r["share"]
        print(f"{r['words']} kata, {len(r['segments'])} segmen, model {r['backend']}, window {a.window}")
        print(f"AI-generated {s['ai']}% | AI-assisted {s['ai_assisted']}% | Human {s['human']}%"
              f"  (skor rata-rata {r['mean_score']:.3f})")
        print(r["verdict"])
        if a.segments:
            for i, g in enumerate(r["segments"], 1):
                raw = f" raw {g['raw']:.4f}" if g.get("raw") is not None else ""
                print(f"{i:3d} {g['score']:.3f}{raw} {LBL[g['label']]:13s} {g['words']:4d} kata  {g['text'][:90]}…")
        if a.json:
            Path(a.json).write_text(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
