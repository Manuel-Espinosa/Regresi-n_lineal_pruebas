"""Servidor local de la interfaz web. Solo usa la biblioteca estándar.

python scripts/servidor.py [--puerto 8000]
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Manejador(SimpleHTTPRequestHandler):
    # En algunos Windows el registro sirve .js como texto y el navegador rechaza los módulos.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".css": "text/css", ".wgsl": "text/plain; charset=utf-8"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--puerto", type=int, default=8000)
    p.add_argument("--host", default="127.0.0.1")
    args = p.parse_args()
    raiz = Path(__file__).resolve().parent.parent
    servidor = ThreadingHTTPServer((args.host, args.puerto), partial(Manejador, directory=str(raiz)))
    print(f"Abre http://localhost:{args.puerto}/web/  (Ctrl+C para salir)", flush=True)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
