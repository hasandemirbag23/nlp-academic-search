#!/usr/bin/env python3
"""TRDizin PDF proxy — tıklanınca taze imzalı URL'ye yönlendirir.

  http://127.0.0.1:8766/pdf/{yayin_id}
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import trdizin_links

HOST, PORT = "127.0.0.1", 8766


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"[pdf_proxy] {self.address_string()} {fmt % args}", flush=True)

    def do_HEAD(self) -> None:
        self._handle(body=False)

    def do_GET(self) -> None:
        self._handle(body=True)

    def _handle(self, body: bool) -> None:
        path = urlparse(self.path).path
        if path in {"/", "/health"}:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            if body:
                self.wfile.write(b"ok")
            return

        if not path.startswith("/pdf/"):
            self.send_error(404, "Not found")
            return

        yayin_id = unquote(path[len("/pdf/") :].strip("/"))
        if not yayin_id:
            self.send_error(400, "yayin_id gerekli")
            return

        try:
            url = trdizin_links.resolve_pdf_url(yayin_id)
        except Exception as exc:
            self.send_error(502, f"TRDizin hata: {exc}")
            return

        if not url:
            detail = trdizin_links.detail_url(yayin_id)
            if detail:
                self.send_response(302)
                self.send_header("Location", detail)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            self.send_error(404, "PDF yok")
            return

        self.send_response(302)
        self.send_header("Location", url)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()


def main() -> None:
    # imzalı URL cache'ini temizle (eski davranış kalıntısı)
    if hasattr(trdizin_links, "lookup_pdf_id"):
        trdizin_links.lookup_pdf_id.cache_clear()
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"PDF proxy http://{HOST}:{PORT}/pdf/{{yayin_id}}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
