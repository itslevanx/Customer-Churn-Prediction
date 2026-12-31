"""Servidor local de la demo, solo accesible desde loopback y sin servicios externos."""
from __future__ import annotations
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from churn.model import fit, explain
from churn.schema import FIELDS

ROOT = Path(__file__).resolve().parent
ASSETS = {'/': ('index.html','text/html; charset=utf-8'), '/app.js':('app.js','text/javascript; charset=utf-8'), '/style.css':('style.css','text/css; charset=utf-8')}
MAX_BODY = 8192


def create_server(port=8765, bind="127.0.0.1"):
    model, background, threshold, report, data = fit()
    csv_bytes = data.to_csv(index=False).encode('utf-8')

    class Handler(BaseHTTPRequestHandler):
        def bytes_response(self, data, content_type, status=200, extra=None):
            self.send_response(status)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(data)))
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
            self.send_header('Cache-Control','no-store')
            for key,value in (extra or {}).items(): self.send_header(key,value)
            self.end_headers()
            self.wfile.write(data)

        def json_response(self,data,status=200):
            self.bytes_response(json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf-8'),'application/json; charset=utf-8',status)

        def valid_host(self):
            port = self.server.server_port
            return self.headers.get('Host') in {f'127.0.0.1:{port}', f'localhost:{port}'}

        def do_GET(self):
            if not self.valid_host(): return self.json_response({'error':'Solo se admite acceso local.'},403)
            if self.path in ASSETS:
                name,content = ASSETS[self.path]
                self.bytes_response((ROOT/'web'/name).read_bytes(),content)
            elif self.path == '/api/report': self.json_response(report)
            elif self.path == '/api/schema': self.json_response(FIELDS)
            elif self.path == '/api/data.csv': self.bytes_response(csv_bytes,'text/csv; charset=utf-8',extra={'Content-Disposition':'attachment; filename="synthetic_customers.csv"'})
            elif self.path == '/api/health': self.json_response({'status':'ok'})
            else: self.json_response({'error':'Ruta no encontrada.'},404)

        def do_POST(self):
            if not self.valid_host(): return self.json_response({'error':'Solo se admite acceso local.'},403)
            origin = self.headers.get('Origin')
            if origin not in {None, f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'}: return self.json_response({'error':'Origen inválido.'},403)
            if self.path != '/api/predict': return self.json_response({'error':'Ruta no encontrada.'},404)
            if self.headers.get_content_type() != 'application/json': return self.json_response({'error':'Se requiere JSON.'},415)
            try:
                length = int(self.headers.get('Content-Length','0'))
                if not 0 < length <= MAX_BODY: return self.json_response({'error':'Tamaño de solicitud inválido.'},413)
                payload = json.loads(self.rfile.read(length))
                result = explain(model,background,payload)
                result.update(threshold=threshold, classification='alto' if result['probability'] >= threshold else 'bajo')
                self.json_response(result)
            except (ValueError, TypeError, UnicodeError):
                self.json_response({'error':'Verifica los campos y rangos del formulario.'},400)
    return ThreadingHTTPServer((bind,port),Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--bind',choices=['127.0.0.1','0.0.0.0'],default='127.0.0.1',help='Usar 0.0.0.0 solamente dentro del contenedor Docker.')
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535: parser.error('El puerto debe estar entre 1024 y 65535.')
    server = create_server(args.port,args.bind)
    print(f'Demo local disponible en http://127.0.0.1:{server.server_port}',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()

if __name__ == '__main__': main()
