#!/usr/bin/env python3
"""Standalone production streaming OpenAI `/v1/*` router for HyperFlare 4+4 (2xTP4).

Zero external dependencies (Python 3.10+ stdlib only) and zero dependency on `xtier_86kd`.
Provides everything needed to expose two local HyperFlare TP4 backends (`:30001` & `:30002`)
through a single unified OpenAI-compatible `:8000/v1` endpoint:

  - Multi-turn prefix-sticky routing (BLAKE2b cumulative hash, skipping shared system/developer
    prefixes and salting `tools` so concurrent agents spread evenly while multi-turn sessions
    stay pinned to their warm continuation-state KV instance).
  - Single-flight + stale-while-revalidate backend health probing (eliminates 32-way TTL
    thundering-herd stalls) with automatic failover when one TP4 instance restarts/degrades.
  - True chunk-by-chunk SSE streaming (`read1(65536)` + `flush()`) with chunk-boundary-safe
    `LineBufferedModelRewriter` for transparent model-name aliasing.
  - Optional Bearer / `x-api-key` authentication (`--api-key`, `--api-key-file`, or `ROUTER_API_KEY`).

Example:
    python3 deploy/standalone_4x2_router.py --host 0.0.0.0 --port 8000 --ports 30001,30002
"""

from __future__ import annotations

import argparse
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sys
from urllib.parse import unquote, urlsplit

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import tf500_dual_proxy as dp

MAX_BODY_BYTES = 64 * 1024 * 1024


class StreamingRouterHTTPServer(ThreadingHTTPServer):
    request_queue_size = 256
    daemon_threads = True
    allow_reuse_address = True


def make_streaming_router_handler(
    probe: dp.BackendModeProbe,
    router: dp.HyperFlareDualRouter,
    *,
    api_key: str | None = None,
    upstream_timeout_s: float = 1800.0,
    connect_timeout_s: float = 15.0,
):
    """Build an HTTP handler supporting full SSE streaming + JSON passthrough across 2xTP4."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "HyperFlare4x2Router/1.1"
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True
        timeout = 60.0

        def log_message(self, *_args):
            pass

        def _write_chunked(self, data: bytes, *, flush: bool = False) -> None:
            if not data:
                return
            self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
            if flush:
                self.wfile.flush()

        def _send_json(self, code: int, obj: dict, *, close: bool = False) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            if close:
                self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            if self.close_connection:
                self.send_header("Connection", "close")
            else:
                self.send_header("Connection", "keep-alive")
                self.send_header("Keep-Alive", "timeout=60")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            auth = self.headers.get("Authorization", "")
            supplied = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "").strip()
            return bool(supplied) and hmac.compare_digest(supplied, api_key)

        def _read_chunked_body(self) -> tuple[bytes | None, int]:
            """Decode a `Transfer-Encoding: chunked` request body; returns `(bytes, 200)` or `(None, 400|413)`."""
            parts: list[bytes] = []
            total = 0
            while True:
                size_line = self.rfile.readline(1024)
                if not size_line or not size_line.endswith(b"\n"):
                    return None, 400
                try:
                    size = int(size_line.split(b";", 1)[0].strip() or b"x", 16)
                except ValueError:
                    return None, 400
                if size < 0:
                    return None, 400
                if total + size > MAX_BODY_BYTES:
                    return None, 413
                if size == 0:
                    while True:  # optional trailers up to the blank line
                        trailer = self.rfile.readline(8192)
                        if trailer in (b"\r\n", b"\n", b""):
                            return b"".join(parts), 200
                data = self.rfile.read(size)
                if len(data) != size:
                    return None, 400
                if self.rfile.readline(8) not in (b"\r\n", b"\n"):
                    return None, 400
                parts.append(data)
                total += size

        def do_GET(self):
            self._handle()

        def do_POST(self):
            self._handle()

        def do_DELETE(self):
            self._handle()

        def do_PUT(self):
            self._handle()

        def _handle(self) -> None:
            headers_sent = False
            parsed = urlsplit(self.path)
            decoded = unquote(unquote(parsed.path))
            target = probe.detect()

            if self.command == "GET" and decoded == "/health":
                return self._send_json(
                    200,
                    {
                        "proxy": "ok",
                        "backend_online": target["online"],
                        "backend_mode": target["mode"],
                        "backend_port": target["port"],
                        "backend_ports": target["ports"],
                        "backend_label": target["label"],
                        "router": router.stats(target["ports"]),
                    },
                )

            if not decoded.startswith("/v1/") or any(part in (".", "..") for part in decoded.split("/")) or "\\" in decoded:
                return self._send_json(404, {"error": "only /v1/ paths allowed"}, close=True)

            if not self._check_auth():
                return self._send_json(401, {"error": "invalid or missing API key"}, close=True)

            raw_length = self.headers.get("Content-Length")
            try:
                length = int(raw_length) if raw_length is not None else 0
            except ValueError:
                return self._send_json(400, {"error": "invalid Content-Length"}, close=True)
            if length < 0 or length > MAX_BODY_BYTES:
                return self._send_json(413, {"error": "request body too large"}, close=True)

            if raw_length is None and "chunked" in self.headers.get("Transfer-Encoding", "").lower():
                # Without this a chunked upload was forwarded as an empty body and routed keyless.
                body, chunk_status = self._read_chunked_body()
                if body is None:
                    err_msg = "request body too large" if chunk_status == 413 else "invalid chunked body"
                    return self._send_json(chunk_status, {"error": err_msg}, close=True)
                body = body or None
            else:
                body = self.rfile.read(length) if length > 0 else None
                if body is not None and len(body) != length:
                    return self._send_json(400, {"error": "truncated request body"}, close=True)
            payload = None
            if body:
                try:
                    parsed_body = json.loads(body)
                    if isinstance(parsed_body, dict):
                        payload = parsed_body
                except ValueError:
                    payload = None

            if not target["online"]:
                probe.invalidate()
                target = probe.detect()
            if not target["online"]:
                return self._send_json(502, {"error": "inference backend unavailable"})

            for attempt in range(2):
                lease = router.acquire(
                    decoded,
                    payload,
                    healthy_ports=target["ports"],
                    raw_len=len(body) if body else 0,
                    headers=self.headers,
                )
                if lease.port is None:
                    return self._send_json(502, {"error": "no healthy hyperflare backend"})
                dest_port = lease.port
                out_body, client_model = dp.rewrite_model_alias(
                    body, payload, target.get("upstream_model", "")
                )

                fwd_headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in (dp.HOP_HEADERS | {"host", "authorization", "x-api-key", "accept-encoding"})
                }
                fwd_headers["Host"] = f"{target['host']}:{dest_port}"
                fwd_headers["Accept-Encoding"] = "identity"
                if out_body is not None:
                    fwd_headers["Content-Length"] = str(len(out_body))

                conn = http.client.HTTPConnection(target["host"], dest_port, timeout=connect_timeout_s)
                status_code = 502
                captured_resp_id: str | None = None
                try:
                    conn.connect()
                except OSError:
                    conn.close()
                    router.release(lease, ok=False)
                    if attempt == 0:
                        probe.invalidate()
                        target = probe.detect()
                        if target["online"]:
                            continue
                    return self._send_json(502, {"error": "upstream connect failed"})

                try:
                    if conn.sock is not None:
                        conn.sock.settimeout(upstream_timeout_s)
                        try:
                            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        except OSError:
                            pass
                    if getattr(self, "connection", None) is not None:
                        try:
                            self.connection.settimeout(upstream_timeout_s)
                        except OSError:
                            pass
                    req_path = parsed.path + ("?" + parsed.query if parsed.query else "")
                    conn.request(self.command, req_path, body=out_body, headers=fwd_headers)
                    resp = conn.getresponse()
                    status_code = resp.status
                    content_type = resp.getheader("Content-Type") or ""
                    is_sse = "text/event-stream" in content_type.lower()
                    is_responses = decoded.rstrip("/") == "/v1/responses"
                    rewriter = (
                        dp.LineBufferedModelRewriter(target.get("upstream_model", ""), client_model)
                        if (client_model and status_code == 200)
                        else None
                    )
                    buffered_models = self.command == "GET" and decoded == "/v1/models" and status_code == 200
                    buffered_json = bool(rewriter and rewriter.active and not is_sse)

                    if buffered_models or buffered_json:
                        raw_resp = resp.read()
                        if is_responses and 200 <= status_code < 300:
                            captured_resp_id = dp.extract_response_id(raw_resp)
                        if buffered_models:
                            raw_resp = dp.augment_models_payload(raw_resp)
                        elif rewriter is not None:
                            raw_resp = dp.rewrite_response_model(
                                raw_resp, target.get("upstream_model", ""), client_model
                            )
                        self.send_response(resp.status, resp.reason)
                        for k, v in resp.getheaders():
                            if k.lower() not in dp.HOP_HEADERS:
                                self.send_header(k, v)
                        self.send_header("Content-Length", str(len(raw_resp)))
                        self.send_header("X-HF-Backend-Port", str(dest_port))
                        self.send_header("X-HF-Route", lease.reason)
                        if self.close_connection:
                            self.send_header("Connection", "close")
                        else:
                            self.send_header("Connection", "keep-alive")
                            self.send_header("Keep-Alive", "timeout=60")
                        self.end_headers()
                        headers_sent = True
                        self.wfile.write(raw_resp)
                        self.wfile.flush()
                    else:
                        no_body = (
                            self.command == "HEAD"
                            or status_code in (204, 304)
                            or 100 <= status_code < 200
                        )
                        use_chunked = (
                            not no_body
                            and self.request_version >= "HTTP/1.1"
                            and not self.close_connection
                        )
                        if not no_body and not use_chunked:
                            self.close_connection = True
                        self.send_response(resp.status, resp.reason)
                        for k, v in resp.getheaders():
                            if k.lower() not in dp.HOP_HEADERS:
                                self.send_header(k, v)
                        self.send_header("X-HF-Backend-Port", str(dest_port))
                        self.send_header("X-HF-Route", lease.reason)
                        if use_chunked:
                            self.send_header("Transfer-Encoding", "chunked")
                            self.send_header("Connection", "keep-alive")
                            self.send_header("Keep-Alive", "timeout=60")
                        elif no_body and not self.close_connection:
                            self.send_header("Content-Length", "0")
                            self.send_header("Connection", "keep-alive")
                            self.send_header("Keep-Alive", "timeout=60")
                        else:
                            self.send_header("Connection", "close")
                        self.end_headers()
                        headers_sent = True
                        if not no_body:
                            resp_id_buf = b""
                            while True:
                                chunk = resp.read1(65536)
                                if not chunk:
                                    break
                                if is_responses and captured_resp_id is None and 200 <= status_code < 300:
                                    if len(resp_id_buf) < 65536:
                                        resp_id_buf += chunk
                                        captured_resp_id = dp.extract_response_id(resp_id_buf)
                                out_chunk = rewriter.feed(chunk) if rewriter is not None else chunk
                                if out_chunk:
                                    if use_chunked:
                                        self._write_chunked(out_chunk, flush=is_sse)
                                    else:
                                        self.wfile.write(out_chunk)
                                        if is_sse:
                                            self.wfile.flush()
                            if rewriter is not None:
                                tail = rewriter.flush()
                                if tail:
                                    if use_chunked:
                                        self._write_chunked(tail, flush=is_sse)
                                    else:
                                        self.wfile.write(tail)
                                        if is_sse:
                                            self.wfile.flush()
                            if use_chunked:
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                    return
                except (OSError, http.client.HTTPException):
                    if headers_sent:
                        self.close_connection = True
                    else:
                        try:
                            self._send_json(502, {"error": "upstream request failed"})
                        except OSError:
                            pass
                    return
                finally:
                    if getattr(self, "connection", None) is not None:
                        try:
                            self.connection.settimeout(self.timeout)
                        except OSError:
                            pass
                    router.release(
                        lease,
                        ok=(200 <= status_code < 300),
                        response_id=captured_resp_id,
                    )
                    conn.close()

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone streaming router for HyperFlare 4+4 (2xTP4)")
    ap.add_argument("--host", default=os.environ.get("ROUTER_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("ROUTER_PORT", "8000")))
    ap.add_argument("--backend-host", default=os.environ.get("BACKEND_HOST", "127.0.0.1"))
    ap.add_argument("--ports", default=os.environ.get("HF_PORTS", "30001,30002"))
    ap.add_argument("--max-inflight", type=int, default=int(os.environ.get("MAX_INFLIGHT", "16")))
    ap.add_argument("--max-skew", type=int, default=int(os.environ.get("MAX_SKEW", "10")))
    ap.add_argument("--api-key", default=os.environ.get("ROUTER_API_KEY", ""))
    ap.add_argument("--api-key-file", default=os.environ.get("ROUTER_API_KEY_FILE", ""))
    ap.add_argument("--probe-ttl-s", type=float, default=5.0)
    ap.add_argument("--probe-fail-threshold", type=int, default=2,
                    help="consecutive /v1/models timeouts before a live backend is dropped")
    ap.add_argument("--miss-policy", choices=("least_loaded", "hash"), default=None,
                    help="placement of new sessions (default: env TF500_PROXY_STICKY_MISS_POLICY or least_loaded)")
    args = ap.parse_args()

    ports = tuple(int(x.strip()) for x in args.ports.split(",") if x.strip())
    if not ports:
        raise SystemExit("ERROR: --ports must specify at least one backend port")

    api_key = args.api_key.strip() or None
    if not api_key and args.api_key_file:
        api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip() or None

    probe = dp.BackendModeProbe(
        host=args.backend_host,
        tp8_port=0,  # Disabled in standalone HyperFlare-only mode
        hf_ports=ports,
        cache_ttl_s=args.probe_ttl_s,
        fail_threshold=args.probe_fail_threshold,
    )
    router = dp.HyperFlareDualRouter(
        ports=ports,
        max_inflight=args.max_inflight,
        max_skew=args.max_skew,
        miss_policy=args.miss_policy,
    )
    probe.on_backend_switch(router.reset)

    server = StreamingRouterHTTPServer(
        (args.host, args.port),
        make_streaming_router_handler(probe, router, api_key=api_key),
    )
    print(
        f"HyperFlare 4+4 standalone router listening on http://{args.host}:{args.port}/v1 "
        f"-> backends={list(ports)} max_inflight={args.max_inflight} max_skew={args.max_skew} "
        f"auth={'enabled' if api_key else 'disabled'}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
