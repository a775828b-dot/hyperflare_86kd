"""Dual-mode backend probe, prefix-sticky 2xTP4 router, and model aliasing for TF500 `:8000` proxy.

Supports seamless switching between:
  1. `tp8-dp8`: Existing XTier SGLang backend on `127.0.0.1:30000` (with Bearer key & DP8 header)
  2. `hyperflare-4x2`: Dual NUMA HyperFlare TP4 instances on `127.0.0.1:30001` & `127.0.0.1:30002`
     (no backend Bearer key, prefix-sticky routing across 2 instances, automatic failover if one
     instance is degraded, and transparent model-name aliasing between `DeepSeek-V4.1-Flash-1017`
     and `DeepSeek-V4.1-Flash`).

Can also run standalone on an alternate port for offline mock testing without touching live `:8000`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import unquote, urlsplit

ROUTABLE_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
}
SYSTEM_ROLES = {"system", "developer"}
DEFAULT_ALIASES = ("DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash")
HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "content-length",
}


def _canonical_bytes(value) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _step_hash(prev: bytes, payload: bytes) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(prev)
    h.update(b"\x00")
    h.update(payload)
    return h.digest()


def extract_prefix_hashes(payload: dict | None, path: str) -> list[bytes]:
    """Extract cumulative BLAKE2b prefix hashes aligned 1:1 with `tf500_dp_router.py`.

    Skips pure system/developer prefixes so concurrent agents sharing the same system
    prompt + tools schema do not hotspot one backend, while still salting `tools` into
    the prefix digest and handling `/v1/messages`, `/v1/responses`, chunked string
    prompts (4096 chars), and token-id prompts (1024 ids).
    """
    if not isinstance(payload, dict):
        return []

    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        tools = payload.get("tools")
        digest = _step_hash(b"chat:v1", _canonical_bytes(tools) if tools is not None else b"")
        eligible: list[bytes] = []
        seen_non_system = False
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "")
            norm = {"role": role, "content": msg.get("content")}
            for opt_key in ("name", "tool_call_id", "tool_calls"):
                if msg.get(opt_key) is not None:
                    norm[opt_key] = msg.get(opt_key)
            digest = _step_hash(digest, _canonical_bytes(norm))
            if role.lower() not in SYSTEM_ROLES:
                seen_non_system = True
            if seen_non_system:
                eligible.append(digest)
        return eligible

    prompt = payload.get("prompt")
    if prompt is None and path == "/v1/responses":
        prompt = payload.get("input")

    if isinstance(prompt, list) and prompt and all(isinstance(x, dict) for x in prompt[:4]):
        tools = payload.get("tools")
        digest = _step_hash(b"resp:v1", _canonical_bytes(tools) if tools is not None else b"")
        eligible = []
        seen_non_system = False
        for item in prompt[:64]:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").lower()
            digest = _step_hash(digest, _canonical_bytes(item))
            if role not in SYSTEM_ROLES:
                seen_non_system = True
            if seen_non_system:
                eligible.append(digest)
        return eligible

    if isinstance(prompt, str) and len(prompt) >= 256:
        step = 4096
        digest = b"prompt:str:v1"
        eligible = []
        for start in range(0, len(prompt), step):
            digest = _step_hash(digest, prompt[start : start + step].encode("utf-8", "replace"))
            eligible.append(digest)
        return eligible

    if isinstance(prompt, list) and prompt and all(isinstance(x, int) for x in prompt[:16]):
        if len(prompt) < 64:
            return []
        step = 1024
        digest = b"prompt:ids:v1"
        eligible = []
        for start in range(0, len(prompt), step):
            digest = _step_hash(digest, _canonical_bytes(prompt[start : start + step]))
            eligible.append(digest)
        return eligible

    return []


@dataclass
class DualLease:
    index: int | None
    port: int | None
    reason: str
    hashes: list[bytes] = field(default_factory=list)
    est_tokens: int = 1
    tracked: bool = False
    released: bool = False


class HyperFlareDualRouter:
    """Prefix-sticky router for 2xTP4 HyperFlare backends with overload fallback and failover."""

    def __init__(
        self,
        ports: tuple[int, int] = (30001, 30002),
        *,
        max_entries: int = 100_000,
        ttl_s: float = 7200.0,
        max_inflight: int = 16,
        max_skew: int = 10,
        clock=time.monotonic,
    ):
        self.ports = tuple(ports)
        self.dp_size = len(self.ports)
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.max_inflight = max_inflight
        self.max_skew = max_skew
        self._clock = clock
        self._lock = threading.Lock()
        self._lru: OrderedDict[bytes, tuple[int, float]] = OrderedDict()
        self._inflight_reqs = [0] * self.dp_size
        self._inflight_tokens = [0] * self.dp_size
        self._rr_cursor = 0
        self._hits = 0
        self._misses = 0
        self._overload_fallbacks = 0
        self._failovers = 0
        self._resets = 0

    def reset(self) -> None:
        """Clear stale prefix LRU entries on backend mode switch or restart."""
        with self._lock:
            self._lru.clear()
            self._rr_cursor = 0
            self._resets += 1

    def _pick_least_loaded_locked(self, healthy_indices: list[int]) -> int:
        n = len(healthy_indices)
        start = self._rr_cursor % n
        best_idx = healthy_indices[start]
        best_key = (self._inflight_reqs[best_idx], self._inflight_tokens[best_idx], 0)
        for offset in range(1, n):
            idx = healthy_indices[(start + offset) % n]
            key = (self._inflight_reqs[idx], self._inflight_tokens[idx], offset)
            if key < best_key:
                best_key = key
                best_idx = idx
        self._rr_cursor = (self._rr_cursor + 1) % max(1, n)
        return best_idx

    def _lookup_longest_locked(self, hashes: list[bytes], now: float) -> int | None:
        for h in reversed(hashes):
            entry = self._lru.get(h)
            if entry is None:
                continue
            idx, ts = entry
            if now - ts > self.ttl_s:
                del self._lru[h]
                continue
            if 0 <= idx < self.dp_size:
                self._lru.move_to_end(h)
                return idx
        return None

    def _record_hashes_locked(self, hashes: list[bytes], idx: int, now: float) -> None:
        if not hashes or not (0 <= idx < self.dp_size):
            return
        for h in hashes:
            self._lru[h] = (idx, now)
            self._lru.move_to_end(h)
        while len(self._lru) > self.max_entries:
            self._lru.popitem(last=False)

    def acquire(
        self,
        path: str,
        payload: dict | None,
        *,
        healthy_ports: list[int] | tuple[int, ...] | None = None,
        raw_len: int = 0,
    ) -> DualLease:
        if healthy_ports is None:
            healthy_indices = list(range(self.dp_size))
        else:
            healthy_set = set(healthy_ports)
            healthy_indices = [i for i, p in enumerate(self.ports) if p in healthy_set]

        if not healthy_indices:
            return DualLease(index=None, port=None, reason="no_healthy_backend")

        if path not in ROUTABLE_PATHS:
            idx = healthy_indices[0]
            return DualLease(index=idx, port=self.ports[idx], reason="passthrough")

        est_tokens = max(1, int(raw_len) // 4) if raw_len > 0 else 1
        hashes = extract_prefix_hashes(payload, path)
        now = self._clock()

        with self._lock:
            hit_idx = self._lookup_longest_locked(hashes, now)
            if hit_idx is not None:
                if hit_idx not in healthy_indices:
                    idx = self._pick_least_loaded_locked(healthy_indices)
                    reason = "failover"
                    self._failovers += 1
                else:
                    min_reqs = min(self._inflight_reqs[i] for i in healthy_indices)
                    overloaded = (
                        self._inflight_reqs[hit_idx] >= self.max_inflight
                        or (self._inflight_reqs[hit_idx] - min_reqs) >= self.max_skew
                    )
                    if overloaded:
                        idx = self._pick_least_loaded_locked(healthy_indices)
                        reason = "overload_fallback"
                        self._overload_fallbacks += 1
                    else:
                        idx = hit_idx
                        reason = "sticky_hit"
                        self._hits += 1
            else:
                idx = self._pick_least_loaded_locked(healthy_indices)
                reason = "least_loaded"
                self._misses += 1

            self._inflight_reqs[idx] += 1
            self._inflight_tokens[idx] += est_tokens

        return DualLease(
            index=idx,
            port=self.ports[idx],
            reason=reason,
            hashes=hashes,
            est_tokens=est_tokens,
            tracked=True,
        )

    def release(self, lease: DualLease | None, ok: bool = True) -> None:
        if lease is None or lease.released or not lease.tracked or lease.index is None:
            return
        lease.released = True
        now = self._clock()
        with self._lock:
            idx = lease.index
            if 0 <= idx < self.dp_size:
                self._inflight_reqs[idx] = max(0, self._inflight_reqs[idx] - 1)
                self._inflight_tokens[idx] = max(0, self._inflight_tokens[idx] - lease.est_tokens)
                if ok and lease.hashes:
                    self._record_hashes_locked(lease.hashes, idx, now)

    def stats(self, healthy_ports: list[int] | None = None) -> dict:
        with self._lock:
            routed = self._hits + self._misses + self._overload_fallbacks + self._failovers
            hit_rate = round(100.0 * self._hits / routed, 1) if routed > 0 else 0.0
            return {
                "enabled": True,
                "mode": "hyperflare-4x2",
                "dp_size": self.dp_size,
                "ports": list(self.ports),
                "healthy_ports": list(healthy_ports) if healthy_ports is not None else list(self.ports),
                "lru_size": len(self._lru),
                "inflight_reqs": list(self._inflight_reqs),
                "hits": self._hits,
                "misses": self._misses,
                "overload_fallbacks": self._overload_fallbacks,
                "failovers": self._failovers,
                "resets": self._resets,
                "sticky_hit_rate_pct": hit_rate,
            }


class LineBufferedModelRewriter:
    """Chunk-boundary-safe SSE / line-based response model rewriter."""

    def __init__(self, upstream_model: str, client_model: str):
        self.upstream_model = upstream_model
        self.client_model = client_model
        self.active = bool(upstream_model and client_model and upstream_model != client_model)
        self._buf = b""

    def feed(self, chunk: bytes) -> bytes:
        if not self.active or not chunk:
            return chunk
        self._buf += chunk
        if b"\n" not in self._buf:
            return b""
        head, self._buf = self._buf.rsplit(b"\n", 1)
        return rewrite_response_model(head + b"\n", self.upstream_model, self.client_model)

    def flush(self) -> bytes:
        if not self.active or not self._buf:
            return b""
        rem = self._buf
        self._buf = b""
        return rewrite_response_model(rem, self.upstream_model, self.client_model)


def rewrite_model_alias(
    body: bytes | None,
    payload: dict | None,
    upstream_model: str,
    aliases: tuple[str, ...] = DEFAULT_ALIASES,
) -> tuple[bytes | None, str]:
    """Transparently map client model alias to the backend's advertised model name."""
    if not body or not isinstance(payload, dict) or not upstream_model:
        return body, ""
    req_model = str(payload.get("model") or "")
    if req_model and req_model != upstream_model and req_model in aliases and upstream_model in aliases:
        updated = dict(payload)
        updated["model"] = upstream_model
        return json.dumps(updated, ensure_ascii=False).encode("utf-8"), req_model
    return body, req_model


def rewrite_response_model(
    raw_body: bytes,
    upstream_model: str,
    client_model: str,
) -> bytes:
    """Restore the client's requested model alias in responses (JSON or SSE)."""
    if (
        not raw_body
        or not upstream_model
        or not client_model
        or upstream_model == client_model
    ):
        return raw_body
    src = f'"model":"{upstream_model}"'.encode("utf-8")
    src_sp = f'"model": "{upstream_model}"'.encode("utf-8")
    dst = f'"model":"{client_model}"'.encode("utf-8")
    dst_sp = f'"model": "{client_model}"'.encode("utf-8")
    return raw_body.replace(src, dst).replace(src_sp, dst_sp)


def augment_models_payload(raw_body: bytes, aliases: tuple[str, ...] = DEFAULT_ALIASES) -> bytes:
    """Ensure `/v1/models` advertises `DeepSeek-V4.1-Flash-1017` first alongside aliases."""
    try:
        data = json.loads(raw_body)
    except ValueError:
        return raw_body
    if not isinstance(data, dict) or not isinstance(data.get("data"), list) or not data["data"]:
        return raw_body
    existing_ids = {str(item.get("id")) for item in data["data"] if isinstance(item, dict)}
    template = next((item for item in data["data"] if isinstance(item, dict)), None)
    if template is None:
        return raw_body
    changed = False
    for alias in aliases:
        if alias not in existing_ids:
            clone = dict(template)
            clone["id"] = alias
            data["data"].append(clone)
            existing_ids.add(alias)
            changed = True
    # Keep canonical production model name first so clients picking data[0].id get it verbatim.
    primary = aliases[0]
    if data["data"] and isinstance(data["data"][0], dict) and data["data"][0].get("id") != primary:
        data["data"].sort(key=lambda item: 0 if isinstance(item, dict) and item.get("id") == primary else 1)
        changed = True
    return json.dumps(data, ensure_ascii=False).encode("utf-8") if changed else raw_body


class BackendModeProbe:
    """Detects whether tf500 is currently running TP8+DP8 (:30000) or HyperFlare 4+4 (:30001/:30002)."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        tp8_port: int = 30000,
        hf_ports: tuple[int, int] = (30001, 30002),
        tp8_key_fn=None,
        cache_ttl_s: float = 3.0,
        timeout_s: float = 2.0,
        clock=time.monotonic,
    ):
        self.host = host
        self.tp8_port = tp8_port
        self.hf_ports = tuple(hf_ports)
        self._tp8_key_fn = tp8_key_fn
        self.cache_ttl_s = cache_ttl_s
        self.timeout_s = timeout_s
        self._clock = clock
        self._lock = threading.Lock()
        self._probe_lock = threading.Lock()
        self._refreshing = False
        self._cached_at = 0.0
        self._cached: dict | None = None
        self._last_live_key: tuple[str, tuple[int, ...]] | None = None
        self._on_switch_callbacks: list = []

    def on_backend_switch(self, callback) -> None:
        """Register a zero-arg callback (e.g. router.reset) invoked on mode switch or restart."""
        with self._lock:
            self._on_switch_callbacks.append(callback)

    def _probe_models(self, port: int, auth_key: str | None = None) -> tuple[bool, str]:
        headers = {"Connection": "close"}
        if auth_key:
            headers["Authorization"] = f"Bearer {auth_key}"
        conn = http.client.HTTPConnection(self.host, port, timeout=self.timeout_s)
        try:
            conn.request("GET", "/v1/models", headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                return False, ""
            try:
                parsed = json.loads(raw)
                items = parsed.get("data") if isinstance(parsed, dict) else None
                if isinstance(items, list) and items and isinstance(items[0], dict):
                    return True, str(items[0].get("id") or "")
            except ValueError:
                pass
            return True, ""
        except (OSError, http.client.HTTPException):
            return False, ""
        finally:
            conn.close()

    def invalidate(self) -> None:
        with self._lock:
            self._cached = None
            self._cached_at = 0.0

    def _run_probe(self) -> dict:
        tp8_key = None
        if self._tp8_key_fn is not None:
            try:
                tp8_key = self._tp8_key_fn()
            except OSError:
                tp8_key = None

        tp8_ok, tp8_model = (
            self._probe_models(self.tp8_port, auth_key=tp8_key)
            if self.tp8_port > 0
            else (False, "")
        )
        if tp8_ok:
            result = {
                "mode": "tp8-dp8",
                "host": self.host,
                "port": self.tp8_port,
                "ports": [self.tp8_port],
                "online": True,
                "auth_required": True,
                "upstream_model": tp8_model or "DeepSeek-V4.1-Flash-1017",
                "label": "TP8 · 86KD",
            }
        else:
            live_hf: list[int] = []
            hf_model = ""
            for p in self.hf_ports:
                ok, model_id = self._probe_models(p, auth_key=None)
                if ok:
                    live_hf.append(p)
                    if not hf_model and model_id:
                        hf_model = model_id
            if live_hf:
                result = {
                    "mode": "hyperflare-4x2",
                    "host": self.host,
                    "port": live_hf[0],
                    "ports": live_hf,
                    "online": True,
                    "auth_required": False,
                    "upstream_model": hf_model or "DeepSeek-V4.1-Flash",
                    "label": f"HyperFlare · 4+4 ({len(live_hf)}/2)",
                }
            else:
                result = {
                    "mode": "tp8-dp8",
                    "host": self.host,
                    "port": self.tp8_port,
                    "ports": [],
                    "online": False,
                    "auth_required": True,
                    "upstream_model": "",
                    "label": "TP8 · 86KD",
                }

        callbacks = []
        with self._lock:
            self._cached = result
            self._cached_at = self._clock()
            new_key = (result["mode"], tuple(result["ports"])) if result["online"] else None
            if new_key is not None and self._last_live_key is not None and new_key != self._last_live_key:
                callbacks = list(self._on_switch_callbacks)
            elif new_key is None and self._last_live_key is not None:
                callbacks = list(self._on_switch_callbacks)
            self._last_live_key = new_key
        for cb in callbacks:
            try:
                cb()
            except Exception:
                pass
        return dict(result)

    def detect(self) -> dict:
        now = self._clock()
        with self._lock:
            if self._cached is not None and (now - self._cached_at) < self.cache_ttl_s:
                return dict(self._cached)
            # Stale-while-revalidate: if another thread is already refreshing a live cached
            # target, return the cached value immediately instead of stalling concurrent requests.
            if self._refreshing and self._cached is not None and self._cached.get("online"):
                return dict(self._cached)

        with self._probe_lock:
            now = self._clock()
            with self._lock:
                if self._cached is not None and (now - self._cached_at) < self.cache_ttl_s:
                    return dict(self._cached)
                self._refreshing = True
            try:
                return self._run_probe()
            finally:
                with self._lock:
                    self._refreshing = False


def make_standalone_dual_proxy_handler(
    probe: BackendModeProbe,
    hf_router: HyperFlareDualRouter,
    *,
    api_key: str | None = None,
    tp8_backend_key: str | None = None,
):
    """Standalone HTTP proxy handler used for offline end-to-end mock testing."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_args):
            pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self._dispatch()

        def do_POST(self):
            self._dispatch()

        def _dispatch(self):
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
                        "dp_router": hf_router.stats(target["ports"])
                        if target["mode"] == "hyperflare-4x2"
                        else {"mode": "tp8-dp8", "dp_size": 8},
                    },
                )

            if not decoded.startswith("/v1/"):
                return self._send_json(404, {"error": "only /v1/ paths allowed"})

            if api_key is not None:
                auth = self.headers.get("Authorization", "")
                supplied = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
                if supplied != api_key:
                    return self._send_json(401, {"error": "invalid API key"})

            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length > 0 else None
            payload = None
            if body:
                try:
                    parsed_body = json.loads(body)
                    if isinstance(parsed_body, dict):
                        payload = parsed_body
                except ValueError:
                    pass

            if not target["online"]:
                probe.invalidate()
                target = probe.detect()
            if not target["online"]:
                return self._send_json(502, {"error": "inference backend unavailable"})

            for attempt in range(2):
                lease: DualLease | None = None
                dest_port = target["port"]
                out_body = body
                client_model = ""
                if target["mode"] == "hyperflare-4x2":
                    lease = hf_router.acquire(
                        decoded,
                        payload,
                        healthy_ports=target["ports"],
                        raw_len=len(body) if body else 0,
                    )
                    if lease.port is None:
                        return self._send_json(502, {"error": "no healthy hyperflare backend"})
                    dest_port = lease.port
                    out_body, client_model = rewrite_model_alias(body, payload, target["upstream_model"])

                fwd_headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in (HOP_HEADERS | {"host", "authorization", "x-api-key", "accept-encoding"})
                }
                fwd_headers["Host"] = f"{target['host']}:{dest_port}"
                fwd_headers["Accept-Encoding"] = "identity"
                if target["auth_required"] and tp8_backend_key:
                    fwd_headers["Authorization"] = f"Bearer {tp8_backend_key}"

                conn = http.client.HTTPConnection(target["host"], dest_port, timeout=15)
                status_code = 502
                try:
                    conn.connect()
                except OSError:
                    conn.close()
                    if lease is not None:
                        hf_router.release(lease, ok=False)
                    if attempt == 0:
                        probe.invalidate()
                        target = probe.detect()
                        if target["online"]:
                            continue
                    return self._send_json(502, {"error": "upstream connect failed"})

                try:
                    conn.request(
                        self.command,
                        parsed.path + ("?" + parsed.query if parsed.query else ""),
                        body=out_body,
                        headers=fwd_headers,
                    )
                    resp = conn.getresponse()
                    status_code = resp.status
                    raw_resp = resp.read()
                    if self.command == "GET" and decoded == "/v1/models" and status_code == 200:
                        raw_resp = augment_models_payload(raw_resp)
                    elif target["mode"] == "hyperflare-4x2" and client_model and status_code == 200:
                        raw_resp = rewrite_response_model(raw_resp, target["upstream_model"], client_model)
                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        if k.lower() not in HOP_HEADERS:
                            self.send_header(k, v)
                    self.send_header("Content-Length", str(len(raw_resp)))
                    if lease is not None and lease.index is not None:
                        self.send_header("X-TF500-Backend-Mode", target["mode"])
                        self.send_header("X-TF500-Backend-Port", str(dest_port))
                        self.send_header("X-TF500-DP-Rank", str(lease.index))
                        self.send_header("X-TF500-DP-Route", lease.reason)
                    self.end_headers()
                    self.wfile.write(raw_resp)
                    return
                except (OSError, http.client.HTTPException):
                    self._send_json(502, {"error": "upstream request failed"})
                    return
                finally:
                    if lease is not None:
                        hf_router.release(lease, ok=(200 <= status_code < 300))
                    conn.close()

    return Handler


def start_standalone_dual_proxy(
    probe: BackendModeProbe,
    hf_router: HyperFlareDualRouter,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    api_key: str | None = None,
    tp8_backend_key: str | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread, int]:
    server = ThreadingHTTPServer(
        (host, port),
        make_standalone_dual_proxy_handler(
            probe, hf_router, api_key=api_key, tp8_backend_key=tp8_backend_key
        ),
    )
    bound_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, bound_port
