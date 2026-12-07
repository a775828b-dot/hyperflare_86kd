"""Offline mock end-to-end tests for the :8100 4+4 launch card and :8000 dual-mode proxy."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import urllib.error
import urllib.request

import pytest

import tf500_console_card as hf_card
import tf500_dual_proxy as dp


def _start_mock_backend(served_model: str, *, require_bearer: str | None = None):
    received: list[dict] = []

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _send(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if require_bearer and self.headers.get("Authorization") != f"Bearer {require_bearer}":
                return self._send(401, {"error": "unauthorized"})
            if self.path == "/health":
                return self._send(200, {"status": "ok"})
            if self.path == "/v1/models":
                return self._send(200, {"object": "list", "data": [{"id": served_model, "object": "model"}]})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if require_bearer and self.headers.get("Authorization") != f"Bearer {require_bearer}":
                return self._send(401, {"error": "unauthorized"})
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n)) if n else {}
            received.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
            return self._send(
                200,
                {
                    "id": "chatcmpl-mock",
                    "model": body.get("model"),
                    "backend_port": self.server.server_address[1],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                },
            )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port, received


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None, api_key: str | None = None):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=5) as resp:
        return resp.status, dict(resp.headers), json.loads(resp.read())


def test_console_card_build_and_tags_and_guard():
    opts = {item["key"]: item["default"] for item in hf_card.HF_MODEL["options"]}
    env, cmd = hf_card.build(opts, port=30001)
    assert env["PORT_A"] == "30001"
    assert env["PORT_B"] == "30002"
    assert env["PER_INST_CONCURRENCY"] == "16"
    assert env["PREFIX_CACHE_GIB"] == "200"
    assert env["KV_COMPRESSION"] == "off"
    assert cmd[0] == "/bin/bash"
    assert cmd[1].endswith("start-hyperflare-4x2.sh")

    tags = hf_card.tags(opts)
    assert "HyperFlare" in tags and "2×TP4" in tags and "32并发" in tags and "Vision" in tags

    # Invalid combo: Engram=RAM + 320G/socket prefix cache must be rejected by mem_guard
    bad = dict(opts, engram_storage="ram", prefix_cache_gib="320")
    with pytest.raises(ValueError, match="mem_guard violation"):
        hf_card.build(bad, port=30001)


def test_mutual_exclusion_stop_other_backend_both_directions():
    # Direction 1: starting HyperFlare 4+4 stops lingering ds41-86kd (TP8+DP8, :30000)
    alive = {"ds41-86kd": [4457, 4626], hf_card.HF_MODEL_ID: []}
    killed: list[tuple[int, int]] = []
    waited_ports: list[tuple[int, ...]] = []

    def fake_find(bid):
        return list(alive[bid])

    def fake_kill(pid, sig):
        killed.append((pid, int(sig)))
        for lst in alive.values():
            if pid in lst:
                lst.remove(pid)

    def fake_wait(ports, host="127.0.0.1", timeout=30.0):
        waited_ports.append(tuple(ports))
        return True

    ok, stopped = hf_card.stop_other_backend(
        hf_card.HF_MODEL_ID,
        kill_fn=fake_kill,
        find_pids_fn=fake_find,
        wait_ports_fn=fake_wait,
    )
    assert ok is True
    assert stopped == [4457, 4626]
    assert waited_ports[-1] == (30000,)
    assert alive["ds41-86kd"] == []

    # Direction 2: starting ds41-86kd stops lingering HyperFlare 4+4 (:30001, :30002)
    alive[hf_card.HF_MODEL_ID] = [9001, 9002]
    ok2, stopped2 = hf_card.stop_other_backend(
        "ds41-86kd",
        kill_fn=fake_kill,
        find_pids_fn=fake_find,
        wait_ports_fn=fake_wait,
    )
    assert ok2 is True
    assert stopped2 == [9001, 9002]
    assert waited_ports[-1] == (30001, 30002)
    assert alive[hf_card.HF_MODEL_ID] == []


def test_response_model_rewrite_handles_sse_chunks():
    sse = b'data: {"id":"1","model":"DeepSeek-V4.1-Flash","choices":[{"delta":{"content":"hi"}}]}\n\n'
    out = dp.rewrite_response_model(sse, "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1017")
    assert b'"model":"DeepSeek-V4.1-Flash-1017"' in out
    assert b'"model":"DeepSeek-V4.1-Flash"' not in out

    # Split mid-token across two TCP read1 chunks: LineBufferedModelRewriter must still rewrite cleanly!
    rewriter = dp.LineBufferedModelRewriter("DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1017")
    part1 = sse[:30]  # cuts right inside "DeepSeek-V4.1-Flash"
    part2 = sse[30:]
    rebuilt = rewriter.feed(part1) + rewriter.feed(part2) + rewriter.flush()
    assert b'"model":"DeepSeek-V4.1-Flash-1017"' in rebuilt
    assert b'"model":"DeepSeek-V4.1-Flash"' not in rebuilt


def test_prefix_hash_skips_shared_system_and_salts_tools():
    p1 = {
        "tools": [{"name": "bash"}],
        "messages": [
            {"role": "system", "content": "Shared system"},
            {"role": "user", "content": "Task A"},
        ],
    }
    p2 = {
        "tools": [{"name": "grep"}],
        "messages": [
            {"role": "system", "content": "Shared system"},
            {"role": "user", "content": "Task A"},
        ],
    }
    sys_only = {"messages": [{"role": "system", "content": "Shared system"}]}
    assert dp.extract_prefix_hashes(sys_only, "/v1/chat/completions") == []
    h1 = dp.extract_prefix_hashes(p1, "/v1/chat/completions")
    h2 = dp.extract_prefix_hashes(p2, "/v1/chat/completions")
    assert len(h1) == 1 and len(h2) == 1 and h1[0] != h2[0]


def test_live_backend_switch_resets_lru_and_retries_without_502():
    # Start with TP8 online and 4+4 online; use long cache TTL (60s) to prove instant retry works
    srv_tp8, tp8_port, _ = _start_mock_backend("DeepSeek-V4.1-Flash-1017", require_bearer="sglang-secret")
    srv_hf_a, hf_a_port, _ = _start_mock_backend("DeepSeek-V4.1-Flash")
    srv_hf_b, hf_b_port, _ = _start_mock_backend("DeepSeek-V4.1-Flash")

    probe = dp.BackendModeProbe(
        host="127.0.0.1",
        tp8_port=tp8_port,
        hf_ports=(hf_a_port, hf_b_port),
        tp8_key_fn=lambda: "sglang-secret",
        cache_ttl_s=60.0,
    )
    router = dp.HyperFlareDualRouter(ports=(hf_a_port, hf_b_port))
    tp8_reset_count = [0]
    probe.on_backend_switch(router.reset)
    probe.on_backend_switch(lambda: tp8_reset_count.__setitem__(0, tp8_reset_count[0] + 1))

    proxy_srv, _, proxy_port = dp.start_standalone_dual_proxy(
        probe, router, api_key="client-key", tp8_backend_key="sglang-secret"
    )
    try:
        # 1. Initially served by TP8 (:30000)
        code, _, r1 = _http_json(
            f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
            method="POST",
            payload={"model": "DeepSeek-V4.1-Flash-1017", "messages": [{"role": "user", "content": "before switch"}]},
            api_key="client-key",
        )
        assert code == 200 and r1["backend_port"] == tp8_port

        # 2. Simulate card switch: TP8 shuts down while probe cache TTL (60s) is STILL HOT!
        srv_tp8.shutdown()
        srv_tp8.server_close()

        # Next client request MUST NOT 502 — proxy invalidates stale cache, switches to 4+4, retries, returns 200!
        code, _, r2 = _http_json(
            f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
            method="POST",
            payload={"model": "DeepSeek-V4.1-Flash-1017", "messages": [{"role": "user", "content": "after switch"}]},
            api_key="client-key",
        )
        assert code == 200
        assert r2["backend_port"] in (hf_a_port, hf_b_port)
        assert r2["model"] == "DeepSeek-V4.1-Flash-1017"
        assert router.stats()["resets"] >= 1
        assert tp8_reset_count[0] >= 1
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        for s in (srv_tp8, srv_hf_a, srv_hf_b):
            try:
                s.shutdown()
                s.server_close()
            except Exception:
                pass


def test_dual_proxy_sticky_routing_model_aliasing_and_failover():
    srv_a, port_a, rec_a = _start_mock_backend("DeepSeek-V4.1-Flash")
    srv_b, port_b, rec_b = _start_mock_backend("DeepSeek-V4.1-Flash")
    # Pick an unused port for offline TP8 backend
    unused_srv = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    tp8_port = unused_srv.server_address[1]
    unused_srv.server_close()

    probe = dp.BackendModeProbe(
        host="127.0.0.1",
        tp8_port=tp8_port,
        hf_ports=(port_a, port_b),
        cache_ttl_s=0.0,
    )
    router = dp.HyperFlareDualRouter(ports=(port_a, port_b), max_inflight=16, max_skew=4)
    proxy_srv, _, proxy_port = dp.start_standalone_dual_proxy(probe, router, api_key="test-key")

    try:
        # 1. Both mock HyperFlare instances report healthy via card helper
        assert hf_card.models_ok((port_a, port_b)) is True

        # 2. Proxy /health detects hyperflare-4x2 mode with both ports
        code, _, health = _http_json(f"http://127.0.0.1:{proxy_port}/health")
        assert code == 200
        assert health["backend_online"] is True
        assert health["backend_mode"] == "hyperflare-4x2"
        assert health["backend_ports"] == [port_a, port_b]

        # 3. GET /v1/models advertises DeepSeek-V4.1-Flash-1017 FIRST alongside DeepSeek-V4.1-Flash
        code, _, models = _http_json(f"http://127.0.0.1:{proxy_port}/v1/models", api_key="test-key")
        assert code == 200
        assert models["data"][0]["id"] == "DeepSeek-V4.1-Flash-1017"
        ids = {m["id"] for m in models["data"]}
        assert "DeepSeek-V4.1-Flash" in ids
        assert "DeepSeek-V4.1-Flash-1017" in ids

        # 4. Multi-turn request with legacy model name rewrites to upstream and restores client model name in response!
        turn1 = {
            "model": "DeepSeek-V4.1-Flash-1017",
            "messages": [
                {"role": "system", "content": "Shared system prompt"},
                {"role": "user", "content": "Session Alpha: analyze kernel panic"},
            ],
        }
        code, hdrs1, resp1 = _http_json(
            f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
            method="POST",
            payload=turn1,
            api_key="test-key",
        )
        assert code == 200
        # Client still receives exact model name DeepSeek-V4.1-Flash-1017, while upstream received DeepSeek-V4.1-Flash
        assert resp1["model"] == "DeepSeek-V4.1-Flash-1017"
        first_port = resp1["backend_port"]
        rec_first = rec_a if first_port == port_a else rec_b
        assert rec_first[-1]["body"]["model"] == "DeepSeek-V4.1-Flash"
        assert hdrs1.get("X-TF500-DP-Route") == "least_loaded"

        turn2 = {
            "model": "DeepSeek-V4.1-Flash-1017",
            "messages": [
                {"role": "system", "content": "Shared system prompt"},
                {"role": "user", "content": "Session Alpha: analyze kernel panic"},
                {"role": "assistant", "content": "Checking stack trace"},
                {"role": "user", "content": "Continue with step 2"},
            ],
        }
        code, hdrs2, resp2 = _http_json(
            f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
            method="POST",
            payload=turn2,
            api_key="test-key",
        )
        assert code == 200
        assert resp2["backend_port"] == first_port
        assert hdrs2.get("X-TF500-DP-Route") == "sticky_hit"

        # 5. Different session spreads to the OTHER backend (round-robin least loaded)
        other = {
            "model": "DeepSeek-V4.1-Flash-1017",
            "messages": [
                {"role": "system", "content": "Shared system prompt"},
                {"role": "user", "content": "Session Beta: completely different task"},
            ],
        }
        code, _, resp3 = _http_json(
            f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
            method="POST",
            payload=other,
            api_key="test-key",
        )
        assert code == 200
        assert resp3["backend_port"] != first_port

        # 6. Automatic failover: shut down first_port backend -> sticky session fails over cleanly!
        down_srv = srv_a if first_port == port_a else srv_b
        down_srv.shutdown()
        down_srv.server_close()

        code, hdrs4, resp4 = _http_json(
            f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
            method="POST",
            payload=turn2,
            api_key="test-key",
        )
        assert code == 200
        assert resp4["backend_port"] != first_port
        assert hdrs4.get("X-TF500-DP-Route") == "failover"
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        for s in (srv_a, srv_b):
            try:
                s.shutdown()
                s.server_close()
            except Exception:
                pass


def test_dual_proxy_prefers_tp8_when_online():
    srv_tp8, tp8_port, rec_tp8 = _start_mock_backend("DeepSeek-V4.1-Flash-1017", require_bearer="sglang-secret")
    srv_hf, hf_port, _ = _start_mock_backend("DeepSeek-V4.1-Flash")
    probe = dp.BackendModeProbe(
        host="127.0.0.1",
        tp8_port=tp8_port,
        hf_ports=(hf_port, hf_port + 1),
        tp8_key_fn=lambda: "sglang-secret",
        cache_ttl_s=0.0,
    )
    router = dp.HyperFlareDualRouter(ports=(hf_port, hf_port + 1))
    proxy_srv, _, proxy_port = dp.start_standalone_dual_proxy(
        probe, router, api_key="test-key", tp8_backend_key="sglang-secret"
    )
    try:
        code, _, health = _http_json(f"http://127.0.0.1:{proxy_port}/health")
        assert code == 200
        assert health["backend_mode"] == "tp8-dp8"
        assert health["backend_port"] == tp8_port

        code, _, resp = _http_json(
            f"http://127.0.0.1:{proxy_port}/v1/chat/completions",
            method="POST",
            payload={"model": "DeepSeek-V4.1-Flash-1017", "messages": [{"role": "user", "content": "hi"}]},
            api_key="test-key",
        )
        assert code == 200
        assert resp["backend_port"] == tp8_port
        assert rec_tp8[-1]["auth"] == "Bearer sglang-secret"
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        for s in (srv_tp8, srv_hf):
            s.shutdown()
            s.server_close()


def test_backend_mode_probe_single_flight_no_thundering_herd():
    from concurrent.futures import ThreadPoolExecutor
    import time

    probe_calls = []
    probe = dp.BackendModeProbe(
        host="127.0.0.1",
        tp8_port=30000,
        hf_ports=(30001, 30002),
        cache_ttl_s=5.0,
    )

    def fake_probe(port: int, auth_key: str | None = None):
        probe_calls.append(port)
        time.sleep(0.03)
        if port in (30001, 30002):
            return True, "DeepSeek-V4.1-Flash-1017"
        return False, ""

    probe._probe_models = fake_probe  # type: ignore[method-assign]

    with ThreadPoolExecutor(max_workers=32) as pool:
        results = list(pool.map(lambda _: probe.detect(), range(32)))

    assert all(r["online"] and r["mode"] == "hyperflare-4x2" for r in results)
    # Single-flight: 32 concurrent callers must trigger only ONE probe cycle (3 ports), not 32x3=96!
    assert len(probe_calls) == 3


def test_standalone_4x2_router_streams_sse_with_sticky_routing_and_alias_rewrite():
    import standalone_4x2_router as sr

    def _start_sse_backend():
        class SSEHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    raw = json.dumps({"object": "list", "data": [{"id": "DeepSeek-V4.1-Flash"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                _ = self.rfile.read(n) if n else b""
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                port = self.server.server_address[1]
                frames = [
                    f'data: {{"id":"1","model":"DeepSeek-V4.1-Flash","port":{port},"choices":[{{"delta":{{"content":"hel"}}}}]}}\n\n'.encode(),
                    b'data: {"id":"1","model":"DeepSeek-V4.1-Flash","choices":[{"delta":{"content":"lo"}}]}\n\n',
                    b"data: [DONE]\n\n",
                ]
                for f in frames:
                    self.wfile.write(f)
                    self.wfile.flush()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), SSEHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, srv.server_address[1]

    srv_a, port_a = _start_sse_backend()
    srv_b, port_b = _start_sse_backend()
    probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=(port_a, port_b), cache_ttl_s=5.0)
    router = dp.HyperFlareDualRouter(ports=(port_a, port_b), max_inflight=16, max_skew=10)
    gw = sr.StreamingRouterHTTPServer(
        ("127.0.0.1", 0),
        sr.make_streaming_router_handler(probe, router, api_key="secret-k"),
    )
    gw_port = gw.server_address[1]
    threading.Thread(target=gw.serve_forever, daemon=True).start()

    try:
        # 1. Missing auth rejected with 401
        with pytest.raises(urllib.error.HTTPError) as exc:
            _http_json(f"http://127.0.0.1:{gw_port}/v1/models")
        assert exc.value.code == 401

        # 2. Streaming SSE request rewrites model alias back to DeepSeek-V4.1-Flash-1017
        turn1 = {
            "model": "DeepSeek-V4.1-Flash-1017",
            "stream": True,
            "messages": [{"role": "user", "content": "Streaming session 1"}],
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{gw_port}/v1/chat/completions",
            data=json.dumps(turn1).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer secret-k"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=5) as resp:
            first_backend = resp.headers.get("X-HF-Backend-Port")
            first_route = resp.headers.get("X-HF-Route")
            sse_body = resp.read().decode("utf-8")
        assert first_route == "least_loaded"
        assert '"model":"DeepSeek-V4.1-Flash-1017"' in sse_body
        assert '"model":"DeepSeek-V4.1-Flash"' not in sse_body

        # 3. Turn 2 sticks to exact same backend
        turn2 = {
            "model": "DeepSeek-V4.1-Flash-1017",
            "stream": True,
            "messages": [
                {"role": "user", "content": "Streaming session 1"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "follow up"},
            ],
        }
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{gw_port}/v1/chat/completions",
            data=json.dumps(turn2).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer secret-k"},
            method="POST",
        )
        with opener.open(req2, timeout=5) as resp2:
            assert resp2.headers.get("X-HF-Backend-Port") == first_backend
            assert resp2.headers.get("X-HF-Route") == "sticky_hit"
            _ = resp2.read()
    finally:
        gw.shutdown()
        gw.server_close()
        for s in (srv_a, srv_b):
            s.shutdown()
            s.server_close()


def test_anthropic_messages_sticky_with_rolling_cache_control_and_tool_growth():
    router = dp.HyperFlareDualRouter(ports=(30001, 30002), max_inflight=16, max_skew=10)

    # Turn 1: Anthropic /v1/messages with cache_control on messages[0] and tools[-1]
    t1 = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "system": [{"type": "text", "text": "Shared Claude Code prompt", "cache_control": {"type": "ephemeral"}}],
        "tools": [{"name": "Bash", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect router bug", "cache_control": {"type": "ephemeral"}}
                ],
            }
        ],
    }
    l1 = router.acquire("/v1/messages", t1)
    assert l1.reason == "least_loaded"
    router.release(l1, ok=True)

    # Turn 2: Claude Code MOVES cache_control off messages[0] onto messages[2] and normalizes block
    t2 = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "system": [{"type": "text", "text": "Shared Claude Code prompt", "cache_control": {"type": "ephemeral"}}],
        "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": "Inspect router bug"},
            {"role": "assistant", "content": [{"type": "text", "text": "Checking logs"}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Now fix it", "cache_control": {"type": "ephemeral"}}
                ],
            },
        ],
    }
    l2 = router.acquire("/v1/messages", t2)
    assert l2.reason == "sticky_hit"
    assert l2.port == l1.port
    router.release(l2, ok=True)

    # Turn 3: Dynamic tool growth (e.g. ToolSearch / tool_addition) appends a new tool mid-session
    t3 = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "system": [{"type": "text", "text": "Shared Claude Code prompt"}],
        "tools": [
            {"name": "Bash", "input_schema": {"type": "object"}},
            {"name": "Grep", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}},
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Inspect router bug"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Checking logs"}]},
            {"role": "user", "content": [{"type": "text", "text": "Now fix it"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Found root cause"}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Run tests", "cache_control": {"type": "ephemeral"}}
                ],
            },
        ],
    }
    l3 = router.acquire("/v1/messages/", t3)
    assert l3.reason == "sticky_hit"
    assert l3.port == l1.port
    router.release(l3, ok=True)

    # Different concurrent Anthropic session with SAME system/tools & static user_id must NOT hotspot!
    other = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "system": [{"type": "text", "text": "Shared Claude Code prompt"}],
        "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
        "metadata": {"user_id": "static-team-user"},
        "messages": [{"role": "user", "content": "Unrelated Session Beta"}],
    }
    l_other = router.acquire("/v1/messages", other)
    assert l_other.reason == "least_loaded"
    assert l_other.port != l1.port
    router.release(l_other, ok=True)


def test_openai_responses_sticky_string_to_list_prompt_cache_key_and_prev_id():
    router = dp.HyperFlareDualRouter(ports=(30001, 30002), max_inflight=16, max_skew=10)

    # 1. Turn 1 uses short string `input`; Turn 2 expands into canonical list with id/status/input_text
    r1 = {"model": "DeepSeek-V4.1-Flash-1017", "input": "Fix /v1/responses routing"}
    l1 = router.acquire("/v1/responses", r1)
    assert l1.reason == "least_loaded"
    router.release(l1, ok=True, response_id="resp_turn1_abc")

    r2 = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "input": [
            {
                "id": "msg_001",
                "status": "completed",
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Fix /v1/responses routing"}],
            },
            {
                "id": "msg_002",
                "status": "completed",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Sure, inspecting now."}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Show patch"}],
            },
        ],
    }
    l2 = router.acquire("/v1/responses", r2)
    assert l2.reason == "sticky_hit"
    assert l2.port == l1.port
    router.release(l2, ok=True, response_id="resp_turn2_def")

    # 2. Stateful `previous_response_id` pins directly to the backend that created resp_turn2_def
    r3_stateful = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "previous_response_id": "resp_turn2_def",
        "input": "Completely new short follow-up",
    }
    l3 = router.acquire("/v1/responses", r3_stateful)
    assert l3.reason == "sticky_hit"
    assert l3.port == l1.port
    router.release(l3, ok=True)

    # 3. `prompt_cache_key` (Codex CLI) survives history compaction / >64 items
    codex_t1 = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "prompt_cache_key": "codex-session-uuid-999",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": f"step {i}"}]} for i in range(80)],
    }
    lc1 = router.acquire("/v1/responses", codex_t1)
    assert lc1.reason == "least_loaded"
    router.release(lc1, ok=True)

    codex_compacted = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "prompt_cache_key": "codex-session-uuid-999",
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "Compacted summary of turns 0..79"}]}],
    }
    lc2 = router.acquire("/v1/responses", codex_compacted)
    assert lc2.reason == "sticky_hit"
    assert lc2.port == lc1.port
    router.release(lc2, ok=True)

    # 4. Response ID extraction supports both OpenAI (`resp_...`) and HyperFlare (`resp-...`) in JSON & SSE
    assert dp.extract_response_id(b'{"id":"resp-738c22cb29b51609-6692","object":"response"}') == "resp-738c22cb29b51609-6692"
    assert dp.extract_response_id(
        b'event: response.created\ndata:{"type":"response.created","response":{"id":"resp-sse-1"}}\n\n'
    ) == "resp-sse-1"
    assert dp.extract_response_id(
        b'data: {"type":"response.created","response":{"id":"resp_openai_2"}}\n\n'
    ) == "resp_openai_2"


def test_completions_growing_string_and_session_header_sticky():
    router = dp.HyperFlareDualRouter(ports=(30001, 30002), max_inflight=16, max_skew=10)

    # /v1/completions with <4096 char growing prompt still matches at 256-char checkpoint
    prefix = "def fast_kernel(x):\n" + ("    x = x + 1\n" * 25)  # ~370 chars
    l1 = router.acquire("/v1/completions", {"model": "DeepSeek-V4.1-Flash-1017", "prompt": prefix})
    assert l1.reason == "least_loaded"
    router.release(l1, ok=True)

    l2 = router.acquire(
        "/v1/completions",
        {"model": "DeepSeek-V4.1-Flash-1017", "prompt": prefix + "    return x * 2\n" * 30},
    )
    assert l2.reason == "sticky_hit"
    assert l2.port == l1.port
    router.release(l2, ok=True)

    # HTTP session_id header pins even when body changes
    lh1 = router.acquire(
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "turn A"}]},
        headers={"session_id": "sess-header-42"},
    )
    router.release(lh1, ok=True)
    lh2 = router.acquire(
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "compacted turn B"}]},
        headers={"Session_Id": "sess-header-42"},
    )
    assert lh2.reason == "sticky_hit"
    assert lh2.port == lh1.port
    router.release(lh2, ok=True)


def test_dual_router_fallback_no_migrate_hash_miss_and_nokey_rank():
    # 1. overload_fallback must NOT overwrite LRU session home by default (fallback_migrate=False)
    r = dp.HyperFlareDualRouter(ports=(30001, 30002), max_inflight=4, max_skew=2)
    l0 = r.acquire("/v1/chat/completions", {"messages": [{"role": "user", "content": "heavy-session"}]})
    home_port = l0.port
    r.release(l0, ok=True)

    # Occupy home_port with 2 inflight requests so skew == 2 triggers overload_fallback
    b1 = r.acquire("/v1/chat/completions", {"messages": [{"role": "user", "content": "heavy-session"}, {"role": "assistant", "content": "a"}]})
    b2 = r.acquire("/v1/chat/completions", {"messages": [{"role": "user", "content": "heavy-session"}, {"role": "assistant", "content": "b"}]})
    assert b1.port == home_port and b2.port == home_port

    spilled = r.acquire(
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "heavy-session"}, {"role": "assistant", "content": "c"}, {"role": "user", "content": "t2"}]},
    )
    assert spilled.reason == "overload_fallback"
    assert spilled.port != home_port
    r.release(spilled, ok=True)
    r.release(b1, ok=True)
    r.release(b2, ok=True)

    # Next turn returns to original warm home_port instead of migrating!
    l_next = r.acquire(
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "heavy-session"}, {"role": "assistant", "content": "c"}, {"role": "user", "content": "t2"}, {"role": "assistant", "content": "d"}, {"role": "user", "content": "t3"}]},
    )
    assert l_next.reason == "sticky_hit"
    assert l_next.port == home_port
    r.release(l_next, ok=True)

    # 2. miss_policy="hash" keeps concurrent cold bursts and post-restart turns pinned to same port
    hr = dp.HyperFlareDualRouter(ports=(30001, 30002), max_inflight=16, max_skew=10, miss_policy="hash")
    p_cold = {"messages": [{"role": "user", "content": "deterministic-root-session"}]}
    h1 = hr.acquire("/v1/chat/completions", p_cold)
    h2 = hr.acquire("/v1/chat/completions", p_cold)
    assert h1.reason == "hash_miss" and h2.reason == "hash_miss"
    assert h1.port == h2.port
    hr.release(h1, ok=True)
    hr.release(h2, ok=True)
    hr.reset()
    h3 = hr.acquire(
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "deterministic-root-session"}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]},
    )
    assert h3.reason == "hash_miss" and h3.port == h1.port
    hr.release(h3, ok=True)

    # 3. nokey_rank pins keyless / system-only requests
    nkr = dp.HyperFlareDualRouter(ports=(30001, 30002), max_inflight=16, max_skew=10, nokey_rank=1)
    nl = nkr.acquire("/v1/chat/completions", {"messages": [{"role": "system", "content": "sys only"}]})
    assert nl.reason == "nokey_pinned" and nl.port == 30002
    nkr.release(nl, ok=True)
