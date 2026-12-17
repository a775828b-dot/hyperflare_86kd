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
    assert env["PREFIX_CACHE_BG_BATCH_MIB"] == "16"
    assert env["KV_COMPRESSION"] == "cpu"
    assert env["MTP_TOKEN_BUDGET"] == "80"
    assert env["MTP_ALPHA"] == "1.0"
    assert env["GPU_RESERVE_GIB"] == "0.5"
    assert cmd[0] == "/bin/bash"
    assert cmd[1].endswith("start-hyperflare-4x2.sh")

    tags = hf_card.tags(opts)
    assert "HyperFlare V3" in tags and "2×TP4" in tags and "32并发" in tags and "Vision" in tags and "RAM-KV 400G(cpu)" in tags

    # Invalid combo: Engram=RAM + 320G/socket prefix cache must be rejected by mem_guard
    bad = dict(opts, engram_storage="ram", prefix_cache_gib="320")
    with pytest.raises(ValueError, match="mem_guard violation"):
        hf_card.build(bad, port=30001)

    # 1214 card defaults: order=5 (default card), served=DeepSeek-V4.1-Flash-1214, 1214 core path
    assert hf_card.HF_1214_MODEL["order"] < hf_card.HF_MODEL["order"]
    assert hf_card.HF_1214_MODEL["served"] == "DeepSeek-V4.1-Flash-1214"
    opts_1214 = {item["key"]: item["default"] for item in hf_card.HF_1214_MODEL["options"]}
    env_1214, cmd_1214 = hf_card.build_1214(opts_1214, port=30001)
    assert env_1214["SERVED_MODEL_NAME"] == "DeepSeek-V4.1-Flash-1214"
    assert env_1214["CORE_PATH"] == hf_card.DEFAULT_CORE_1214
    assert env_1214["KV_COMPRESSION"] == "cpu"
    assert env_1214["MTP_TOKEN_BUDGET"] == "80"
    assert cmd_1214[1].endswith("start-hyperflare-4x2.sh")
    assert hf_card.is_hf_model(hf_card.HF_1214_MODEL_ID) is True
    assert hf_card.is_tp8_model(hf_card.TP8_1214_MODEL_ID) is True

    # 1214 model aliasing & /v1/models primary preservation
    raw_1214 = json.dumps({"object": "list", "data": [{"id": "DeepSeek-V4.1-Flash-1214", "object": "model"}]}).encode()
    aug_1214 = json.loads(dp.augment_models_payload(raw_1214))
    assert aug_1214["data"][0]["id"] == "DeepSeek-V4.1-Flash-1214"
    assert {"DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash"} <= {m["id"] for m in aug_1214["data"]}
    rewritten, orig_m = dp.rewrite_model_alias(
        b'{"model":"DeepSeek-V4.1-Flash-1017"}',
        {"model": "DeepSeek-V4.1-Flash-1017"},
        "DeepSeek-V4.1-Flash-1214",
    )
    assert orig_m == "DeepSeek-V4.1-Flash-1017"
    assert json.loads(rewritten)["model"] == "DeepSeek-V4.1-Flash-1214"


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

    # Occupy home_port with 2 unrelated inflight requests so skew == 2 triggers overload_fallback
    b1 = r.acquire("/v1/chat/completions", {"messages": [{"role": "user", "content": "filler-1"}]}, healthy_ports=(home_port,))
    b2 = r.acquire("/v1/chat/completions", {"messages": [{"role": "user", "content": "filler-2"}]}, healthy_ports=(home_port,))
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
    # The first placement is registered at acquire time, so the concurrent twin follows it as a hit.
    assert h1.reason == "hash_miss" and h2.reason == "sticky_hit"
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


# --------------------------------------------------------------------------------------------
# Wrong-replica regressions: stateful pins, probe flaps, first-turn races and sub-agent swarms
# --------------------------------------------------------------------------------------------

PORTS = (30001, 30002)


def _chat(*contents: str) -> dict:
    roles = ("user", "assistant")
    return {"messages": [{"role": roles[i % 2], "content": c} for i, c in enumerate(contents)]}


def _hold(router, n: int, port: int, tag: str):
    """Park `n` unrelated in-flight requests on `port`."""
    return [
        router.acquire("/v1/chat/completions", _chat(f"{tag} filler {i}"), healthy_ports=(port,))
        for i in range(n)
    ]


def test_previous_response_id_never_spills_on_overload():
    r = dp.HyperFlareDualRouter(ports=PORTS, max_inflight=4, max_skew=2)
    first = r.acquire("/v1/responses", {"input": "stateful opening question"}, healthy_ports=(30002,))
    r.release(first, ok=True, response_id="resp_owned_by_2")

    held = _hold(r, 6, 30002, "pin")  # owner is past both max_skew and max_inflight
    follow = r.acquire("/v1/responses", {"input": "next", "previous_response_id": "resp_owned_by_2"})
    assert (follow.port, follow.reason) == (30002, "sticky_hit")
    assert r.stats()["overload_fallbacks"] == 0
    r.release(follow, ok=True)
    for h in held:
        r.release(h)

    # Only an unhealthy owner moves a pinned request.
    moved = r.acquire(
        "/v1/responses",
        {"input": "again", "previous_response_id": "resp_owned_by_2"},
        healthy_ports=(30001,),
    )
    assert (moved.port, moved.reason) == (30001, "failover")


def test_response_id_subpaths_route_to_owning_backend():
    r = dp.HyperFlareDualRouter(ports=PORTS)
    first = r.acquire("/v1/responses", {"input": "stored response please"}, healthy_ports=(30002,))
    r.release(first, ok=True, response_id="resp-on-2")

    for path in ("/v1/responses/resp-on-2", "/v1/responses/resp-on-2/cancel", "/v1/responses/resp-on-2/input_items/"):
        lease = r.acquire(path, None)
        assert (lease.port, lease.reason, lease.tracked) == (30002, "pinned_path", False), path

    # Unknown id, dead owner and unrelated paths keep the plain passthrough.
    assert r.acquire("/v1/responses/resp-unknown", None).reason == "passthrough"
    assert r.acquire("/v1/responses/resp-on-2", None, healthy_ports=(30001,)).port == 30001
    assert r.acquire("/v1/embeddings", None).reason == "passthrough"
    assert r.stats()["inflight_reqs"] == [0, 0]


def _fake_probe_factory(probe, states: dict):
    """states[port] in {"ok", "timeout", "down"}; mirrors what `_probe_models` reports."""

    def fake(port: int, auth_key: str | None = None):
        st = states.get(port, "down")
        if st == "ok":
            return True, "DeepSeek-V4.1-Flash"
        if st == "timeout":
            probe._timed_out_ports.add(port)
        return False, ""

    return fake


def test_probe_timeout_flap_keeps_backend_and_sticky_table():
    probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=PORTS, cache_ttl_s=0.0)
    states = {30001: "ok", 30002: "ok"}
    probe._probe_models = _fake_probe_factory(probe, states)  # type: ignore[method-assign]
    router = dp.HyperFlareDualRouter(ports=PORTS)
    probe.on_backend_switch(router.reset)

    homes = {}
    for i in range(12):
        lease = router.acquire("/v1/chat/completions", _chat(f"flap session {i}"), healthy_ports=probe.detect()["ports"])
        homes[i] = lease.port
        router.release(lease)
    assert set(homes.values()) == set(PORTS)

    # One busy-timeout on :30002 is tolerated; the second consecutive one drops it.
    states[30002] = "timeout"
    assert probe.detect()["ports"] == [30001, 30002]
    assert probe.detect()["ports"] == [30001]
    states[30002] = "ok"
    assert probe.detect()["ports"] == [30001, 30002]
    assert router.stats()["resets"] == 0

    # After the flap every warm session is still routed to its original backend.
    for i in reversed(range(12)):
        lease = router.acquire(
            "/v1/chat/completions", _chat(f"flap session {i}", "a", "turn 2"), healthy_ports=probe.detect()["ports"]
        )
        assert (lease.port, lease.reason) == (homes[i], "sticky_hit")
        router.release(lease)


def test_probe_refused_drops_immediately_and_full_outage_or_mode_switch_resets():
    probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=30000, hf_ports=PORTS, cache_ttl_s=0.0)
    states = {30000: "down", 30001: "ok", 30002: "ok"}
    probe._probe_models = _fake_probe_factory(probe, states)  # type: ignore[method-assign]
    resets = []
    probe.on_backend_switch(lambda: resets.append(1))

    assert probe.detect()["ports"] == [30001, 30002]
    states[30002] = "down"  # refused / non-200: no grace period
    assert probe.detect()["ports"] == [30001]
    assert resets == []  # losing one of two ports is not a switch

    states[30001] = "down"
    assert probe.detect()["online"] is False
    assert len(resets) == 1  # full outage

    states[30001] = states[30002] = "ok"
    assert probe.detect()["mode"] == "hyperflare-4x2"
    states[30000] = "ok"
    assert probe.detect()["mode"] == "tp8-dp8"
    assert len(resets) == 2  # mode switch


def test_probe_real_socket_timeout_is_debounced():
    import socket

    hung = socket.socket()
    hung.bind(("127.0.0.1", 0))
    hung.listen(8)  # accepts the TCP handshake but never answers -> read timeout
    srv, live_port, _ = _start_mock_backend("DeepSeek-V4.1-Flash")
    hung_port = hung.getsockname()[1]
    try:
        probe = dp.BackendModeProbe(
            host="127.0.0.1", tp8_port=0, hf_ports=(live_port, hung_port), cache_ttl_s=0.0, timeout_s=0.2
        )
        # Never seen alive: a timing-out port gets no grace.
        assert probe.detect()["ports"] == [live_port]
        probe._last_hf_live = (live_port, hung_port)  # pretend it was serving a moment ago
        probe._timeout_fails[hung_port] = 0
        assert probe.detect()["ports"] == [live_port, hung_port]
        assert probe.detect()["ports"] == [live_port]
    finally:
        hung.close()
        srv.shutdown()
        srv.server_close()


def test_concurrent_first_turn_requests_share_one_backend():
    r = dp.HyperFlareDualRouter(ports=PORTS)
    opening = _chat("brand new session, first message")
    a = r.acquire("/v1/chat/completions", opening)
    b = r.acquire("/v1/chat/completions", opening)  # arrives while `a` is still streaming
    c = r.acquire("/v1/chat/completions", _chat("brand new session, first message", "partial", "follow"))
    assert a.reason == "least_loaded"
    assert (b.port, b.reason) == (a.port, "sticky_hit")
    assert (c.port, c.reason) == (a.port, "sticky_hit")


def test_swarm_subagents_spread_instead_of_piling_on_main_session_backend():
    r = dp.HyperFlareDualRouter(ports=PORTS, max_inflight=16, max_skew=10)
    hdr = {"x-session-id": "swarm-session"}
    main = ["main task"]
    lease = r.acquire("/v1/chat/completions", _chat(*main), headers=hdr, raw_len=400_000)
    home = lease.port
    r.release(lease)

    subs = [r.acquire("/v1/chat/completions", _chat(f"sub-agent {i} brief"), headers=hdr) for i in range(16)]
    split = [sum(s.port == p for s in subs) for p in PORTS]
    assert split == [8, 8]
    assert r.stats()["overload_fallbacks"] == 0

    # The main session returns while the swarm is in flight: it must stay on its warm backend.
    main += ["delegating", "sub-agent 0 reported"]
    back = r.acquire("/v1/chat/completions", _chat(*main), headers=hdr, raw_len=400_000)
    assert (back.port, back.reason) == (home, "sticky_hit")
    r.release(back)

    # Every sub-agent keeps its own backend on later turns, in any arrival order.
    first_ports = [s.port for s in subs]
    for s in subs:
        r.release(s)
    turn2 = [
        r.acquire("/v1/chat/completions", _chat(f"sub-agent {i} brief", "ok", "tool result"), headers=hdr)
        for i in reversed(range(16))
    ]
    assert [t.port for t in turn2] == list(reversed(first_ports))
    assert all(t.reason == "sticky_hit" for t in turn2)


def test_session_key_still_wins_ties_and_keyless_bodies():
    r = dp.HyperFlareDualRouter(ports=PORTS, max_inflight=16, max_skew=10)
    hdr = {"x-session-id": "s-1"}
    first = r.acquire("/v1/chat/completions", _chat("opening"), headers=hdr, healthy_ports=(30002,))
    r.release(first)

    # Idle cluster + rewritten history: the session's backend is preferred (tie-break).
    compacted = r.acquire("/v1/chat/completions", _chat("compacted summary"), headers=hdr)
    assert (compacted.port, compacted.reason) == (30002, "sticky_hit")
    r.release(compacted)

    # No prefix hashes at all (short completion prompt): the session key stays a hard pin under load.
    held = _hold(r, 3, 30002, "tie")
    short = r.acquire("/v1/completions", {"prompt": "hi"}, headers=hdr)
    assert (short.port, short.reason) == (30002, "sticky_hit")
    for h in held + [short]:
        r.release(h)


def test_large_warm_context_ignores_skew_but_respects_hard_cap():
    def warm_router(**kw):
        r = dp.HyperFlareDualRouter(ports=PORTS, max_inflight=16, max_skew=4, **kw)
        lease = r.acquire("/v1/chat/completions", _chat("big ctx"), healthy_ports=(30001,))
        r.release(lease)
        return r

    turn2 = _chat("big ctx", "a", "u2")

    r = warm_router()
    held = _hold(r, 6, 30001, "skew")  # skew 6 >= max_skew 4
    small = r.acquire("/v1/chat/completions", turn2, raw_len=4_000)
    assert small.reason == "overload_fallback" and small.port == 30002
    r.release(small)
    big = r.acquire("/v1/chat/completions", turn2, raw_len=400_000)  # ~100K tokens
    assert (big.port, big.reason) == (30001, "sticky_hit")
    r.release(big)

    held += _hold(r, 10, 30001, "cap")  # 16 in flight == max_inflight
    capped = r.acquire("/v1/chat/completions", turn2, raw_len=400_000)
    assert capped.reason == "overload_fallback" and capped.port == 30002

    # Both backends saturated: spilling buys nothing, so the warm backend keeps the session.
    held += _hold(r, 16, 30002, "full")
    assert r.acquire("/v1/chat/completions", turn2, raw_len=4_000).port == 30001
    for h in held:
        r.release(h)

    off = warm_router(skew_exempt_tokens=0)
    held = _hold(off, 6, 30001, "off")
    assert off.acquire("/v1/chat/completions", turn2, raw_len=400_000).reason == "overload_fallback"


def test_spilled_new_session_keeps_its_first_backend():
    r = dp.HyperFlareDualRouter(ports=PORTS, max_inflight=16, max_skew=2, miss_policy="hash")
    probe_payload = _chat("homeless session opening")
    natural = dp.HyperFlareDualRouter(ports=PORTS, miss_policy="hash").acquire("/v1/chat/completions", probe_payload).port
    other = PORTS[1 - PORTS.index(natural)]

    held = _hold(r, 3, natural, "spill")
    spilled = r.acquire("/v1/chat/completions", probe_payload)
    assert (spilled.port, spilled.reason, spilled.had_home) == (other, "overload_fallback", False)
    r.release(spilled)
    for h in held:
        r.release(h)

    nxt = r.acquire("/v1/chat/completions", _chat("homeless session opening", "a", "u2"))
    assert (nxt.port, nxt.reason) == (other, "sticky_hit")


def test_hash_miss_policy_spreads_swarm_sharing_one_session_key():
    r = dp.HyperFlareDualRouter(ports=PORTS, max_inflight=64, max_skew=64, miss_policy="hash")
    hdr = {"x-session-id": "one-session"}
    r.release(r.acquire("/v1/chat/completions", _chat("main"), headers=hdr))
    ports = {
        r.acquire("/v1/chat/completions", _chat(f"hash sub-agent {i}"), headers=hdr).port for i in range(24)
    }
    assert ports == set(PORTS)


def test_standalone_router_accepts_chunked_request_body_and_keeps_sticky():
    import socket

    import standalone_4x2_router as sr

    srv_a, port_a, recv_a = _start_mock_backend("DeepSeek-V4.1-Flash")
    srv_b, port_b, recv_b = _start_mock_backend("DeepSeek-V4.1-Flash")
    probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=(port_a, port_b), cache_ttl_s=60.0)
    router = dp.HyperFlareDualRouter(ports=(port_a, port_b))
    server = sr.StreamingRouterHTTPServer(("127.0.0.1", 0), sr.make_streaming_router_handler(probe, router))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post_chunked(payload: dict) -> tuple[bytes, bytes]:
        raw = json.dumps(payload).encode()
        cut = len(raw) // 2
        wire = b"".join(b"%x\r\n%s\r\n" % (len(c), c) for c in (raw[:cut], raw[cut:])) + b"0\r\n\r\n"
        with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=5) as sock:
            sock.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                b"Connection: close\r\nTransfer-Encoding: chunked\r\n\r\n" + wire
            )
            data = b""
            while chunk := sock.recv(65536):
                data += chunk
        head, _, body = data.partition(b"\r\n\r\n")
        return head, body

    try:
        msgs = [{"role": "user", "content": "chunked session opening"}]
        head1, body1 = post_chunked({"model": "DeepSeek-V4.1-Flash", "messages": msgs})
        assert head1.startswith(b"HTTP/1.1 200"), head1
        first_port = json.loads(body1)["backend_port"]
        got = (recv_a if first_port == port_a else recv_b)[-1]
        assert got["body"]["messages"] == msgs  # the body really reached the backend

        msgs = msgs + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "turn 2"}]
        head2, body2 = post_chunked({"model": "DeepSeek-V4.1-Flash", "messages": msgs})
        assert json.loads(body2)["backend_port"] == first_port
        assert b"X-HF-Route: sticky_hit" in head2
    finally:
        server.shutdown()
        server.server_close()
        for s_ in (srv_a, srv_b):
            s_.shutdown()
            s_.server_close()


def test_agents_sharing_identical_first_message_settle_on_their_own_backend():
    r = dp.HyperFlareDualRouter(ports=PORTS, max_inflight=32, max_skew=20)
    brief = "identical brief handed to every sub-agent"
    n = 16  # below max_skew, so the identical first turn is not spilled

    # Turn 1 is byte-identical for everyone, so all of it legitimately lands on one backend.
    first = [r.acquire("/v1/chat/completions", _chat(brief)) for _ in range(n)]
    assert {lease.port for lease in first} == {first[0].port}
    for lease in first:
        r.release(lease)

    def turn(i: int, k: int) -> dict:
        extra: list[str] = []
        for j in range(k):
            extra += [f"agent {i} answer {j}", f"agent {i} tool result {j}"]
        return _chat(brief, *extra)

    # Turn 2: answers diverge. The agents arrive concurrently and must spread, not pile up.
    second = [r.acquire("/v1/chat/completions", turn(i, 1)) for i in range(n)]
    assert [sum(lease.port == p for lease in second) for p in PORTS] == [n // 2, n // 2]
    assert r.stats()["overload_fallbacks"] == 0
    assert r.stats()["branch_spreads"] >= n // 2 - 1
    homes = [lease.port for lease in second]
    for lease in second:
        r.release(lease)

    # Later turns: every agent stays on the backend its own continuation was pinned to,
    # whatever the arrival order and whoever wrote the shared first-message entry last.
    for k in (2, 3, 4):
        order = list(range(n))
        if k % 2:
            order.reverse()
        leases = {i: r.acquire("/v1/chat/completions", turn(i, k)) for i in order}
        assert [leases[i].port for i in range(n)] == homes
        assert all(lease.reason == "sticky_hit" for lease in leases.values())
        for lease in leases.values():
            r.release(lease)


def test_branch_spilled_by_overload_keeps_spill_backend_but_linear_session_returns_home():
    r = dp.HyperFlareDualRouter(ports=PORTS, max_inflight=16, max_skew=2)
    base = ["shared opening", "shared answer", "shared follow-up"]  # a deep (non-root) shared prefix
    lease = r.acquire("/v1/chat/completions", _chat(*base), healthy_ports=(30001,))
    r.release(lease)
    linear = r.acquire("/v1/chat/completions", _chat(*base, "A1", "A2"))
    assert (linear.port, linear.reason) == (30001, "sticky_hit")
    r.release(linear)

    held = _hold(r, 3, 30001, "deep")
    # A sibling conversation branching off the same 3-message prefix is spilled...
    fork = r.acquire("/v1/chat/completions", _chat(*base, "B1", "B2"))
    assert (fork.port, fork.reason, fork.tail_only) == (30002, "overload_fallback", True)
    # ...and so is the original conversation's next turn.
    spilled = r.acquire("/v1/chat/completions", _chat(*base, "A1", "A2", "A3", "A4"))
    assert (spilled.port, spilled.reason, spilled.tail_only) == (30002, "overload_fallback", False)
    for h in held + [fork, spilled]:
        r.release(h)

    # The fork has no other home: it stays where it was spilled.
    fork_next = r.acquire("/v1/chat/completions", _chat(*base, "B1", "B2", "B3", "B4"))
    assert (fork_next.port, fork_next.reason) == (30002, "sticky_hit")
    # The linear session returns to its warm home, and the shared prefix never moved.
    linear_next = r.acquire("/v1/chat/completions", _chat(*base, "A1", "A2", "A3", "A4", "A5", "A6"))
    assert (linear_next.port, linear_next.reason) == (30001, "sticky_hit")
    assert r.acquire("/v1/chat/completions", _chat(*base)).port == 30001


def test_regenerated_reply_deep_in_one_conversation_stays_on_warm_backend():
    r = dp.HyperFlareDualRouter(ports=PORTS, max_inflight=16, max_skew=10)
    convo = ["q1", "a1", "q2", "a2", "q3"]
    r.release(r.acquire("/v1/chat/completions", _chat(*convo), healthy_ports=(30002,)))
    r.release(r.acquire("/v1/chat/completions", _chat(*convo, "a3", "q4")))
    busy = _hold(r, 2, 30002, "regen")  # home is busier than the other backend, but not overloaded

    # Edit of the last question / regenerate: a branch, but with a large shared prefix -> stay warm.
    regen = r.acquire("/v1/chat/completions", _chat(*convo, "a3-regenerated", "q4-edited"))
    assert (regen.port, regen.reason) == (30002, "sticky_hit")
    assert r.stats()["branch_spreads"] == 0
    for h in busy + [regen]:
        r.release(h)


def test_probe_uses_health_endpoint_not_only_static_models_catalog():
    state = {"health": 200}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/health":
                code, body = state["health"], b'{"status":"ok"}'
            elif self.path == "/v1/models":
                code, body = 200, b'{"data":[{"id":"DeepSeek-V4.1-Flash"}]}'  # static, always 200
            else:
                code, body = 404, b"{}"
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=(port,), cache_ttl_s=0.0)
        assert probe.detect()["ports"] == [port]
        assert probe.detect()["upstream_model"] == "DeepSeek-V4.1-Flash"
        state["health"] = 503  # runtime unhealthy while the model catalog still answers 200
        assert probe.detect()["online"] is False
        state["health"] = 404  # backend without /health: fall back to /v1/models
        assert probe.detect()["ports"] == [port]
    finally:
        srv.shutdown()
        srv.server_close()


def test_probe_clears_hf_timeout_grace_after_switching_to_tp8():
    probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=30000, hf_ports=PORTS, cache_ttl_s=0.0)
    states = {30000: "down", 30001: "ok", 30002: "ok"}
    probe._probe_models = _fake_probe_factory(probe, states)  # type: ignore[method-assign]

    assert probe.detect()["mode"] == "hyperflare-4x2"
    states[30000] = "ok"
    states[30001] = states[30002] = "down"
    assert probe.detect()["mode"] == "tp8-dp8"

    # Switching back: a fresh timeout on HF ports must NOT get stale grace from the old HF session.
    states[30000] = "down"
    states[30001] = states[30002] = "timeout"
    assert probe.detect()["online"] is False


def test_standalone_router_rejects_malformed_and_oversized_chunked_body():
    import socket

    import standalone_4x2_router as sr

    srv_a, port_a, _ = _start_mock_backend("DeepSeek-V4.1-Flash")
    probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=(port_a,), cache_ttl_s=60.0)
    router = dp.HyperFlareDualRouter(ports=(port_a,))
    server = sr.StreamingRouterHTTPServer(("127.0.0.1", 0), sr.make_streaming_router_handler(probe, router))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def send_raw_chunked(wire: bytes) -> bytes:
        with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=5) as sock:
            sock.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                b"Connection: close\r\nTransfer-Encoding: chunked\r\n\r\n" + wire
            )
            data = b""
            while chunk := sock.recv(65536):
                data += chunk
        return data.partition(b"\r\n\r\n")[0]

    try:
        # Missing CRLF after chunk payload -> 400
        head_bad = send_raw_chunked(b"4\r\nabcdBAD0\r\n\r\n")
        assert head_bad.startswith(b"HTTP/1.1 400"), head_bad

        # Declared chunk larger than MAX_BODY_BYTES -> 413
        oversized_hex = f"{sr.MAX_BODY_BYTES + 1:x}".encode("ascii")
        head_big = send_raw_chunked(oversized_hex + b"\r\n")
        assert head_big.startswith(b"HTTP/1.1 413"), head_big
    finally:
        server.shutdown()
        server.server_close()
        srv_a.shutdown()
        srv_a.server_close()


def test_anthropic_top_level_system_and_responses_instructions_isolation():
    """Top-level Anthropic `system` and OpenAI `/v1/responses` `instructions` must separate projects
    sharing identical short user turns, while ignoring rolling `cache_control` mutations."""
    msg_proj_a_t1 = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "system": [{"type": "text", "text": "You work on Repo Alpha", "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": "continue"}],
    }
    msg_proj_a_t2 = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "system": "You work on Repo Alpha",
        "messages": [
            {"role": "user", "content": "continue"},
            {"role": "assistant", "content": "Done step 1."},
            {"role": "user", "content": "next"},
        ],
    }
    msg_proj_b_t1 = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "system": "You work on Repo Beta",
        "messages": [{"role": "user", "content": "continue"}],
    }
    ha1 = dp.extract_prefix_hashes(msg_proj_a_t1, "/v1/messages")
    ha2 = dp.extract_prefix_hashes(msg_proj_a_t2, "/v1/messages")
    hb1 = dp.extract_prefix_hashes(msg_proj_b_t1, "/v1/messages")
    assert ha1 and ha2 and hb1
    assert ha1[0] == ha2[0], "Same Anthropic system (str vs block+cache_control) must stay sticky across turns"
    assert ha1[0] != hb1[0], "Different Anthropic top-level `system` prompts must not collide on short user turn"

    # OpenAI /v1/responses top-level `instructions`
    resp_a = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "instructions": "Project Alpha assistant",
        "input": "run tests",
    }
    resp_a_t2 = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "instructions": "Project Alpha assistant",
        "input": [
            {"role": "user", "content": "run tests"},
            {"role": "assistant", "content": "All passed."},
            {"role": "user", "content": "summarize"},
        ],
    }
    resp_b = {
        "model": "DeepSeek-V4.1-Flash-1017",
        "instructions": "Project Beta assistant",
        "input": "run tests",
    }
    ra1 = dp.extract_prefix_hashes(resp_a, "/v1/responses")
    ra2 = dp.extract_prefix_hashes(resp_a_t2, "/v1/responses")
    rb1 = dp.extract_prefix_hashes(resp_b, "/v1/responses")
    assert ra1 and ra2 and rb1
    assert ra1[0] == ra2[0], "Same Responses instructions + turn1 must stay sticky across turns"
    assert ra1[0] != rb1[0], "Different Responses `instructions` must not collide on identical turn1"


def test_standalone_router_http11_keepalive_and_chunked_sse_reuse():
    """HTTP/1.1 clients must reuse a single persistent TCP socket across JSON & streaming SSE requests."""
    import http.client
    import standalone_4x2_router as sr

    sse_payload = (
        b'data: {"id":"cmpl-ka","model":"DeepSeek-V4.1-Flash","choices":[{"delta":{"content":"hi"}}]}\n\n'
        b'data: [DONE]\n\n'
    )

    class SseMock(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/health":
                body = b'{"status":"ok"}'
            elif self.path == "/v1/models":
                body = b'{"object":"list","data":[{"id":"DeepSeek-V4.1-Flash","object":"model"}]}'
            else:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n:
                self.rfile.read(n)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(sse_payload[:28])
            self.wfile.flush()
            self.wfile.write(sse_payload[28:])
            self.wfile.flush()

    srv_a = ThreadingHTTPServer(("127.0.0.1", 0), SseMock)
    port_a = srv_a.server_address[1]
    threading.Thread(target=srv_a.serve_forever, daemon=True).start()

    probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=(port_a,), cache_ttl_s=60.0)
    router = dp.HyperFlareDualRouter(ports=(port_a,))
    r_srv = sr.StreamingRouterHTTPServer(
        ("127.0.0.1", 0), sr.make_streaming_router_handler(probe, router, api_key="ka-key")
    )
    r_port = r_srv.server_address[1]
    threading.Thread(target=r_srv.serve_forever, daemon=True).start()

    conn = http.client.HTTPConnection("127.0.0.1", r_port, timeout=5)
    try:
        # 1. /health over HTTP/1.1 Keep-Alive
        conn.request("GET", "/health", headers={"Connection": "keep-alive"})
        r1 = conn.getresponse()
        r1.read()
        assert r1.status == 200 and r1.version == 11 and r1.will_close is False
        sock_id = id(conn.sock)

        # 2. /v1/models on the EXACT SAME socket
        conn.request("GET", "/v1/models", headers={"Authorization": "Bearer ka-key", "Connection": "keep-alive"})
        r2 = conn.getresponse()
        m2 = json.loads(r2.read())
        assert r2.status == 200 and r2.will_close is False and id(conn.sock) == sock_id
        assert "DeepSeek-V4.1-Flash-1214" in {x["id"] for x in m2["data"]}

        # 3. Streaming SSE POST on the EXACT SAME socket (must use Transfer-Encoding: chunked and stay open!)
        body = json.dumps({"model": "DeepSeek-V4.1-Flash-1017", "messages": [{"role": "user", "content": "ping"}]}).encode()
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Authorization": "Bearer ka-key", "Content-Type": "application/json", "Connection": "keep-alive"},
        )
        r3 = conn.getresponse()
        raw3 = r3.read()
        assert r3.status == 200 and r3.chunked is True and r3.will_close is False and id(conn.sock) == sock_id
        assert b'"model":"DeepSeek-V4.1-Flash-1017"' in raw3 and b"[DONE]" in raw3

        # 4. Follow-up streaming SSE POST STILL reusing the EXACT SAME socket!
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Authorization": "Bearer ka-key", "Content-Type": "application/json", "Connection": "keep-alive"},
        )
        r4 = conn.getresponse()
        raw4 = r4.read()
        assert r4.status == 200 and r4.chunked is True and r4.will_close is False and id(conn.sock) == sock_id
        assert b'"model":"DeepSeek-V4.1-Flash-1017"' in raw4
    finally:
        conn.close()
        r_srv.shutdown()
        r_srv.server_close()
        srv_a.shutdown()
        srv_a.server_close()


def test_standalone_router_http11_keepalive_tcp_nodelay_chunked_sse_and_upstream_pool():
    """Verify HTTP/1.1 Keep-Alive socket reuse across /health, /v1/models, JSON, and chunked SSE,
    plus TCP_NODELAY, upstream Keep-Alive pool reuse/stale-socket recovery, and single-port TP8 mode."""
    import http.client
    import socket

    import standalone_4x2_router as sr

    backend_state = {"peer_ports": [], "close_next": False, "nodelay_seen": []}

    class KeepAliveBackendHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def _finish_conn(self) -> bool:
            if backend_state["close_next"]:
                backend_state["close_next"] = False
                self.close_connection = True
                return True
            self.close_connection = False
            return False

        def do_GET(self):
            backend_state["peer_ports"].append(self.client_address[1])
            if self.path == "/health":
                body = b'{"status":"ok"}'
            else:
                body = json.dumps({"object": "list", "data": [{"id": "DeepSeek-V4.1-Flash-1214"}]}).encode()
            closing = self._finish_conn()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close" if closing else "keep-alive")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_POST(self):
            backend_state["peer_ports"].append(self.client_address[1])
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length))
            closing = self._finish_conn()
            if req.get("stream"):
                chunks = [
                    b'data: {"id":"cmpl-1","model":"DeepSeek-V4.1-Flash-1214","choices":[{"delta":{"content":"hi"}}]}\n\n',
                    b"data: [DONE]\n\n",
                ]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Connection", "close" if closing else "keep-alive")
                self.end_headers()
                for c in chunks:
                    self.wfile.write(f"{len(c):x}\r\n".encode("ascii") + c + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            else:
                body = json.dumps(
                    {"id": "cmpl-2", "model": "DeepSeek-V4.1-Flash-1214", "choices": [{"message": {"content": "ok"}}]}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close" if closing else "keep-alive")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

    backend = ThreadingHTTPServer(("127.0.0.1", 0), KeepAliveBackendHandler)
    threading.Thread(target=backend.serve_forever, daemon=True).start()
    bport = backend.server_address[1]

    # Single-port TP8 mode behind the unified :8000 router
    probe = dp.BackendModeProbe(host="127.0.0.1", tp8_port=0, hf_ports=(bport,), cache_ttl_s=60.0)
    router = dp.HyperFlareDualRouter(ports=(bport,), max_inflight=32)
    base_cls = sr.make_streaming_router_handler(probe, router, api_key="secret-k")

    class InspectingHandler(base_cls):
        def setup(self):
            super().setup()
            backend_state["nodelay_seen"].append(
                self.connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
            )

    server = sr.StreamingRouterHTTPServer(("127.0.0.1", 0), InspectingHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    rport = server.server_address[1]

    try:
        conn = http.client.HTTPConnection("127.0.0.1", rport, timeout=5)
        auth_hdrs = {"Authorization": "Bearer secret-k", "Content-Type": "application/json"}

        # 1. /health -> /v1/models -> JSON chat -> SSE chunked chat -> /v1/models on ONE persistent socket
        conn.request("GET", "/health")
        r1 = conn.getresponse()
        assert r1.version == 11 and r1.status == 200
        assert (r1.getheader("Connection") or "").lower() == "keep-alive"
        assert json.loads(r1.read())["backend_ports"] == [bport]
        client_local_port = conn.sock.getsockname()[1]

        conn.request("GET", "/v1/models", headers=auth_hdrs)
        r2 = conn.getresponse()
        assert r2.version == 11 and r2.status == 200
        assert (r2.getheader("Connection") or "").lower() == "keep-alive"
        _ = json.loads(r2.read())
        assert conn.sock.getsockname()[1] == client_local_port

        # Non-streaming JSON with model aliasing
        payload_json = json.dumps({"model": "DeepSeek-V4.1-Flash", "messages": [{"role": "user", "content": "a"}]})
        conn.request("POST", "/v1/chat/completions", body=payload_json, headers=auth_hdrs)
        r3 = conn.getresponse()
        assert r3.version == 11 and r3.status == 200
        assert (r3.getheader("Connection") or "").lower() == "keep-alive"
        assert json.loads(r3.read())["model"] == "DeepSeek-V4.1-Flash"
        assert conn.sock.getsockname()[1] == client_local_port

        # Streaming SSE over HTTP/1.1 chunked Keep-Alive with model-alias rewrite
        payload_sse = json.dumps(
            {"model": "DeepSeek-V4.1-Flash", "stream": True, "messages": [{"role": "user", "content": "b"}]}
        )
        conn.request("POST", "/v1/chat/completions", body=payload_sse, headers=auth_hdrs)
        r4 = conn.getresponse()
        assert r4.version == 11 and r4.status == 200
        assert (r4.getheader("Connection") or "").lower() == "keep-alive"
        assert "chunked" in (r4.getheader("Transfer-Encoding") or "").lower()
        sse_body = r4.read().decode("utf-8")
        assert '"model":"DeepSeek-V4.1-Flash"' in sse_body and "[DONE]" in sse_body
        assert conn.sock.getsockname()[1] == client_local_port

        # Follow-up request on the SAME socket after SSE + verify upstream pool reused backend socket
        conn.request("GET", "/v1/models", headers=auth_hdrs)
        r5 = conn.getresponse()
        assert r5.version == 11 and r5.status == 200
        _ = r5.read()
        assert conn.sock.getsockname()[1] == client_local_port
        assert any(v != 0 for v in backend_state["nodelay_seen"]), "TCP_NODELAY must be enabled"

        # Upstream socket reuse check: at least two proxied requests shared the same upstream peer port
        proxied_ports = backend_state["peer_ports"][-4:]
        assert len(set(proxied_ports)) < len(proxied_ports), f"expected upstream socket reuse, got {proxied_ports}"

        # Stale upstream socket recovery: force backend to close next connection, then send another request
        backend_state["close_next"] = True
        conn.request("GET", "/v1/models", headers=auth_hdrs)
        r6 = conn.getresponse()
        assert r6.status == 200
        _ = r6.read()
        conn.request("GET", "/v1/models", headers=auth_hdrs)
        r7 = conn.getresponse()
        assert r7.status == 200
        _ = r7.read()
        assert conn.sock.getsockname()[1] == client_local_port
        conn.close()

        # 2. HTTP/1.0 client requesting SSE gets Connection: close (no illegal chunked framing)
        with socket.create_connection(("127.0.0.1", rport), timeout=5) as sock:
            body_b = payload_sse.encode("utf-8")
            sock.sendall(
                b"POST /v1/chat/completions HTTP/1.0\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Authorization: Bearer secret-k\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(body_b)}\r\n\r\n".encode("ascii")
                + body_b
            )
            raw_10 = b""
            while chunk := sock.recv(65536):
                raw_10 += chunk
        hdr_10, _, body_10 = raw_10.partition(b"\r\n\r\n")
        assert hdr_10.startswith(b"HTTP/1.1 200")
        assert b"Connection: close" in hdr_10
        assert b"Transfer-Encoding: chunked" not in hdr_10
        assert b"[DONE]" in body_10
    finally:
        server.shutdown()
        server.server_close()
        backend.shutdown()
        backend.server_close()



def test_sticky_lru_default_250k_and_env_override(monkeypatch):
    monkeypatch.delenv("TF500_PROXY_STICKY_MAX_ENTRIES", raising=False)
    r_default = dp.HyperFlareDualRouter(ports=(30001, 30002))
    assert r_default.max_entries == 250_000
    monkeypatch.setenv("TF500_PROXY_STICKY_MAX_ENTRIES", "300000")
    r_env = dp.HyperFlareDualRouter(ports=(30001, 30002))
    assert r_env.max_entries == 300_000
    r_explicit = dp.HyperFlareDualRouter(ports=(30001, 30002), max_entries=50_000)
    assert r_explicit.max_entries == 50_000


def test_backend_mode_probe_single_port_tp8_label():
    probe_tp8 = dp.BackendModeProbe(tp8_port=0, hf_ports=(30000,))
    probe_tp8._probe_models = lambda port, auth_key=None: (port == 30000, "DeepSeek-V4.1-Flash-1214")
    res_tp8 = probe_tp8.detect()
    assert res_tp8["online"] is True
    assert res_tp8["ports"] == [30000]
    assert res_tp8["label"] == "HyperFlare · TP8"

    probe_4x2 = dp.BackendModeProbe(tp8_port=0, hf_ports=(30001, 30002))
    probe_4x2._probe_models = lambda port, auth_key=None: (port in (30001, 30002), "DeepSeek-V4.1-Flash-1214")
    res_4x2 = probe_4x2.detect()
    assert res_4x2["label"] == "HyperFlare · 4+4 (2/2)"

def test_standalone_router_hot_reload_subkeys_and_protected_master(tmp_path):
    """Master key always works; sub-keys hot-reload on create/delete/expiry without restart."""
    import json
    import time
    from pathlib import Path
    import sys

    deploy_dir = str(Path(__file__).resolve().parents[1] / "deploy")
    if deploy_dir not in sys.path:
        sys.path.insert(0, deploy_dir)
    import standalone_4x2_router as sr

    keys_file = tmp_path / "router.key.keys.json"
    auth = sr.ApiKeyAuthorizer(master_key="sk-master-fixed", keys_file=keys_file)

    assert auth.enabled is True
    assert auth.verify("sk-master-fixed") is True
    assert auth.verify("xfk_temp_1") is False
    assert auth.extra_key_count() == 0

    # Create a valid sub-key + an expired sub-key -> hot-reloads immediately
    keys_file.write_text(
        json.dumps(
            {
                "version": 1,
                "keys": [
                    {"id": "k1", "name": "test-1", "key": "xfk_temp_1", "expires_at": 0},
                    {"id": "k2", "name": "expired", "key": "xfk_expired", "expires_at": int(time.time()) - 10},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert auth.verify("sk-master-fixed") is True
    assert auth.verify("xfk_temp_1") is True
    assert auth.verify("xfk_expired") is False
    assert auth.extra_key_count() == 1

    # Delete sub-key -> immediately revoked, master key unaffected
    keys_file.write_text(json.dumps({"version": 1, "keys": []}), encoding="utf-8")
    assert auth.verify("xfk_temp_1") is False
    assert auth.verify("sk-master-fixed") is True
    assert auth.extra_key_count() == 0
