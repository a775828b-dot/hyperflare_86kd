# 将 HyperFlare 4+4 卡片与双后端切换挂入线上 `tf500` 的最小改动说明

> 原则：
> - **对外入口永远是 `:8000`**（`http://<HOST_IP>:8000/v1`），所有现有用户 Key（`proxy-keys.json` / `proxy-api-key`）、地址、模型名（`DeepSeek-V4.1-Flash-1017`）**100% 原封不动、无需客户重新填**；
> - **只是切换 `:8000` 背后的内部推理引擎**（`127.0.0.1:30000` ↔ `127.0.0.1:30001/30002`）；
> - **严格双卡互斥防御**：启动任一卡片，必先优雅停掉另一卡片（含残留子进程）并确认端口释放 + 8 卡显存 `< 2 GiB`。

## 1. 挂入 `/data/src/xtier_86kd/deploy/tf500_console.py`（约 20 行）
1. 将 `/data/hyperflare/src/hyperflare_86kd/deploy` 加入 `sys.path` 并导入 `tf500_console_card as hf_card`；
2. 在 `Tf500Console.__init__` 的 `models` 字典中并存两张卡片：
   ```python
   models = {
       MODEL_ID: dict(MODEL, config="tf500", build=build, tags=tags),
       hf_card.HF_MODEL_ID: dict(
           hf_card.HF_MODEL,
           config="tf500-hf",
           build=lambda opts, port: hf_card.build(opts, port, host=HOST),
           tags=hf_card.tags,
       ),
   }
   ```
3. **双卡互斥防御**：在 `Tf500Jobs._run(self, job, model, values)` 中 `console.stop()` 之后、`console.wait_gpu_free(model)` 之前插入：
   ```python
   ok_other, _ = hf_card.stop_other_backend(model, host=HOST)
   if not ok_other:
       raise RuntimeError("另一后端未能完全停止或端口未释放，已拒绝启动以防显存冲突")
   ```
   并在 `console_data()["texts"]["endpoint"]` 中统一展示对外网关入口 `http://<HOST_IP>:8000/v1 · DeepSeek-V4.1-Flash-1017`；
4. 在 `_models_ok`、`_expected_server`、`wait_ready`、`status()` 中按 `model == hf_card.HF_MODEL_ID` 分派到 `hf_card.models_ok()`、`hf_card.expected_server(pid)`、`hf_card.progress_from_log(log)`。

## 2. 挂入 `/data/src/xtier_86kd/deploy/tf500_api_proxy.py`（约 25 行）
1. 保持 `:8000` 端口、`/data/xtier-86kd-console/proxy-keys.json`、`proxy-api-key` 和 `proxy-access.jsonl` **完全不变**；
2. 导入 `tf500_dual_proxy as dual_proxy`，初始化并注册切换清表回调：
   ```python
   MODE_PROBE = dual_proxy.BackendModeProbe(
       host=BACKEND_HOST,
       tp8_port=BACKEND_PORT,
       hf_ports=(30001, 30002),
       tp8_key_fn=lambda: _key(BACKEND_KEY_FILE),
   )
   HF_ROUTER = dual_proxy.HyperFlareDualRouter(ports=(30001, 30002), max_inflight=16, max_skew=4)
   MODE_PROBE.on_backend_switch(DP_ROUTER.reset)
   MODE_PROBE.on_backend_switch(HF_ROUTER.reset)
   ```
3. `backend_target()` 返回 `MODE_PROBE.detect()`：
   - 当 `mode == "tp8-dp8"`（`:30000` 在线）：**原路径 100% 不变**（保留 `/v1/tokenize` 预算守卫）；
   - 当 `mode == "hyperflare-4x2"`（`:30001/:30002` 在线）：
     - 跳过 `/v1/tokenize` 预算检查（HyperFlare 原生执行 1,048,576 上下文限制）；
     - 经 `HF_ROUTER.acquire(...)` 选 `:30001` 或 `:30002`（不注入 `/data/sglang-api-key`）；
     - 建连 `conn.connect()` 若遇 `OSError`（刚切卡的 0–3 秒缓存窗口），立即 `MODE_PROBE.invalidate()` 重探测并重试一次新在线后端；
     - 请求体调 `dual_proxy.rewrite_model_alias(...)`，流式 SSE 响应逐行经 `dual_proxy.LineBufferedModelRewriter` 还原模型名，`/v1/models` 调 `dual_proxy.augment_models_payload(...)` 将 `DeepSeek-V4.1-Flash-1017` 置于首项——**确保客户端地址、Key、模型名零变更**。

## 3. 顺手修复 `crontab` watchdog 刷屏
```bash
crontab /data/hyperflare/src/hyperflare_86kd/deploy/crontab-watchdog.fixed
```
