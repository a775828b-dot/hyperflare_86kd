# 03 · 停机窗口导出、上线集成与 5 分钟回滚手册

> ⚠️ **严禁在白天高峰期（08:00–20:00 UTC+8）执行本手册的 GPU 步骤！**
> 线上存在 `customer-lan-20261124` 与 `lixin-招标信息抓取` 实时生产调用，务必确认 `:8000/health` 的 `inflight_reqs` 全为 `0` 且得到业务方停机确认后再执行。

---

## 一、停机前已全部完成的零影响准备
- [x] 服务器 `/data/src/xtier_86kd` 完整备份至 `/data/backups/xtier_86kd-pre-hyperflare-*.tar.gz`
- [x] `/data/hyperflare/` 隔离工具链（Rust `1.94.1`、`uv`、`nasm`、`protoc`、`pkg-config`）与最新 `main` 编译的 `/data/hyperflare/bin/flare` 就绪
- [x] `hyperflare_86kd` 独立 Recipe、双实例编排脚本、`:8100` 启动台卡片模块、`:8000` 双后端代理模块与离线 Mock 测试全绿

---

## 二、停机窗口执行步骤（约 30–45 分钟）

### Step 1：暂停线上 `:30000` 推理引擎（释放 GPU 0–3 / 0–7）
在 `:8100` 控制台点击停止，或确认无在途请求后停止当前 SGLang 进程，等待 `nvidia-smi` 显示 8 卡显存全部 `< 2 GiB`。

### Step 2：安装 Python `ignition[prepare]` 依赖并导出 84G 专属 TP4 Core（仅需导出一次）
```bash
source /data/hyperflare/src/hyperflare_86kd/deploy/env.sh
bash /data/hyperflare/src/hyperflare_86kd/deploy/export-86kd-tp4.sh
```
- 直接读取本机已有 `/data/models/DeepSeek-V4.1-Flash-1017`（免重下 476 GiB），独占 GPU `0,1,2,3` 编译调优并打包至 `/data/hyperflare/cores/ds41-86kd-tp4.safetensors`；
- 导出日志中核查：
  - 确认每卡固定占用 `~72–74 GiB`，剩余 KV 池 `~10.6M–11.6M` token；
  - 确认 `temperature` 范围 `[1e-6, 1.5]`、`served_model_name = DeepSeek-V4.1-Flash-1017`、Vision 4 槽与 DSpark 7-draft 已纳入 manifest。

### Step 3：挂入 `:8000` 后端双模式切换与启动台双卡互斥防御（并修 `crontab` watchdog）
按 [`deploy/patches/integrate_tf500.md`](../deploy/patches/integrate_tf500.md) 将 `tf500_console_card.py` 和 `tf500_dual_proxy.py` 挂入 `/data/src/xtier_86kd/deploy/`：
- **对外入口完全不变**：所有人的 API 地址（`http://<HOST_IP>:8000/v1`）、全部 Key（`proxy-keys.json` / `proxy-api-key`）和模型名（`DeepSeek-V4.1-Flash-1017`，含响应体与 `/v1/models` 首项）均无需修改；
- **双卡互斥防御**：启动任一卡片时，自动调用 `stop_other_backend()` 优雅停掉另一后端及其残留子进程，并确认旧端口关闭且 8 卡显存 `< 2 GiB` 后才允许拉起新引擎（`start-hyperflare-4x2.sh` 内亦有 `flock` + `sglang` 进程 + 显存硬门禁兜底）。
- 重载控制台与 `:8000` 代理，并应用 `deploy/crontab-watchdog.fixed`。

### Step 4：启动「HyperFlare · 4+4 极速模式（32并发）」卡片并跑验收门禁
1. 在 `:8100` 点击新卡片 **「DeepSeek V4.1 Flash 1017 · HyperFlare 4+4 极速模式」** 启动；
2. 观察 `:30001`（NUMA 0 / GPU 0–3）与 `:30002`（NUMA 1 / GPU 4–7）均健康就绪，检查 `:8000/health` 显示 `backend_mode: "hyperflare-4x2"`、`ports: [30001, 30002]`；
3. 运行验收门禁：
   ```bash
   python3 /data/hyperflare/src/hyperflare_86kd/bench/verify_4x2_gates.py \
     --base-url http://127.0.0.1:8000/v1 \
     --api-key-file /data/xtier-86kd-console/proxy-api-key
   ```

---

## 三、5 分钟一键回滚方案
任意时刻若实测不达预期或遇到业务兼容问题：
1. 在 `:8100` 直接点击原 **`ds41-86kd`（TP8 + DP8 · 64 并发 / 108M KV）** 卡片的「启动」按钮——启动台自动停掉 `:30001`/`:30002`、等 8 卡显存清空并拉回原 SGLang+XTier 服务（约 5 分钟就绪），`:8000` 代理自动切回 `:30000` DP8 路径；
2. 若连控制台/代理代码也想彻底还原，直接解压备份 `/data/backups/xtier_86kd-pre-hyperflare-*.tar.gz` 覆盖并重启 `:8100`/`:8000` 即可。
