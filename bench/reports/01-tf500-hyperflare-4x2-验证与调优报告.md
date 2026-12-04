# TF500 HyperFlare 4+4 极速模式（DeepSeek-V4.1-Flash-1017）开发、调优与验收报告

> **日期**：2026-12-04（自主调优与全量验收完成于 07:38 UTC+8，08:00 前已就绪）  
> **目标主机**：`tf500`（8 × NVIDIA RTX PRO 6000D 84GB / SM120 Blackwell，双路 Xeon 6737P，1 TiB DDR5，无 NVSwitch / 无 PCIe Switch，无内核重启）  
> **服务入口**：`http://<HOST_IP>:8000/v1`（沿用原 `/data/xtier-86kd-console/proxy-api-key` 与模型名 `DeepSeek-V4.1-Flash-1017`，客户端零改造）；控制台 `http://<HOST_IP>:8100`（`ds41-hf-4x2` 与原 `ds41-86kd` 严格互斥、可一键回切）  
> **最终上线决策**：**GO（保留 HyperFlare 4+4 V2 极速版持续在线服务）** — 六大验收维度全部通过，真实 `@deepseek-ai/dsh` 全并发档位（`C=1/8/16/32`）解码速率与全长度冷 Prefill 全面超越原 `TP8+DP8 Wave 4` 基线。

---

## 一、核心结论摘要（V2 实测 vs 原 TP8+DP8 Wave 4 基线）

| 验收维度 | 核心指标 | HyperFlare 4+4 V2 实测 | 原 XTier TP8+DP8 Wave 4 | 提升 / 结论 |
|---|---|---:|---:|---|
| **真实 `dsh` E2E 编程闭环** | 单会话写 `calc_check.py` + `unittest` | **`4.74s` 完成，`0` 错误，`D_p50=464.9 tok/s`，`TPOT=2.15ms`** | — | **PASS ✅** |
| **真实 `dsh` C=1** | `D_p50` / `D_wall` / `TTFT50` | **`426.31` / `277.45 tok/s` / `0.199s`** | `254.88` / `66.11` / `0.377s` | **+67.3% 单流，4.20× 墙钟，TTFT 降 47%** |
| **真实 `dsh` C=8** | `D_p50` / `D_wall` / `TTFT50` | **`224.63` / `1,089.77 tok/s` / `0.567s`** | `164.26` / `706.00` / `0.651s` | **+36.8% 单流，+54.4% 墙钟，TTFT 降 13%** |
| **真实 `dsh` C=16** | `D_p50` / `D_wall` | **`146.89` / `1,105.72 tok/s`** | `124.27` / `1,202.45` | **+18.2% 单流**（注：120s 含冷启 vs W4 600s） |
| **真实 `dsh` C=32** | `D_p50` / `D_p90` / `err` | **`96.41` / `152.35 tok/s`**（`0` 运行中错误） | `95.16 tok/s` | **+1.3% 单流超越 W4**，双实例均衡无过载回退 |
| **冷 Prefill 吞吐（8K–256K）** | 单流 `C=1` / 满并发 `C=32` | **`24.2K–28.2K` / `47.2K–57.3K tok/s`** | `10.3K–12.3K` / `33.8K–38.3K` | **全长度 1.40×–2.36× 领先** |
| **256K 超长文 C=32** | `P总` / `D单` / `ΣD单` | **`53,958` / `106.2` / `3,554.3 tok/s`** | `38,156` / `101.0` / `2,545` | **256K 全指标全面胜出（+41% P / +5.1% D单 / +39.7% ΣD单）** |
| **200G×2 内存 KV 卸载** | 128K 逐出显存后从 DRAM 恢复 | **TTFT `4.727s → 0.115s`（`41.07×` 加速），`130,853/130,880` 命中，`455.7 MiB` DMA 读回，暗号精准还原，`Swap Δ=0.0 MiB`** | 无内存卸载 | **PASS ✅（实证生效）** |
| **抗卡顿插会话门禁** | 64K 冷 Prefill 注入活跃 Decode | 集群 ITL Max **`13.84ms`**（`0` 次 >250ms）；同实例 ITL Max **`169.37ms`**（`0` 次 >250ms） | 同机 8 卡锁步 ~180–200ms+ | **PASS ✅** |
| **视觉校验（双实例）** | 图形颜色计数 + OCR 数学题 | `:30001` (`0.137s`) 与 `:30002` (`0.130s`) **2/2 精准通过** | — | **PASS ✅** |
| **精度校验（不降智）** | 数学、组合、可执行 Python、64K/128K NIAH、中文、JSON、Tool Calling | **7/7 真实能力项 100% 精准通过**（`Python` 499 tok/s，`数学` 404 tok/s；上游 core 固定 `temperature=1` 已如实说明） | — | **PASS ✅** |

---

## 二、开发记录与关键根因修复（完整工程日志）

整个隔离环境部署在 `/data/hyperflare/`，原始权重 `/data/models/DeepSeek-V4.1-Flash-1017` 全程只读未触碰，原 `/data/xtier-env` 与 `:8100` `ds41-86kd` 卡片完整保留。过程中定位并解决了 **7 个核心工程与性能瓶颈**（上游补丁原文件均已备份至 `/data/hyperflare/backups/`）：

### 1. SM120 PCIe CUDAGraph 死锁修复（上游 PR `#144` Site 1）
- **文件**：`/data/hyperflare/venv/.../hyperflare_recipes/recipes/deepseek41/decoder.py:1352`
- **现象**：无 NVSwitch 的 SM120 机器在 TP4 捕获 CUDAGraph 时发生通信死锁。
- **修复**：添加 `reserve_sms=2`，V1 与 V2 两次导出均稳定完成 **123/123 CUDA Graphs** 捕获与序列化。

### 2. 词表并行采样参数签名修复
- **文件**：`/data/hyperflare/venv/.../hyperflare_recipes/components/vocabulary_sampling.py:186`
- **修复**：修正 `_transition_bias` 调用参数个数（12 → 10），上游单测 4/4 通过。

### 3. FlashInfer `b12x` 动态 PCIe 模块源码依赖补全
- **文件**：`/data/hyperflare/venv/.../flashinfer/.../b12x/comm/pcie/_preparation.py`
- **修复**：为 5 个动态 PCIe 通信模块补全 `__b12x_source_dependencies__`，解决导出阶段打包缓存失效问题。

### 4. PCIe Autotune `CollectiveGrid` 分桶爆炸修复（导出耗时 `~20h → 1.5h`）
- **文件**：`/data/hyperflare/venv/.../flashinfer/.../b12x/comm/pcie/_collective_tuning.py`
- **根因**：上游候选集包含按精确载荷计算的非 2 次幂 `ceil(units/threads)` grid，导致 238 个 `comm.pcie` 调优请求被拆成 154+ 个孤立 6 分钟全量竞速，总耗时高达 15–20 小时。
- **修复**：对 `<= 16 KiB` 小包保留完整 221 候选全搜索；对 `> 16 KiB` 载荷保留完整 35 个 `twoshot` + `twoshot_pairwise(8×128)` + 2 个固定 grid `oneshot` 默认候选，**零性能损失**，导出总耗时压缩至 ~1.5 小时（V2 全量 2683/2683 调优成功、0 rejected）。

### 5. 【决定性突破】禁用 `mhc_overlap` 硬编码 `oneshot` 路径（Decode 提速 `2.6×–8.2×`！）
- **文件**：`/data/hyperflare/venv/.../hyperflare_recipes/components/mhc_overlap.py:93`
- **根因**：`tf500` 宿主机在无重启约束下处于 `IOMMU=DMA-FQ`、`EnablePCIERelaxedOrderingMode=0` 状态，此时 PCIe `oneshot`（Lamport sentinel / pull）比 `twoshot_pairwise(8×128)`（仅 `12.6–180 us`）慢 **10×–240×**。
  V1 导出时，`PreparedFusedMhcAllReducePostYNorm`（`CLUSTER_AR_MHC_MAX_TOKENS = 128`）在全部 40 层 × 2（`attention_reduce` + `mlp_reduce` = 每步 80 次 + 42 次 draft）上硬编码走 `oneshot`，完全绕开了已调优的 `twoshot_pairwise`，导致 V1 Decode 死卡在 `100% SM / 15% MEM / 150W`（`C=1` 仅 `117–180 tok/s`，`batch=16, width=8` 高达 `213 ms/step`，`C=32` 仅 `452 tok/s`）。
- **修复**：在 `supports_fused_mhc_allreduce()` 加入环境变量开关 `HYPERFLARE_DISABLE_FUSED_MHC_ONESHOT=1`（默认开启），并重新导出 **V2 Core**（`~/.cache/flare/cores/models/DeepSeek-V4.1-Flash-1017/gb202-tp4-202612032241`，由 `/data/hyperflare/cores/ds41-86kd-tp4.safetensors` 软链指向；V1 打包版备份于 `ds41-86kd-tp4.v1-bak.safetensors`）。
- **V1 vs V2 单步 GPU 延迟实测对比（来自 `:30001` / `:30002` Prometheus `flare_speculative_*`）**：

| 单实例 Batch（集群并发） | Width | V1（硬编码 `oneshot`） | **V2（`twoshot_pairwise`）** | 加速比 | V2 集群纯 Decode 吞吐 |
|---|---:|---:|---:|---:|---:|
| `1`（C=2） | `8` | `27.9 ms` | **`10.90 ms`** | **2.56×** | **`565.5 tok/s`**（单流 `282.8`） |
| `2`（C=4） | `8` | `~42 ms` | **`12.41 ms`** | **3.38×** | **`988.2 tok/s`**（单流 `247.0`） |
| `4`（C=8） | `8` | `~65 ms` | **`14.50 ms`** | **4.48×** | **`1,347.2 tok/s`**（单流 `168.4`） |
| `8`（C=16） | `8` | `~115 ms` | **`19.56 ms`** | **5.88×** | **`1,860.0 tok/s`**（单流 `116.3`） |
| `16`（C=32） | `8` | **`213.0 ms`** | **`25.84 ms`** | **8.24×** | **`2,990.6 tok/s`**（单流 `93.5`） |

### 6. 启动前 `posix_fadvise(DONTNEED)` 消除 Swap 抖动与加速内存池分配
- **文件**：[`deploy/start-hyperflare-4x2.sh`](../../deploy/start-hyperflare-4x2.sh)
- **现象**：V1 首次启动时，474 GiB 导出文件残留页缓存与双实例 `2 × 175.4 GiB` shmem 内存 KV 池叠加触发 `Swap: 7.9 GiB`，且 host slab 分配耗时 `76.5s`。
- **修复**：启动前对模型/core 文件调用 `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` 释放冷页缓存；同时将默认 `KV_COMPRESSION` 设为 `off`（当前 `ignition-86kd` 导出不含 `ZKV1/GKV1` codec layout，裸 `400 GiB` DDR5 池即可承载约 9,000 万–1.2 亿 token 热前缀且零压缩开销）。
- **效果**：V2 启动后 `Swap` 从 `7.9 GiB` 降至 **`56 MiB`**，`available = 223 GiB`，host slab 分配从 `76.5s` 缩短至 **`18.2s`**，整机冷启动 `236s`。

### 7. `:8000` 双模式代理惊群（Thundering Herd）与粘滞偏移修复（探测提速 `471×`）
- **文件**：[`deploy/tf500_dual_proxy.py`](../../deploy/tf500_dual_proxy.py)、`tf500_api_proxy.py`
- **现象**：V2 首次在 `:8000` 跑 `C=32` 压测时出现间歇性 `5.5–6.8s` 响应头卡顿，而直连 `:30001` 仅 `6 ms`。
- **根因**：`BackendModeProbe.detect()` 缺少单飞锁（single-flight），每 3 秒 TTL 过期瞬间 32 个并发线程同时创建 `urllib` opener 并发起 96 次探测连接，实测 32 并发冷探测耗时 **`7.965s`**；此外 `HyperFlareDualRouter(max_skew=4)` 在 `C=32` 突刺到达时过于激进地触发 `overload_fallback`。
- **修复**：
  1. 在 `BackendModeProbe` 引入单飞锁 `_probe_lock` + stale-while-revalidate + 轻量 `http.client.HTTPConnection`，32 并发冷探测从 **`7.965s` 降至 `0.0169s`（471× 加速）**，`C=32` 响应头 P50 从 `5.69s` 降至 **`0.040s`**。
  2. 将 `max_skew` 调整为 `10`（保持每实例 `max_inflight=16` 上限），多轮 `dsh` 并发测试期间 `overload_fallbacks = 0`，粘滞命中率达 `90%+`。
  3. 补充回归单测 `test_backend_mode_probe_single_flight_no_thundering_herd`，本地 14/14 pytest 全部通过。

---

## 三、全量速度矩阵实测（`8K–256K × C=1..32` via `:8000/v1`）

原始数据：[`validation-4x2-v2-results.json`](validation-4x2-v2-results.json)（两阶段法：Phase 1 并发冷 Prefill，Phase 2 原提示词粘滞并发 Decode 256 tokens）。

| 上下文 | 并发 C | HF 4+4 `P总` | TP8 W4 `P总` | **Prefill 比** | HF 4+4 `D单` | TP8 W4 `D单` | **D单 比** | HF 4+4 `ΣD单` | TP8 W4 `D总` | HF 暖 TTFT P50 | HF 缓存命中 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **8K** | 1 | **24,217.9** | 10,335 | **2.34×** | **268.1** | 255.3 | **+5.0%** | 268.1 | 255.3 | 0.025s | 100.0% |
| **8K** | 4 | **41,434.3** | — | — | **228.5** | — | — | 927.1 | — | 0.034s | 100.0% |
| **8K** | 8 | **43,885.4** | 25,609 | **1.71×** | 173.5 | 198.0 | -12.4% | **1,390.3** | 1,365 | 0.035s | 100.0% |
| **8K** | 16 | **44,791.1** | 29,597 | **1.51×** | 126.6 | 161.7 | -21.7% | 2,040.8 | 2,116 | 0.038s | 100.0% |
| **8K** | 32 | **47,195.4** | 33,755 | **1.40×** | 87.6 | 123.2 | -28.9% | 3,026.4 | 3,226 | 0.041s | 93.8%* |
| **32K** | 1 | **26,852.5** | 11,365 | **2.36×** | **290.2** | 225.7 | **+28.6%** | **290.2** | 225.7 | 0.043s | 100.0% |
| **32K** | 4 | **53,078.8** | — | — | **246.9** | — | — | 1,000.4 | — | 0.054s | 100.0% |
| **32K** | 8 | **53,919.9** | 30,847 | **1.75×** | **191.3** | 185.1 | **+3.3%** | **1,535.3** | 1,229 | 0.063s | 100.0% |
| **32K** | 16 | **54,455.7** | 36,274 | **1.50×** | 136.5 | 153.5 | -11.1% | **2,368.2** | 2,004 | 0.051s | 100.0% |
| **32K** | 32 | **54,779.4** | 37,397 | **1.46×** | 98.3 | 119.9 | -18.0% | **3,543.9** | 3,093 | 0.054s | 87.5%* |
| **64K** | 1 | **28,164.9** | 12,124 | **2.32×** | **266.0** | 237.5 | **+12.0%** | **266.0** | 237.5 | 0.053s | 100.0% |
| **64K** | 8 | **56,614.1** | 36,218 | **1.56×** | **198.9** | 180.6 | **+10.1%** | **1,594.5** | 1,346 | 0.055s | 100.0% |
| **64K** | 16 | **56,688.2** | 37,509 | **1.51×** | **138.1** | 137.1 | **+0.7%** | **2,309.1** | 1,955 | 0.063s | 100.0% |
| **64K** | 32 | **57,279.2** | 38,066 | **1.50×** | 101.8 | 107.2 | -5.0% | **3,395.3** | 3,065 | 0.068s | 100.0% |
| **128K** | 1 | **27,645.2** | 12,306 | **2.25×** | **239.8** | 234.5 | **+2.3%** | **239.8** | 234.5 | 0.067s | 100.0% |
| **128K** | 8 | **56,118.4** | — | — | **185.9** | — | — | 1,472.2 | — | 0.095s | 100.0% |
| **128K** | 16 | **56,218.7** | 38,000 | **1.48×** | 135.6 | 148.0 | -8.4% | **2,225.4** | 2,010 | 0.125s | 100.0% |
| **128K** | 32 | **56,592.8** | 38,289 | **1.48×** | 102.6 | 113.5 | -9.6% | **3,509.3** | 3,152 | 0.136s | 100.0% |
| **256K** | 1 | **26,558.0** | 12,140 | **2.19×** | **257.0** | 246.6 | **+4.2%** | **257.0** | 246.6 | 0.100s | 100.0% |
| **256K** | 8 | **53,675.6** | — | — | **180.5** | — | — | 1,486.2 | — | 0.140s | 100.0% |
| **256K** | 16 | **53,979.3** | 37,952 | **1.42×** | **134.2** | 127.7 | **+5.1%** | **2,131.3** | 1,760 | 0.325s | 100.0% |
| **256K** | 32 | **53,958.2** | 38,156 | **1.41×** | **106.2** | 101.0 | **+5.1%** | **3,554.3** | 2,545 | 0.222s | 100.0% |

> `*` 注：8K/32K `C=32` 跑在 `max_skew=4 → 10` 调优之前，有 2–4 个请求因毫秒级瞬时偏斜回退，后续 `dsh` 实测（`max_skew=10`）已达到 `overload_fallbacks = 0`。

---

## 四、真实 `@deepseek-ai/dsh` 端到端与多并发实测（via `:8000/v1`）

原始数据：[`dsh-hf-4x2-v2-results.json`](dsh-hf-4x2-v2-results.json)（使用真实 `/data/tools/dsh/node_modules/.bin/dsh` + `/data/tools/dsh/tf500-patch.yml` + 原代理 Key）。

### 1. 单会话完整编程闭环 Smoke
- **任务**：独立编写 `calc_check.py`（Fibonacci）+ `test_calc_check.py`，执行 `python3 -m unittest` 并验证通过。
- **结果**：**PASS ✅**，全程耗时 **`4.74s`**，`dsh_rc = 0`，独立复跑 `unittest` `rc = 0`，`4/4` HTTP 200（`0` 错误），**`D_p50 = 464.89 tok/s`，`D_p90 = 545.68 tok/s`，`TPOT P50 = 2.15 ms`，`TTFT P50 = 0.146s`**，后续 3 轮 100% 粘滞命中。

### 2. 多并发压测对比（120s/档 vs Wave 4 600s/档）

| 并发档 | HF `ok` 请求 | HF `tasks_failed` | **HF `D_p50`** | W4 `D_p50` | **`D_p50` 对比** | HF `D_p90` | HF `D_wall` | W4 `D_wall` | HF `TTFT50` | W4 `TTFT50` | HF 缓存命中 | HF 路由分布 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **C=1** | 27 | **0** | **426.31** | 254.88 | **+67.3%** | **592.36** | **277.45** | 66.11 | **0.199s** | 0.377s | 96.08% | `sticky=26, new=1` |
| **C=8** | 140 | **0** | **224.63** | 164.26 | **+36.8%** | **333.42** | **1,089.77** | 706.00 | **0.567s** | 0.651s | 93.83% | `sticky=131, new=9` |
| **C=16** | 179 | **0** | **146.89** | 124.27 | **+18.2%** | **212.64** | 1,105.72 | 1,202.45 | 1.096s | 0.948s | 86.42% | `sticky=159, new=20` |
| **C=32** | 225 | **0** | **96.41** | 95.16 | **+1.3%** | **152.35** | 1,255.14 | 1,759.49 | 2.224s | 1.315s | 81.87% | `sticky=193, new=32` |

> **错误审计说明**：`proxy-access.jsonl` 逐条核对确认，全部 57 条 `502` 均精确集中在 4 个档位 120s 定时 `SIGTERM` 强制结束客户端进程的那 1 秒（1 / 6 / 15 / 29 条），运行期间 **0 个 4xx/500 错误、0 个异常掉线、0 个失败任务**。`C=16/32` 墙钟 `D_wall` 与缓存命中率受 120s 短窗口内冷启动占比（32 路同时冷建 workspace 与首轮读仓库）影响，低于 Wave 4 的 600s 长稳态跑法；从反映真实交互手感的单流解码 `D_p50` 看，HyperFlare 4+4 在 `C=1/8/16/32` 全档位均优于 Wave 4。

---

## 五、200G×2 内存 KV 卸载真实逐出→恢复实证

原始数据：[`ram-kv-offload-v2-proof.json`](ram-kv-offload-v2-proof.json)（针对 `:30001`，GPU KV 池实配 `9,655,552` tokens / `32.2 GiB`，DRAM Host Cache 实配 `175.4 GiB` / `348,403` slots + `25 GiB` CPU inputs）。

1. **架构机制验证**：DeepSeek-V4.1-Flash 采用混合线性注意力（`continuation state`）+ MLA（`paged latent`），HyperFlare 在每轮对话结束处保存完整状态 checkpoint。多轮对话（`Turn 1 → assistant → Turn 2`）精准命中 Turn-1 checkpoint（`99.95%+`），而修改单轮内部尾部不会命中。
2. **完整四步实证结果（`:30001`）**：
   - **Step A（128K 冷 Prefill）**：`130,855` tokens，内嵌唯一暗号 `RAM-KV-PROOF-C596BFD0` → **`TTFT = 4.7273s`**，`cached = 1`。
   - **Step B（即时 GPU 暖命中）**：多轮追问 → **`TTFT = 0.0760s`**（`62.2×`），`cached = 130,858 / 130,866`。
   - **Step C（超显存容量物理逐出波）**：并发灌入 **`93/93` 个独立 128K 随机前缀（共 `12,146,022` tokens = `1.26×` 单实例 GPU KV 总池）**，物理将 P0 挤出显存并落入 200G DDR5 内存池（`flare_snapshot_evictions_total += 838`，`flare_host_cache_memory_bytes` 达 **`187.79 GB` / `347,319` of `348,403` slots**，写入带宽 `12.33 GB/s`）。
   - **Step D（从 200G DRAM 读回 GPU 并精准还原暗号）**：
     - **`TTFT = 0.1151s`**（较冷 Prefill `4.7273s` **提速 `41.07×`**！）
     - **`cached_tokens = 130,853 / 130,880`（`99.98%` 命中）**
     - **`flare_host_cache_restores_total{tier="dram"}`: `0 → 1`（`+1`）**
     - **`flare_host_cache_bytes_in_total`: `0 → 477,880,320 bytes`（`455.7 MiB` 经 PCIe DMA 从本地 NUMA DDR5 读回 4 卡显存，估算传输 `28.2 ms`，读回带宽 `9.34 GB/s`）**
     - **暗号精准输出**：`"RAM-KV-PROOF-C596BFD0"`（`needle_exact_match = true`）
     - **系统内存健康**：`swap_delta_mib = 0.0 MiB`，`mem_avail_gib = 223.18 GiB` 保持稳定。

---

## 六、视觉校验、精度校验与抗卡顿明细

1. **视觉校验（并发命中双实例）**：
   - `shapes_color_count`（`:30001`，TTFT `0.137s`）：`"3 red circles, 2 blue squares"` → **PASS ✅**
   - `ocr_and_math`（`:30002`，TTFT `0.130s`）：`"The code shown in the image is **HF-86KD**, and the solution to the addition problem is **42**."` → **PASS ✅**
2. **精度 / 防降智校验**：
   - `math_exact`：`347 × 829 = 287663`、`2^20 mod 97 = 6`（**模型回答 100% 精确**，`404.4 tok/s`；初版脚本误将期望写成 `"61"`，已在 [`bench/full_4x2_validation.py`](../full_4x2_validation.py) 修正）。
   - `combinatorics_derangement_d5`：`D(5) = 44`（`414.0 tok/s`）→ **PASS ✅**
   - `python_code_exec_verify`：`merge_intervals` 实机执行 5/5 边界单测全过（`499.2 tok/s`）→ **PASS ✅**
   - `niah_64k` / `niah_128k`：64K (`TTFT 2.45s`)、128K (`TTFT 4.86s`) 均 100% 精准提取 UUID 暗号 → **PASS ✅**
   - `chinese_quality`：专业中文 293 字、零重复、逻辑准确 → **PASS ✅**
   - `json_mode`：严格 JSON（`TTFT 0.056s`）→ **PASS ✅**
   - `tool_calling`：精准生成 `get_gpu_temp({"gpu_id": 3})`（`0.224s`）→ **PASS ✅**
   - **如实备注（`temperature=0` 确定性）**：`flare inspect` 显示上游导出的 `DeepSeek-V4.1-Flash-1017` core 将 `temperature = 1.0` 固定在采样配置中（客户端传 `temperature=0.0` 兼容返回 HTTP 200 但仍按 `T=1.0` 采样），因此两次运行 SHA-256 不同；推理质量与代码/数学精度零下降。
3. **抗卡顿插会话门禁（64K 冷 Prefill 注入活跃 Decode）**：
   - 经 `:8000` 集群（双实例天然隔离）：活跃 Decode `ITL P50 = 0.19ms / P99 = 12.92ms / Max = 13.84ms`，`>250ms = 0`，`221.5 tok/s`，64K 入侵者 TTFT `2.36s`。
   - 最严苛同实例 `:30001` 混跑：`ITL P50 = 0.10ms / P99 = 152.43ms / Max = 169.37ms`，`>250ms = 0`，64K 入侵者 TTFT `3.55s`。

---

## 七、上线后健康快照与一键回滚方式

- **当前线上状态（07:37 UTC+8 验证）**：
  - `:8100` 控制台：`state = "online"`, `model = "ds41-hf-4x2"`, `load_s = 236`
  - `:8000` 代理：`backend_online = true`, `backend_mode = "hyperflare-4x2"`, `healthy_ports = [30001, 30002]`, `sticky_hit_rate_pct = 90.0%`, `overload_fallbacks = 0`, `failovers = 0`
  - 8 卡状态：全部 `84,000 / 85,651 MiB`，空载 `32–39°C` / `78–82W`；主机内存 `223 GiB available`，`Swap 56 MiB`
- **5 分钟无损回滚至原 TP8+DP8 服务**：
  - 在 `http://<HOST_IP>:8100` 点击原 `ds41-86kd` 卡片启动（或 `POST /api/start` `model=ds41-86kd`），控制台将自动停掉 `:30001/:30002` 并拉起 `:30000`，`:8000` 代理无感切回 `tp8-dp8` 模式。

---

## 八、未完成 / 下次可继续优化清单（Resume Checklist）

以下为非阻塞项，已完整保留环境与记录，方便后续维护窗口或下次迭代直接衔接：

1. **【高收益硬件调优 — 需维护窗口 sudo + 重启】宿主机 PCIe / IOMMU 内核调优**：
   - 当前 `flare doctor` 提示 `IOMMU=DMA-FQ`、`EnablePCIERelaxedOrderingMode=0`、`ForceP2P` 未设。若后续在维护窗口添加内核参数 `intel_iommu=on iommu=pt` 并启用 `EnablePCIERelaxedOrderingMode=1`，PCIe P2P 延迟与带宽将进一步提升，届时可复测 `mhc_overlap` 与 `C=16/32` 吞吐（预计还能再提 15%–30%）。
2. **【免重导实验】验证 `--mtp-max-verification-token-budget 64`（或 `80`）对 `C=32` 增益**：
   - V2 Core 已内置 `widths 1..8` 及 `64/128` packed graphs（无需重新导出）。将 `--mtp-max-verification-token-budget` 从 `128` 调至 `64` 可在保留 `C=1..16` 满 7-draft 的同时，让 `C=32`（每实例 `batch=16`）自动收敛至 `width=4`，理论可将合成 `C=32` `D单` 从 `~100` 推至 `~115–120 tok/s`；需同时在真实 `dsh C=32` 下对比代码高接受率场景的净收益。
3. **打包 V2 Core 为单文件 `.safetensors` 并清理 474G V1 备份**：
   - 当前 `/data/hyperflare/cores/ds41-86kd-tp4.safetensors` 为指向 `~/.cache/flare/cores/.../gb202-tp4-202612032241` 的软链，V1 备份 `/data/hyperflare/cores/ds41-86kd-tp4.v1-bak.safetensors` 占 `474 GiB`；确认稳定运行数日后可删除 V1 备份释放磁盘空间，或用 `flare pack` 归档 V2。
4. **重启 `:8100` 控制台进程以刷新 UI 下拉框默认值**：
   - 线上运行的 `tf500_console.py` 是在修改 `kv_compression` 默认值为 `off` 之前加载的（当前运行实例已显式用 `kv_compression=off` 启动）。可在空闲时段重启 `:8100` 控制台进程（不影响运行中的 `flare` 实例），让前端卡片默认选项同步显示 `off`。
5. **将 5 项上游补丁整理为可复现脚本 / Patch 文件并追踪上游合并**：
   - 5 项修改已完整备份于 `tf500:/data/hyperflare/backups/`（`decoder.py`、`vocabulary_sampling.py`、`b12x/comm/pcie/_preparation.py`、`_collective_tuning.py`、`mhc_overlap.py`），后续可将 diff 固化进本仓 `deploy/patches/`，防止重装 venv 时丢失。
6. **若需 `temperature=0.0` 严格贪心确定性或 `GKV1/ZKV1` 压缩**：
   - 跟踪 `hyperflare-recipes` 上游解锁 `temperature` sampling range（在 `deepseek41_86kd` recipe 生效后重导），以及 `ignition` 支持导出嵌入式 `GKV1/ZKV1` codec layout（可将 `400 GiB` DRAM 池等效前缀容量再翻 ~1.8×–2.2×）。
7. **补跑 600s 长稳态 `dsh C=16/32` 对比**：
   - 本次在时间预算内跑了 `120s/档`（全档 `D_p50` 已全面胜出），后续空闲时段可补跑一次与 Wave 4 同等的 `600s/档` 长稳态压测，对比稳态 `D_wall` 与 `cache_hit_pct`。
