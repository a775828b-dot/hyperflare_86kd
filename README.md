# hyperflare_86kd

面向 `tf500`（**8 × NVIDIA RTX PRO 6000D 84GB / SM120、双路 Xeon 6737P、1 TiB DDR5、无 NVSwitch / 无 PCIe Switch**）的 **DeepSeek-V4.1-Flash-1017** HyperFlare **4+4 极速模式（32 并发、保留 Vision + DSpark 7-draft、NUMA 本地内存 KV 卸载）** 独立工程仓。

本仓库采用**外部独立 Recipe + 最小化上游 SM120 PCIe 补丁 + 独立路由与部署脚本**架构：既可独立部署在任意 8 卡 Blackwell（SM120）Intel / AMD 服务器上，也可与现有 `:8100` 启动台上的 `ds41-86kd`（`TP8 + DP8`，64 并发 / `108.29M` 纯显存 KV）**并存、一键互切**。

---

## 一、双启动卡片定位（`:8100` 启动台并存）

| 维度 | 原卡片：`ds41-86kd`（保留不动） | 新卡片：`ds41-hf-4x2`（极速模式） |
|---|---|---|
| **框架与并行** | SGLang + XTier Wave 4（单实例 `TP8 + DP8`） | NVIDIA HyperFlare Rust `Helios`（**`2 × TP4` 双实例**：NUMA 0 `GPU 0–3` + NUMA 1 `GPU 4–7`） |
| **并发与视觉** | 64 并发 | **32 并发**（每实例 `C=16`），**保留 Vision**（每实例 4 路、整机 8 路图像） + **DSpark 7-draft** |
| **跨双路 UPI 通信** | 有（靠 `S1a` FP8 打包缓解） | **0 次**（两实例物理隔离在各自 CPU Socket 内） |
| **插会话卡顿** | 全机 8 卡锁步，插块停顿 `~180–200 ms+` | **V3 实测 0 次 >250ms 卡顿**：集群 ITL Max **`12.69 ms`**，同实例混跑 64K 冷 P ITL Max **`147.91 ms`**（较 V2 降 `12.7%`） |
| **冷 Prefill / 真实 `dsh` E2E** | 单流冷 P `10–12K`（64c 峰 `38.3K`）；C=1 Decode `216–255 tok/s` | **V3 实测**：8K–1M 冷 P 单流 **`24.6K–33.0K`** / 整机峰 **`68.1K tok/s`**（48/48 格全胜 V2 均 **`+22.9%`**、超 W4 **`1.78×`**）；真实 `dsh` 单路闭环 **`560.6 tok/s`**（`+20.6%`）、`C=16` 墙钟 **`1,225.0`**（反超 W4）、`C=32` 墙钟 **`1,492.5`**（较 V2 **`+18.9%`**，TTFT 降 **`35.5%–51.7%`**） |
| **GPU 主 KV 池（FP4）** | **`108.29M`** 纯显存（可跑 `1M × 64`） | **V3 扩容至 `21.93M` tokens（`+13.57%` vs V2）**：双实例各 **`10,966,272` tokens / `36.6 GiB` / `2,594` 快照槽（`2.84×`）** |
| **内存 KV 卸载** | 无 | **NUMA 本地 `MemoryStore`（`200 GiB × 2 = 400 GiB` + CPU `ZKV1` 4.95× 无损压缩，等效 `~490M+` tok，0 显存/SM 抢占），实测刷入 `13.84M` 逐出后 DRAM 恢复 `3.96s → 0.322s`（`12.29×` 加速、`Swap Δ=0`）** |
| **适用场景** | 64 并发超长文（`512K–1M` 同时在飞） | 1–32 并发极致低延迟、高体感流畅度、长多轮 Coding Agent（`dsh` / `dsh web`）/ 视觉理解 |

> **最新 V3 深度优化、KV 扩容与全景对比报告**见 [`bench/reports/03-tf500-hyperflare-4x2-v3-深度优化与对比报告.md`](bench/reports/03-tf500-hyperflare-4x2-v3-深度优化与对比报告.md)；48/48 全量同口径矩阵明细见 [`bench/reports/02-tf500-hyperflare-4x2-同口径长上下文测速矩阵.md`](bench/reports/02-tf500-hyperflare-4x2-同口径长上下文测速矩阵.md)；V2 初代开发日志见 [`bench/reports/01-tf500-hyperflare-4x2-验证与调优报告.md`](bench/reports/01-tf500-hyperflare-4x2-验证与调优报告.md)。

---

## 二、实测测速表与可视化看板

### 1. 长上下文全矩阵测速（`8K → 1M × 1 → 32` 并发，HyperFlare 4+4 **V3**，**全 48/48 格通关**，单位 `tok/s`）

每格两行：`P 总 / 单`（8 卡冷 Prefill 总吞吐 / 每流均值，0 缓存）与 `D 总 / 单`（同步并发 Decode 窗口总吞吐 / 每流中位）。原始脱敏数据见 [`matrix-hf4x2-v3-48of48.json`](bench/reports/matrix-hf4x2-v3-48of48.json)（V2 基线保留在 [`matrix-hf4x2-v2-48of48.json`](bench/reports/matrix-hf4x2-v2-48of48.json)）。

| 上&#8288;下&#8288;文 | 1&nbsp;并&#8288;发 | 2&nbsp;并&#8288;发 | 4&nbsp;并&#8288;发 | 8&nbsp;并&#8288;发 | 16&nbsp;并&#8288;发 | 32&nbsp;并&#8288;发 |
|:---|:---|:---|:---|:---|:---|:---|
| <b>8K</b> | P&nbsp;总&#8288;<b>29,368</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;29,368<br>D&nbsp;总&#8288;<b>324</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;323.3 | P&nbsp;总&#8288;<b>57,442</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;28,721<br>D&nbsp;总&#8288;<b>657</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;400.8 | P&nbsp;总&#8288;<b>61,387</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;15,347<br>D&nbsp;总&#8288;<b>1,066</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;330.8 | P&nbsp;总&#8288;<b>62,514</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;7,814<br>D&nbsp;总&#8288;<b>1,553</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;221.3 | P&nbsp;总&#8288;<b>63,016</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;3,938<br>D&nbsp;总&#8288;<b>2,181</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;166.2 | P&nbsp;总&#8288;<b>62,957</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;1,967<br>D&nbsp;总&#8288;<b>3,250</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;116.4 |
| <b>16K</b> | P&nbsp;总&#8288;<b>30,602</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;30,602<br>D&nbsp;总&#8288;<b>430</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;429.6 | P&nbsp;总&#8288;<b>61,808</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;30,904<br>D&nbsp;总&#8288;<b>782</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;396.9 | P&nbsp;总&#8288;<b>66,284</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;16,571<br>D&nbsp;总&#8288;<b>1,076</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;306.8 | P&nbsp;总&#8288;<b>66,521</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;8,315<br>D&nbsp;总&#8288;<b>1,664</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;216.3 | P&nbsp;总&#8288;<b>67,002</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,188<br>D&nbsp;总&#8288;<b>2,362</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;164.8 | P&nbsp;总&#8288;<b>66,045</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,064<br>D&nbsp;总&#8288;<b>3,332</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;119.7 |
| <b>32K</b> | P&nbsp;总&#8288;<b>32,508</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;32,508<br>D&nbsp;总&#8288;<b>375</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;374.8 | P&nbsp;总&#8288;<b>64,962</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;32,481<br>D&nbsp;总&#8288;<b>829</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;431.4 | P&nbsp;总&#8288;<b>65,996</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;16,499<br>D&nbsp;总&#8288;<b>1,077</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;283.6 | P&nbsp;总&#8288;<b>66,503</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;8,313<br>D&nbsp;总&#8288;<b>1,544</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;233.9 | P&nbsp;总&#8288;<b>67,960</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,248<br>D&nbsp;总&#8288;<b>2,258</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;164.9 | P&nbsp;总&#8288;<b>68,014</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,125<br>D&nbsp;总&#8288;<b>3,371</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;117.9 |
| <b>64K</b> | P&nbsp;总&#8288;<b>32,755</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;32,755<br>D&nbsp;总&#8288;<b>356</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;355.4 | P&nbsp;总&#8288;<b>65,166</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;32,583<br>D&nbsp;总&#8288;<b>715</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;392.7 | P&nbsp;总&#8288;<b>65,717</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;16,429<br>D&nbsp;总&#8288;<b>1,229</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;313.8 | P&nbsp;总&#8288;<b>66,623</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;8,328<br>D&nbsp;总&#8288;<b>1,661</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;224.3 | P&nbsp;总&#8288;<b>68,056</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,254<br>D&nbsp;总&#8288;<b>2,237</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;160.4 | P&nbsp;总&#8288;<b>67,966</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,124<br>D&nbsp;总&#8288;<b>3,383</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;114.6 |
| <b>128K</b> | P&nbsp;总&#8288;<b>33,000</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;33,000<br>D&nbsp;总&#8288;<b>396</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;395.2 | P&nbsp;总&#8288;<b>65,958</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;32,979<br>D&nbsp;总&#8288;<b>679</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;361.4 | P&nbsp;总&#8288;<b>65,949</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;16,487<br>D&nbsp;总&#8288;<b>1,183</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;348.2 | P&nbsp;总&#8288;<b>66,654</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;8,332<br>D&nbsp;总&#8288;<b>1,684</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;237.8 | P&nbsp;总&#8288;<b>66,737</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,171<br>D&nbsp;总&#8288;<b>2,263</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;155.5 | P&nbsp;总&#8288;<b>67,050</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,095<br>D&nbsp;总&#8288;<b>3,153</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;118.3 |
| <b>256K</b> | P&nbsp;总&#8288;<b>31,627</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;31,627<br>D&nbsp;总&#8288;<b>336</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;336.2 | P&nbsp;总&#8288;<b>63,155</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;31,578<br>D&nbsp;总&#8288;<b>662</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;362.8 | P&nbsp;总&#8288;<b>63,798</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;15,950<br>D&nbsp;总&#8288;<b>1,088</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;290.3 | P&nbsp;总&#8288;<b>63,871</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;7,984<br>D&nbsp;总&#8288;<b>1,540</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;210.8 | P&nbsp;总&#8288;<b>63,966</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;3,998<br>D&nbsp;总&#8288;<b>2,204</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;154.3 | P&nbsp;总&#8288;<b>64,141</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,004<br>D&nbsp;总&#8288;<b>3,041</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;107.0 |
| <b>512K</b> | P&nbsp;总&#8288;<b>28,957</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;28,957<br>D&nbsp;总&#8288;<b>362</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;361.2 | P&nbsp;总&#8288;<b>57,826</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;28,913<br>D&nbsp;总&#8288;<b>682</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;377.5 | P&nbsp;总&#8288;<b>57,971</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;14,493<br>D&nbsp;总&#8288;<b>984</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;272.0 | P&nbsp;总&#8288;<b>58,214</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;7,277<br>D&nbsp;总&#8288;<b>1,399</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;211.1 | P&nbsp;总&#8288;<b>58,296</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;3,644<br>D&nbsp;总&#8288;<b>1,989</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;147.8 | P&nbsp;总&#8288;<b>58,404</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;1,825<br>D&nbsp;总&#8288;<b>2,762</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;106.1 |
| <b>1M</b> | P&nbsp;总&#8288;<b>24,579</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;24,579<br>D&nbsp;总&#8288;<b>405</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;404.6 | P&nbsp;总&#8288;<b>49,142</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;24,571<br>D&nbsp;总&#8288;<b>698</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;365.0 | P&nbsp;总&#8288;<b>49,425</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;12,356<br>D&nbsp;总&#8288;<b>852</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;302.4 | P&nbsp;总&#8288;<b>49,396</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;6,174<br>D&nbsp;总&#8288;<b>1,313</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;205.0 | P&nbsp;总&#8288;<b>49,492</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;3,093<br>D&nbsp;总&#8288;<b>1,695</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;151.3 | P&nbsp;总&#8288;<b>49,474</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;1,546<br>D&nbsp;总&#8288;<b>1,753</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;146.2&nbsp;(&#8288;2&#8288;×&#8288;16&#8288;) |

> **说明**：全场 **48/48 格零干扰通关**（`hit = 100.0%`、**0 OOM / 0 抢占 / 0 失败**，峰值整机功耗较 V2 **降 `241 W`** 至 `3,177 W`，最高温 `68°C`）；冷 Prefill **48/48 格全胜 V2（均 `+22.9%`）**、整机峰 **`68,056 tok/s`**，`1M×1` 单流仅 **`42.45 s`**（Wave 4 `98.2 s`，**`2.31×`**），`1M×16/32` 达 **`49,492 tok/s`**（`+26.8%`）；`C=32` 满并发 Decode **8/8 全胜 V2**（`16K×32` `3,332 / 3,666 ov`，`64K×32` `3,383`，`512K×32` 单流 `106.1`，`1M×32` 单流 `146.2` 反超 Wave 4 `+43.5%`）。

### 2. V3 vs V2 vs Wave 4 全景对比 / 看板 / `:8100` 启动台截图

![HyperFlare 4+4 V3 vs V2 vs Wave 4 全景提速对比](bench/reports/v3-vs-v2-vs-w4-comparison.png)

![HyperFlare 4+4 V3 Decode & Prefill Dashboard](bench/reports/sparkdash-hf4x2.png)

![TF500 启动台双卡片](bench/reports/tf500-console-two-cards.png)
---

## 三、目录结构

```text
hyperflare_86kd/
├── docs/
│   ├── 01-research-and-vram-audit.md          # 调研报告、84G 逐字节显存核账、PR/Issue 风险清单
│   ├── 02-ram-kv-offload-plan.md              # 4+4 NUMA 本地内存 KV 卸载方案（借鉴 XTier NVMe 方案与 mem_guard）
│   ├── 03-cutover-and-verification-runbook.md # 停机窗口导出、上线集成、验收门禁与 5 分钟回滚手册
│   └── 04-tp8-pex89144-roadmap-and-n64-padding-plan.md # 后续演进：双 PEX89144 自改 TP8（288→320）方案与速度/KV 预估
├── hyperflare_86kd/
│   ├── cli.py                                 # `ignition-86kd` 独立 CLI（零修改复用上游 ignition）
│   ├── recipe.py                              # 84G 专属 `deepseek41_86kd` Recipe（保留 Vision+DSpark、解锁 T->0）
│   └── ram_offload.py                         # NUMA mem_guard 内存护栏核算与启动参数生成
├── deploy/
│   ├── env.sh                                 # `/data/hyperflare` 隔离工具链环境变量
│   ├── export-86kd-tp4.sh                     # 停机窗口导出 84G 专属 TP4 runtime core
│   ├── start-hyperflare-4x2.sh                # 4+4 双实例编排（NUMA0 :30001 + NUMA1 :30002 + flock + mem_guard）
│   ├── tf500_console_card.py                  # `:8100` 启动台新卡片模块（可选，仅挂接现有控制台时需要）
│   ├── tf500_dual_proxy.py                    # 双模式自动探测（单飞锁）+ 前缀粘滞路由 + SSE 行缓冲模型别名改写核心库
│   ├── standalone_4x2_router.py               # 零依赖独立流式 `:8000` 路由网关（其他机器无 xtier_86kd 时直接运行）
│   ├── crontab-watchdog.fixed                 # 修复 crontab watchdog `|| ... &&` 优先级日志刷屏
│   └── patches/
│       ├── flashinfer-pcie-sm120.patch        # V3 必打：解锁 twoshot_pairwise 128/256/512 线程（-9%~-18.5% 延迟）+ 剪枝慢速 >16KB 候选
│       ├── hyperflare-recipes-sm120-pcie.patch# V3 必打：禁用慢速融合 mHC（HYPERFLARE_DISABLE_FUSED_MHC_ONESHOT=1）+ 补齐 FusedSwiGLUDown benchmark_call
│       └── integrate_tf500.md                 # 可选：挂入现有 tf500_console.py / tf500_api_proxy.py 指南
├── bench/
│   ├── verify_4x2_gates.py                    # 轻量门禁脚本
│   ├── full_4x2_validation.py                 # 五维全量验收与速度矩阵（Vision/精度/抗卡顿/8K-256K×C1-32/200G×2 内存卸载实证）
│   ├── run_matrix_hf4x2.py                    # 1:1 复刻 Wave 4 口径的 48 格（8K→1M × 1→32）断点续跑压测脚本
│   ├── run_dsh_hf_e2e.py                      # 真实 @deepseek-ai/dsh 端到端编程闭环与多并发对比压测
│   └── reports/
│       ├── 01-tf500-hyperflare-4x2-验证与调优报告.md          # V2 初代开发日志、7 项根因修复与基线实测
│       ├── 02-tf500-hyperflare-4x2-同口径长上下文测速矩阵.md  # V3 同口径 48/48 格全量测速表与 V3/V2/W4 逐格对比
│       ├── 03-tf500-hyperflare-4x2-v3-深度优化与对比报告.md   # V3 核级通信优化、KV 扩容 +13.6%、CPU ZKV1 卸载、dsh E2E 与路由修复全报告
│       ├── matrix-hf4x2-v3-48of48.json / matrix-hf4x2-v2-48of48.json
│       ├── validation-4x2-v3-results.json / dsh-hf-4x2-v3-results.json / routing-stress-v3-results.json
│       ├── v3-vs-v2-vs-w4-comparison.png / sparkdash-hf4x2.png / tf500-console-two-cards.png
└── tests/
    ├── test_recipe_and_mem_guard.py           # Recipe 契约与 NUMA mem_guard 单测
    └── test_dual_proxy_and_console.py         # 双模式代理、粘滞路由、故障转移、模型别名与启动台卡片 Mock 端到端测试
```

---

## 四、从零部署步骤（其他机器独立复现）

> **前提**：本仓库不包含模型权重与已导出的 `.safetensors` runtime core（`~474 GiB`），部署者需自行准备 `DeepSeek-V4.1-Flash-1017` 原始权重（全程只读）并在目标机器上本机执行一次导出（绑定本机 GPU 架构与 PCIe 拓扑调优结果，约 1.5 小时）。

### 1. 基础环境与依赖版本（已验证基线）
- **硬件**：8 × SM120 Blackwell GPU（如 RTX PRO 6000D 84GB / RTX PRO 6000 96GB），推荐主机内存 `1 TiB`（`512 GiB` / `256 GiB` 见下方适配表），磁盘可用空间 `>= 1.2 TB`（存放导出缓存与打包文件）。
- **工具链**：CUDA Toolkit `13.2.2`、PyTorch `2.14.1+cu132`（Python `3.12`）、`nvidia-cutlass-dsl==4.8.1`、Rust `1.94+`、系统包 `numactl` / `liburing-dev` / `nasm` / `protobuf-compiler` / `pkg-config` / `libssl-dev`。

### 2. 拉取 3 个上游仓并打入必选补丁（缺一不可）

```bash
export HYPERFLARE_ROOT=/data/hyperflare   # 可改为任意大空间目录
mkdir -p "${HYPERFLARE_ROOT}/src" "${HYPERFLARE_ROOT}/bin" "${HYPERFLARE_ROOT}/cores" "${HYPERFLARE_ROOT}/logs"
cd "${HYPERFLARE_ROOT}/src"

# 1) Rust 推理引擎 Helios (flare) — 无需补丁
git clone https://github.com/NVIDIA/hyperflare-inference.git
git -C hyperflare-inference checkout 3d1614ccf524c9ab3f326335c1611d498ef89136
# 按上游 README 编译 flare 二进制并放到 ${HYPERFLARE_ROOT}/bin/flare

# 2) FlashInfer (b12x PCIe 分支) + 必打补丁
git clone https://github.com/local-inference-lab/flashinfer.git
git -C flashinfer checkout 5a8ceed80ccc58e11a4d49ccc910f52967699c09
git -C flashinfer apply /path/to/hyperflare_86kd/deploy/patches/flashinfer-pcie-sm120.patch

# 3) HyperFlare Recipes + 必打补丁
git clone https://github.com/local-inference-lab/hyperflare-recipes.git
git -C hyperflare-recipes checkout 20e360ba903f56d870eb05b2baaa84f2553c9d9a
git -C hyperflare-recipes apply /path/to/hyperflare_86kd/deploy/patches/hyperflare-recipes-sm120-pcie.patch

# 4) 在隔离 Python 3.12 venv 中以 editable 方式安装
pip install -e ./flashinfer --no-build-isolation --no-deps
pip install -e ./hyperflare-recipes --no-deps
pip install -e /path/to/hyperflare_86kd --no-deps
```

**为什么这 2 份 V3 补丁必打？**（注：上游 2026-12-12 `main` 已合并 `reserve_sms`、`vocabulary_sampling` 与动态源码依赖）
- [`flashinfer-pcie-sm120.patch`](deploy/patches/flashinfer-pcie-sm120.patch)：① **自研突破**——将 `twoshot_pairwise` CTA 线程从硬编码 `128` 解锁为 `(128, 256, 512)` 硬件实测择优，无 Switch TP4 `M=8..128` AllReduce 延迟降低 **`9%–18.5%`**（每步净省 `1.33 ms`，校验误差 `0.0000`）；② 剪枝 `>16 KiB` 慢速 `oneshot`/`pull`/`twoshot_pull` 调优候选（单形状 `287 → 28`），消除导出调优超时。
- [`hyperflare-recipes-sm120-pcie.patch`](deploy/patches/hyperflare-recipes-sm120-pcie.patch)：① `mhc_overlap.py` 新增 `HYPERFLARE_DISABLE_FUSED_MHC_ONESHOT=1`（默认开），屏蔽无 Switch / IOMMU 下慢 `1.16×–16.2×` 的融合 mHC AllReduce；② `dense_epilogues.py` 补全 `PreparedFusedSwiGLUDown._benchmark_call`，解锁 SM120 `128×256` raster 策略调优。

### 3. 导出本机 TP4 Runtime Core（约 1.5 小时，需 4 卡空闲）

```bash
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 \
GPUS=0,1,2,3 \
HYPERFLARE_ROOT=/data/hyperflare \
bash deploy/export-86kd-tp4.sh
```

> 首次使用本地自签名 Core 前，需对签名公钥做一次信任登记（写入 `~/.config/flare/trust.toml`，后续无感启动）：
> ```bash
> /data/hyperflare/bin/flare run /data/hyperflare/cores/ds41-86kd-tp4.safetensors \
>   --gpus 0,1,2,3 --stage-only --dangerously-approve-key <导出日志打印的公钥> \
>   --dangerously-accept-publisher local-development
> ```

### 4. 启动 4+4 双实例与统一 `:8000` 流式路由

```bash
# 终端 1（或 systemd）：拉起双 TP4 实例 (:30001 & :30002)
HYPERFLARE_ROOT=/data/hyperflare \
bash deploy/start-hyperflare-4x2.sh

# 终端 2（或 systemd）：拉起本仓自带零依赖独立路由 (:8000/v1 -> :30001/:30002)
python3 deploy/standalone_4x2_router.py \
  --host 0.0.0.0 --port 8000 \
  --ports 30001,30002 \
  --max-inflight 16 --max-skew 10 \
  --api-key "sk-your-secret-key"
```

---

## 五、异构机器与 AMD CPU（EPYC / Threadripper）部署注意事项

本仓默认参数按 `tf500`（双路 Intel Xeon、NUMA 0/1、1 TiB RAM、无 PCIe Switch）设定。迁移到 **AMD CPU 或其他拓扑机器** 时，务必按以下清单逐项核对：

### 1. AMD EPYC / Threadripper 的 NUMA 与 BIOS `NPS` 设置（最高频 OOM 坑！）
- **问题根因**：AMD EPYC 出厂 BIOS 默认常为 **`NPS4`**（双路被拆成 8 个 NUMA 节点 `0..7`，单路被拆成 4 个 `0..3`）。若直接沿用默认 `NUMA_A=0 NUMA_B=1 NUMA_MEM_POLICY=membind`，每个节点仅有总内存的 `1/8`（1 TiB 机仅 `128 GiB/节点`），启动分配 `189G Engram + 200G KV` 会**立刻 OOM 或狂吃 Swap**！
- **推荐做法（二选一）**：
  1. **首选（最省心、延迟最低）**：进 BIOS 将 **`NUMA Nodes Per Socket (NPS)` 改为 `NPS1`**（双路变成 2 个 NUMA 节点 `0` 和 `1`，单路变成 1 个节点 `0`），并同时开启 **`Above 4G Decoding`**、**`Re-Size BAR Support`**，关闭 **`NUMA Balancing`**（`sysctl -w kernel.numa_balancing=0`）。
  2. **无法重启改 BIOS（维持 `NPS4` / `NPS2`）**：用 `numactl -H` 和 `nvidia-smi topo -m` 查出每 4 张卡对应的全部 NUMA 节点列表，以**逗号列表 + `interleave` 策略**启动，让 389 GiB 内存均匀条带化落到同一 Socket 的全部内存通道上：
     ```bash
     # 示例：双路 AMD EPYC NPS4（Socket 0 = NUMA 0,1,2,3；Socket 1 = NUMA 4,5,6,7）
     NUMA_A=0,1,2,3 NUMA_B=4,5,6,7 \
     NUMA_MEM_POLICY=interleave \
     SOCKET_RAM_GIB=512 \
     bash deploy/start-hyperflare-4x2.sh
     ```
  3. **单路 AMD EPYC / Threadripper PRO（单 CPU 带 8 卡）**：两实例共享同一 Socket 内存，传 `NUMA_A=none NUMA_B=none NUMA_MEM_POLICY=none`（关闭 `numactl` 硬绑），并将 `SOCKET_RAM_GIB` 设为**整机总内存的一半**（每实例预算）。

### 2. GPU 拓扑分组核对（`nvidia-smi topo -m`）
- **绝对红线**：同一 TP4 实例内的 4 张卡必须位于**同一个 PCIe Switch（`PIX`/`PXB`）或同一个 CPU Socket（`NODE`）**内，切勿把跨 Socket（`SYS`）或跨 Switch 的卡编入同一组！
- 部分 AMD 双路主板（如 Supermicro / Gigabyte / ASUS 8 卡机）的 GPU 编号可能是**奇偶交替**分布（如偶数卡在 Socket 0、奇数卡在 Socket 1），此时务必通过环境变量显式指定分组，并在导出时让 `GPUS` 与 `GPUS_A` 一致：
  ```bash
  # 先执行 nvidia-smi topo -m 确认拓扑！示例为奇偶分组：
  GPUS_A=0,2,4,6 GPUS_B=1,3,5,7 \
  NUMA_A=0 NUMA_B=1 \
  bash deploy/start-hyperflare-4x2.sh
  ```

### 3. AMD Linux 内核参数、IOMMU、ACS 与 PCIe 调优
| 调优项 | Intel 平台 | AMD EPYC / Threadripper 平台 | 收益说明 |
|---|---|---|---|
| **内核 IOMMU 透传** | `intel_iommu=on iommu=pt` | **`amd_iommu=on iommu=pt`**（裸金属也可 BIOS 关 IOMMU） | 消除 `DMA-FQ` 页表映射瓶颈，PCIe P2P 吞吐与延迟大幅改善 |
| **PCIe ACS** | 带 Switch 机建议关闭 | **强烈建议 BIOS 关闭 ACS**（或 `setpci` 清零 ACS） | 阻止同一 PCIe Switch 下的 GPU P2P 流量绕行 CPU / Infinity Fabric |
| **NVIDIA 驱动** | `options nvidia NVreg_EnablePCIERelaxedOrderingMode=1` | **同左（AMD Gen5 PCIe 必开，收益极大）** | 释放 PCIe 5.0 写入乱序合并带宽 |
| **导出 `mhc_overlap` 开关** | 无 Switch / 未开 `iommu=pt` 时保持 `=1` | 若具备真 PCIe Switch（`PIX`）且已开 `iommu=pt + ACS=off + RelaxedOrdering=1`，可额外对比测试 `HYPERFLARE_DISABLE_FUSED_MHC_ONESHOT=0` | 无 Switch 或默认 IOMMU 下必须保持 `=1`，否则 Decode 掉速 2.6×–8.2× |

### 4. 不同主机内存与显存容量适配
| 主机总内存 | `SOCKET_RAM_GIB`（每实例） | 推荐参数组合 | 说明 |
|---|---:|---|---|
| **1 TiB+** | `512`（默认） | `ENGRAM_STORAGE=ram` + `PREFIX_CACHE_GIB=200` + `KV_COMPRESSION=cpu` | V3 极速满配（`400 GiB` 内存 + CPU `ZKV1` `4.95×` 无损压缩，等效 `~490M+` KV，预留 `~217 GiB` 余量） |
| **512 GiB** | `256` | `ENGRAM_STORAGE=disk` + `PREFIX_CACHE_GIB=128` | Engram 放 NVMe（省 `378 GiB` 内存），保留 `256 GiB` 内存 KV 池 |
| **256 GiB** | `128` | `ENGRAM_STORAGE=disk` + `PREFIX_CACHE_GIB=32` + `MIN_SOCKET_HEADROOM_GIB=32` | 轻量运行，防止触发 Swap |
| **96GB RTX PRO 6000** | 按上表 | 完全兼容，每卡自动多出 `~12 GiB` GPU KV 池（整机 `~35M+` tokens） | 显存充裕，可选测 `ROW_SHARD_ATTENTION=1` |

---

## 六、路由与网关改造指南（独立部署 / 接入现有 API 网关）

由于 4+4 架构对外暴露的是 **2 个独立 TP4 后端（`:30001` 与 `:30002`）**，绝不能简单用普通轮询（Round-Robin）负载均衡，否则多轮会话每次落到不同实例会导致 KV 缓存命中率腰斩。

### 方式 A：直接使用本仓独立流式路由（推荐，零改造）
本仓内置的 [`deploy/standalone_4x2_router.py`](deploy/standalone_4x2_router.py) 不依赖 `xtier_86kd`，纯 Python 标准库即可运行：
- 原生支持 SSE 逐块实时流式转发（`read1(65536)` + `flush()`）、多轮前缀粘滞路由、自动故障转移、`/v1/models` 别名补齐、`Bearer` / `x-api-key` 鉴权与 `/health` 状态端点。
- 如前方再套 Nginx / Caddy 做 HTTPS 终止，务必关闭缓冲并放宽超时：
  ```nginx
  location /v1/ {
      proxy_pass http://127.0.0.1:8000;
      proxy_http_version 1.1;
      proxy_buffering off;
      proxy_cache off;
      chunked_transfer_encoding on;
      proxy_read_timeout 1800s;
      proxy_send_timeout 1800s;
  }
  ```

### 方式 B：改造你已有的网关（Nginx / OpenResty / FastAPI / LiteLLM / OneAPI）

如果你要将 `2×TP4` 接入已有业务网关，请务必落实以下 **5 条血泪验证过的改造要点**（完整参考实现见 [`deploy/tf500_dual_proxy.py`](deploy/tf500_dual_proxy.py) 与 [`deploy/patches/integrate_tf500.md`](deploy/patches/integrate_tf500.md)）：

1. **前缀粘滞路由（跳过纯 `system`，混入 `tools`）**：
   - DeepSeek-V4.1-Flash 采用混合线性注意力（`continuation state` + `paged latent`），GPU 与 200G DRAM 缓存均按**已完成轮次的精确前缀**命中。
   - 提取前缀哈希时**必须跳过开头的纯 `system` / `developer` 消息**（从第一条非系统消息开始累积 BLAKE2b 哈希），否则并发多 Agent 共享相同系统提示词时会全部打到同一个 TP4 实例，造成半机空转；同时把 `tools` 定义混入初始哈希种子。
2. **粘滞偏斜阈值 `max_skew` 设 `8~10`（搭配每实例 `max_inflight=16`）**：
   - 真实 Coding Agent（如 `dsh`）在执行本地命令/单测期间，两实例瞬时在途请求数会有 4–8 的自然抖动。若 `max_skew` 设得过小（如 `4`），会误触发过载回退把 100K 热上下文会话甩到另一实例导致全量冷重算。
3. **后端健康探测必须加单飞锁（Single-Flight）+ Stale-While-Revalidate**：
   - 严禁让并发请求在探测缓存 TTL 过期瞬间同时打 `/v1/models`（实测 32 并发无单飞锁会造成 `7.96s` 惊群卡顿，加单飞锁后降至 `0.017s`）。
4. **SSE 流式模型名改写必须按行缓冲 & 放大监听队列**：
   - 若上游返回模型名与对外约定的别名不同，必须按 `\n` 行边界缓冲后再替换（见 `LineBufferedModelRewriter`），不可对原始 TCP 块做字符串替换（容易在 JSON 字段中间被切开）。
   - Python `ThreadingHTTPServer` 默认 `request_queue_size = 5`，在 `C=16/32` 突刺下会触发 TCP SYN 丢包重传（卡顿 3–7 秒），务必显式设为 `request_queue_size = 256` + `daemon_threads = True`。
5. **与旧后端（如 SGLang / vLLM）共存切换时**：
   - 仅在**后端模式切换或全部后端离线**时清空前缀 LRU（`router.reset()`）；同一模式下单个端口掉线/恢复**不清表**（存活实例的映射保持有效，指向掉线实例的会话按请求 `failover`）。上游建连失败时主动失效探测缓存并重试一次，确保切换窗口零 `502`。
   - 探测 `/v1/models` **超时**（实例满载忙）需连续 `--probe-fail-threshold`（默认 `2`）次才摘除；连接被拒 / 非 `200` 立即摘除。
6. **有状态请求与多 Agent 蜂群**：
   - `previous_response_id` 与 `/v1/responses/<id>[/cancel|/input_items]` 必须回到持有该响应的实例，**不参与过载回退**（仅实例不健康时才迁移）。
   - 同一会话键（`x-session-id` / `prompt_cache_key` / Claude Code `metadata.user_id`）下的**全新前缀**（子代理首轮、上下文压缩后）按最少负载分配，会话键只做平局偏好，避免蜂群全部挤到主会话所在实例。
   - **首条消息相同的多个会话**（同一份任务书派给多个子代理；`/v1/messages` 下系统提示词不参与哈希时尤其常见）：从第二轮起各自只共享首条消息，路由识别为分叉后按负载分散，并只登记各自独有的后续前缀，共享的首条前缀落点不动；深层分叉（如重新生成最后一条回复）仍留在热实例，只有被过载回退时才把自己的后续前缀记到新实例。
   - 新前缀在**请求进入时**即登记落点（而非流式结束时），并发首轮请求不会被拆到两个实例。
   - 命中热前缀且请求体估算 ≥ `TF500_PROXY_STICKY_SKEW_EXEMPT_TOKENS`（默认 `32000`，`0` 关闭）的大上下文不受 `max_skew` 影响，仅在 `max_inflight` 硬上限且另一实例仍有余量时回退。

---

## 七、快速验证（纯离线，不影响线上服务）

```bash
# 运行全部 39 项离线单测（含 AMD NPS4 interleave、单飞锁防惊群、独立 SSE 流式路由端到端 Mock）
pytest -v
```

停机窗口导出与上线步骤见 [`docs/03-cutover-and-verification-runbook.md`](docs/03-cutover-and-verification-runbook.md)。

---

## 八、后续演进：双 PEX89144（`x32 平衡 + x32 fabric`）自改 TP8 方案与预估

> 完整源码审计、SM120 `k64` 硬件拍数证明、显存逐字节核账与到货验收清单见 [`docs/04-tp8-pex89144-roadmap-and-n64-padding-plan.md`](docs/04-tp8-pex89144-roadmap-and-n64-padding-plan.md)。

上游 `hyperflare-recipes` 目前将 `deepseek41` 限制在 `TP3 / TP4 / TP6`，核心原因在于 `moe_intermediate_size = 2304` 切到 TP8 后为 **`288`**（`288 % 128 == 32`），默认会被 FlashInfer `b12x` 自动补零到 `384`（多占 `+33.3%` 权重与算力）。

经源码逐行审计，FlashInfer `b12x` 通信层已原生支持 `world_size=8`，模型其余维度均完美整除 8（`o_groups=8` 每卡刚好 1 组），且**无需手写任何 CUDA/CuTe 内核**——只需在 `weights.py` 加载专家切片时将 `288` 尾部补零至 **`320`（`320 % 128 == 64`）**，即可数学 100% 比特无损地直接命中现成高速 **`w4a8_n64_repacked`** 内核，并已达到 Blackwell SM120 `k64` Tensor Core 的物理最小拍数下限（`ceil(288/64) = 5` 拍 = `320/64`）。

在搭载 **双 AMD EPYC Genoa/Turin（24 通道 DDR5）+ 双 Broadcom PEX89144（`x32 平衡 + x32 fabric`，同组 `PIX` / 跨组 `x32` 128 GB/s 直连）** 的 8 卡机上，自改 TP8 相对现役无 Switch 4+4 的预估收益如下（以下为理论预估，待新机到货实测回填）：

| 维度（DeepSeek-V4.1-Flash） | 现役无 Switch 4+4（实测） | 新机 PEX89144 4+4（预估） | 新机 TP8 · 默认 `384`（预估） | 新机 TP8 · `288→320`（推荐预估） |
|---|---:|---:|---:|---:|
| **C=1 单流 Decode（8K–16K，84G 卡）** | `468 – 476 tok/s` | `~500 – 535 tok/s` | `~530 – 600 tok/s` | **`~570 – 650 tok/s`**（96G 卡可探 `700`） |
| **C=1 单流冷 Prefill（0 缓存）** | `29K – 33K tok/s`（V3 实测） | `~27K – 30K tok/s` | `~42K – 50K tok/s` | **`~45K – 54K tok/s`**（256K 首字 ~5s） |
| **C=8 中并发总 Decode** | `1,530 – 1,631` | `~1,700 – 1,850` | `~1,700 – 2,000` | **`~1,850 – 2,200`** |
| **C=32 满并发总 Decode** | `3,041 – 3,383`（V3 实测，重叠峰 `3,666`） | **`~3,200 – 3,550`** | `~2,800 – 3,300` | `~3,100 – 3,550` |
| **纯 GPU 显存 KV（8×84GB 6000D）** | **`21.93M`**（V3 分 2 份各 `10.97M`） | `19.31M`（分 2 份） | `33M – 35M` 统一共享 | **`42M – 44M` 统一共享**（单会话 **4.4×**） |
| **纯 GPU 显存 KV（8×96GB 6000）** | — | `~47M`（分 2 份各 `~23.5M`） | `47M – 50M` 统一共享 | **`56M – 59M` 统一共享**（单会话 **6.0×**） |
| **1 TiB 主机内存 KV 卸载** | `400 GiB`（2×200G 分隔） | `400 GiB`（2×200G） | `550–640 GiB` 单池（`~75–85M`） | **`550–640 GiB` 单池（`~75–85M` 零重复）** |
