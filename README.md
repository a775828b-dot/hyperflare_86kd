# hyperflare_86kd

面向 **8 卡 Blackwell（SM120）服务器** 的 **DeepSeek-V4.1-Flash（`1017` / `1214`）** HyperFlare 独立工程仓，原生支持两种互补架构且**互不干扰**：

1. **4+4 极速模式（`2 × TP4` 双实例，原 `tf500` 8 × RTX PRO 6000D 84GB / RTX PRO 6000 96GB）**：物理隔离双 Socket（0 跨 UPI 通信）、32 并发、保留 Vision + DSpark 7-draft、NUMA 本地内存 `ZKV1` 卸载，与 `:8100` 启动台 `ds41-86kd` 一键互切。
2. **🆕 单实例 TP8 模式（现已正式支持 `8 × NVIDIA RTX PRO 5000 72GB` 及 6000D / 6000，升级至 V2 无损版）**：通过自研 `288 → 320` 零填充重排（`n64_repack` + 默认 `native` 零解压 / 可选 CSF）、**110-SM RTX PRO 5000 `b12x` 核级修复** 及 **Tier 1+2 宿主机 PCIe / 融合 mHC / `remote_push_rsag` 提速**，在 72GB 显存、严格 `--mla-compute-mode bf16` 零精度损失下解锁原生 `--row-shard-attention`、`--prefill-chunk-size 16384`、`--image-concurrency 8`、`--packed-prefill` 与 **`25.01M`（`csf` 可达 `27.25M`）单池完全统一纯显存 FP4 KV**（支持按需开启 `--kv-cache-extend 48M` 两级 CUDA VMM）+ **最高 `1,512 GiB`（2.2 TiB 宿主机，`c=48` 满配）/ `560 GiB`（1 TiB 宿主机，`c=32`）CPU `ZKV1`（`9.59×` 无损压缩）DRAM 卸载** + 升级版 **`:8000` HTTP/1.1 Keep-Alive + `TCP_NODELAY` + 250K 粘滞 LRU 统一网关**。

---

## 一、双架构定位与 `RTX PRO 6000D (4+4 V3)` vs `RTX PRO 5000 (TP8 V2)` 正面对比

| 维度 | `ds41-86kd`（SGLang Wave 4） | **`ds41-hf-4x2`（4+4 V3 · `8×RTX PRO 6000D 84GB`）** | **🆕 `ds41-hf-tp8`（单实例 TP8 V2 · `8×RTX PRO 5000 72GB`）** |
|---|---|---|---|
| **框架与并行** | SGLang + XTier（`TP8 + DP8`） | HyperFlare Rust `Helios`（**`2 × TP4`**，NUMA 0/1 隔离） | HyperFlare Rust `Helios`（**单实例 `TP8` V2**，288→320 + `native` + 融合 mHC） |
| **并发与视觉** | 64 并发 | 32 并发（2×16），Vision `4×2` + DSpark 7-draft | **32 并发（统一单池），Vision `8` 路并发（`57.7 ms` / 8 路 `0.456 s`）+ DSpark 7-draft** |
| **GPU 纯显存 FP4 KV 池** | `108.29M`（FP8/混合） | `21.93M`（分 2×`10.97M` 池，`5,188` 快照槽） | **`25.01M`（`native` 单池统一，`+14.0%`，`5,914` 槽；`csf` `27.25M` / VMM `48.00M`）** |
| **DRAM 无损 KV 卸载** | 无 | `400 GiB` · CPU `ZKV1` `4.95×`（128K 恢复 `322.3 ms`） | **`560 GiB` · CPU `ZKV1` `9.59×`（`10.20 GB/s`，128K 真 DRAM 恢复 `308.0 ms`，`Swap Δ=0`）** |
| **8 卡冷 Prefill 峰值** | `38,289 tok/s` | `68,056 tok/s`（`64K×16`） | **`79,396 tok/s`（`128K×16`，probe `81,606`，48/48 全胜，均 `+41.25%`）** |
| **单流 1M 冷 Prefill** | `98.2 s`（`10,627 tok/s`） | `42.45 s`（`24,579 tok/s`） | **`15.01 s`（`69,512 tok/s`，比 6000D 4+4 快 `2.83×`；1M 多流全破 70K）** |
| **单流 Decode (`C=1`)** | `216–255 tok/s` | `323–430 tok/s`（`b1/w8` `9.83 ms`） | **`468–751.0 tok/s`（`128K×1` `TPOT 1.33 ms`，`b1/w8` `6.41 ms`，均 `+56.91%`）** |
| **满并发 Decode (`C=32`)** | `3,226` / `3,065` | **`3,250–3,383`（重叠峰 `3,666`）** | **`3,228`（重叠峰 `3,610.2`，`64K×32 D单=121.0` 反超 6000D `+5.6%`）** |
| **防卡顿 64K 冷注入** | `~180–200 ms+` | 集群 `12.69 ms` / 同实例 `147.91 ms`（`0` >250ms） | 同实例 `p99 = 8.31 ms` / `max = 215.65 ms`（**`0` >250ms**） |
| **整机功耗 / 48 格耗时** | — | `3,177.1 W` / `47 分钟` | **`2,800.9 W`（低 `376.2 W`）/ `35 分 58 秒`** |
| **适用场景** | 64 并发超长文 | 双路 84GB/96GB 满并发均衡吞吐（`C=16–32`） | **72GB RTX PRO 5000（及 6000D/6000）极致单流/长文 Prefill、无粘滞分裂大统一 KV** |

![8x RTX PRO 5000 72GB (TP8) vs 8x RTX PRO 6000D 84GB (4+4 V3) 正面对比](bench/reports/rtx6000d-4x2-vs-rtx5000-tp8-comparison.png)

> **报告索引**：
> - **🆕 RTX PRO 5000 72GB 单实例 TP8 48 格全量测速与深度调优报告**：[`bench/reports/04-rtx5000-hyperflare-tp8-48格长上下文测速与调优报告.md`](bench/reports/04-rtx5000-hyperflare-tp8-48格长上下文测速与调优报告.md)
> - **RTX PRO 6000D 84GB 4+4 V3 深度优化、KV 扩容与对比报告**：[`bench/reports/03-tf500-hyperflare-4x2-v3-深度优化与对比报告.md`](bench/reports/03-tf500-hyperflare-4x2-v3-深度优化与对比报告.md)
> - **RTX PRO 6000D 4+4 V3 48/48 全量同口径矩阵明细**：[`bench/reports/02-tf500-hyperflare-4x2-同口径长上下文测速矩阵.md`](bench/reports/02-tf500-hyperflare-4x2-同口径长上下文测速矩阵.md)
> - **V2 初代开发日志**：[`bench/reports/01-tf500-hyperflare-4x2-验证与调优报告.md`](bench/reports/01-tf500-hyperflare-4x2-验证与调优报告.md)

---

## 二、实测 48 格测速表与可视化看板

### 1. 🆕 `8 × NVIDIA RTX PRO 5000 72GB` 单实例 TP8 V2 无损版长上下文全矩阵（`8K → 1M × 1 → 32`，**全 48/48 格通关**，单位 `tok/s`）

每格两行：`P 总 / 单`（8 卡冷 Prefill 总吞吐 / 每流均值，0 缓存）与 `D 总 / 单`（同步并发 Decode 窗口总吞吐 / 每流中位，100.0% 命中）。完整分析、V1→V2 全量对照与五维门禁见 [`04-rtx5000-hyperflare-tp8-48格长上下文测速与调优报告.md`](bench/reports/04-rtx5000-hyperflare-tp8-48格长上下文测速与调优报告.md)，原始数据见 [`matrix-tp8-rtx5000-48of48.json`](bench/reports/matrix-tp8-rtx5000-48of48.json)（V1 CSF 基线留档于 [`matrix-tp8-rtx5000-v1-csf-48of48.json`](bench/reports/matrix-tp8-rtx5000-v1-csf-48of48.json)）。

| 上&#8288;下&#8288;文 | 1&nbsp;并&#8288;发 | 2&nbsp;并&#8288;发 | 4&nbsp;并&#8288;发 | 8&nbsp;并&#8288;发 | 16&nbsp;并&#8288;发 | 32&nbsp;并&#8288;发 |
|:---|:---|:---|:---|:---|:---|:---|
| <b>8K</b> | P&nbsp;总&#8288;<b>61,580</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;61,580<br>D&nbsp;总&#8288;<b>552</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;551.9 | P&nbsp;总&#8288;<b>63,376</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;31,688<br>D&nbsp;总&#8288;<b>951</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;497.7 | P&nbsp;总&#8288;<b>64,216</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;16,054<br>D&nbsp;总&#8288;<b>1,218</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;315.9 | P&nbsp;总&#8288;<b>64,848</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;8,106<br>D&nbsp;总&#8288;<b>1,726</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;249.7 | P&nbsp;总&#8288;<b>63,168</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;3,948<br>D&nbsp;总&#8288;<b>2,404</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;170.7 | P&nbsp;总&#8288;<b>64,682</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,021<br>D&nbsp;总&#8288;<b>3,228</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;111.9 |
| <b>16K</b> | P&nbsp;总&#8288;<b>75,129</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;75,129<br>D&nbsp;总&#8288;<b>591</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;590.5 | P&nbsp;总&#8288;<b>76,726</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;38,363<br>D&nbsp;总&#8288;<b>922</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;488.7 | P&nbsp;总&#8288;<b>77,502</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;19,375<br>D&nbsp;总&#8288;<b>1,153</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;296.0 | P&nbsp;总&#8288;<b>77,527</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;9,691<br>D&nbsp;总&#8288;<b>1,698</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;246.1 | P&nbsp;总&#8288;<b>77,844</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,865<br>D&nbsp;总&#8288;<b>2,372</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;164.6 | P&nbsp;总&#8288;<b>76,716</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,397<br>D&nbsp;总&#8288;<b>3,216</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;114.9 |
| <b>32K</b> | P&nbsp;总&#8288;<b>74,227</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;74,227<br>D&nbsp;总&#8288;<b>701</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;700.5 | P&nbsp;总&#8288;<b>75,188</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;37,594<br>D&nbsp;总&#8288;<b>842</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;463.8 | P&nbsp;总&#8288;<b>75,446</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;18,861<br>D&nbsp;总&#8288;<b>1,245</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;330.2 | P&nbsp;总&#8288;<b>77,715</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;9,714<br>D&nbsp;总&#8288;<b>1,645</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;223.8 | P&nbsp;总&#8288;<b>77,415</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,838<br>D&nbsp;总&#8288;<b>2,300</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;159.0 | P&nbsp;总&#8288;<b>77,991</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,437<br>D&nbsp;总&#8288;<b>3,029</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;104.0 |
| <b>64K</b> | P&nbsp;总&#8288;<b>77,251</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;77,251<br>D&nbsp;总&#8288;<b>573</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;572.8 | P&nbsp;总&#8288;<b>75,587</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;37,793<br>D&nbsp;总&#8288;<b>700</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;442.6 | P&nbsp;总&#8288;<b>76,974</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;19,244<br>D&nbsp;总&#8288;<b>1,263</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;382.6 | P&nbsp;总&#8288;<b>75,675</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;9,459<br>D&nbsp;总&#8288;<b>1,845</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;261.7 | P&nbsp;总&#8288;<b>77,470</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,842<br>D&nbsp;总&#8288;<b>2,385</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;175.1 | P&nbsp;总&#8288;<b>77,438</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,420<br>D&nbsp;总&#8288;<b>3,209</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;121.0 |
| <b>128K</b> | P&nbsp;总&#8288;<b>77,842</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;77,842<br>D&nbsp;总&#8288;<b>751</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;750.5 | P&nbsp;总&#8288;<b>78,167</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;39,083<br>D&nbsp;总&#8288;<b>885</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;539.4 | P&nbsp;总&#8288;<b>77,975</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;19,494<br>D&nbsp;总&#8288;<b>1,219</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;339.0 | P&nbsp;总&#8288;<b>79,160</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;9,895<br>D&nbsp;总&#8288;<b>1,601</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;244.5 | P&nbsp;总&#8288;<b>79,396</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,962<br>D&nbsp;总&#8288;<b>2,279</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;162.4 | P&nbsp;总&#8288;<b>79,282</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,478<br>D&nbsp;总&#8288;<b>3,094</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;115.7 |
| <b>256K</b> | P&nbsp;总&#8288;<b>77,182</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;77,182<br>D&nbsp;总&#8288;<b>514</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;513.5 | P&nbsp;总&#8288;<b>78,316</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;39,158<br>D&nbsp;总&#8288;<b>816</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;443.2 | P&nbsp;总&#8288;<b>78,728</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;19,682<br>D&nbsp;总&#8288;<b>1,156</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;333.4 | P&nbsp;总&#8288;<b>78,509</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;9,814<br>D&nbsp;总&#8288;<b>1,682</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;260.4 | P&nbsp;总&#8288;<b>78,764</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,923<br>D&nbsp;总&#8288;<b>2,259</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;169.5 | P&nbsp;总&#8288;<b>79,143</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,473<br>D&nbsp;总&#8288;<b>2,815</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;101.7 |
| <b>512K</b> | P&nbsp;总&#8288;<b>74,837</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;74,837<br>D&nbsp;总&#8288;<b>468</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;467.7 | P&nbsp;总&#8288;<b>75,859</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;37,930<br>D&nbsp;总&#8288;<b>736</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;547.3 | P&nbsp;总&#8288;<b>75,748</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;18,937<br>D&nbsp;总&#8288;<b>1,012</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;318.7 | P&nbsp;总&#8288;<b>76,231</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;9,529<br>D&nbsp;总&#8288;<b>1,529</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;243.3 | P&nbsp;总&#8288;<b>76,236</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,765<br>D&nbsp;总&#8288;<b>1,932</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;145.3 | P&nbsp;总&#8288;<b>76,294</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,384<br>D&nbsp;总&#8288;<b>2,442</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;93.6 |
| <b>1M</b> | P&nbsp;总&#8288;<b>69,512</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;69,512<br>D&nbsp;总&#8288;<b>514</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;513.6 | P&nbsp;总&#8288;<b>70,355</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;35,178<br>D&nbsp;总&#8288;<b>557</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;403.4 | P&nbsp;总&#8288;<b>70,358</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;17,590<br>D&nbsp;总&#8288;<b>809</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;299.6 | P&nbsp;总&#8288;<b>70,639</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;8,830<br>D&nbsp;总&#8288;<b>1,234</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;209.9 | P&nbsp;总&#8288;<b>70,755</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;4,422<br>D&nbsp;总&#8288;<b>1,634</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;143.8 | P&nbsp;总&#8288;<b>70,484</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;2,203<br>D&nbsp;总&#8288;<b>1,524</b>&nbsp;&#8288;/&#8288;&nbsp;单&#8288;133.8&nbsp;(&#8288;2&#8288;×&#8288;16&#8288;) |

> **实测亮点（V2 无损版 = Tier 1 `flare doctor` 8/8 PASS + Tier 2 `native` 关 CSF + 融合 mHC + 解锁 `remote_push_rsag b=64,t=512`，严格 `--mla-compute-mode bf16`）**：全场 **`35 分 58 秒`** 零干扰跑完 **48/48 格（100.0% 命中、0 OOM / 0 抢占 / 0 失败）**，峰值功耗 **`2,800.9 W`**（8 卡每卡恒定余 **`304 MiB`**）；冷 Prefill **48/48 全格通杀 8×6000D `4+4 V3`（均值 `+41.25%`、峰值 `79,396 tok/s` / probe `81,606 tok/s`，`1M×1` 仅 `15.01 s`、`1M` 多流全破 `70K`）**，单流 Decode **`468–751.0 tok/s`**（`128K×1` `TPOT 1.33 ms`、`32K×1` `701.0`），`64K×32` 稳态全重叠跃升至 **`3,610.2 tok/s`（`D单=121.0` 反超 6000D `+5.6%`）**，`8K×32` 达 **`3,228 / 3,469 ov`**；五维验收（`:8000` Keep-Alive `0.21–0.44 ms`、Vision `8/8` 并发 **`0.456 s` (`+18%`)**、1M NIAH `14.70 s`、Python `975.2 tok/s`、CPU `ZKV1` 128K 真 DRAM 恢复 `308.0 ms` / `0 Swap`）**5/5 全部通关**。

![HyperFlare Single-Instance TP8 (8x RTX PRO 5000 72GB) Dashboard](bench/reports/tp8-rtx5000-dashboard.png)

### 2. `8 × RTX PRO 6000D 84GB` HyperFlare 4+4 **V3** 长上下文全矩阵（`8K → 1M × 1 → 32`，**全 48/48 格通关**，单位 `tok/s`）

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

### 3. 4+4 V3 vs V2 vs Wave 4 全景对比 / 看板 / `:8100` 启动台截图

![HyperFlare 4+4 V3 vs V2 vs Wave 4 全景提速对比](bench/reports/v3-vs-v2-vs-w4-comparison.png)

![HyperFlare 4+4 V3 Decode & Prefill Dashboard](bench/reports/sparkdash-hf4x2.png)

![TF500 启动台双卡片](bench/reports/tf500-console-two-cards.png)

### 4. 🆕 `8 × RTX PRO 5000 72GB` 单实例 TP8 `c=48` + `1,512 GiB` CPU `ZKV1` 大内存满配实测（2026-12-17）

在双路 `2 × EPYC 9K65 + 2.2 TiB DDR5` 服务器上，通过 `MAX_CONCURRENCY=48`（`--speculative-token-capacity 320 --speculative-graph-budget 112`）、最优 `--mtp-token-budget 240`、`HOST_RAM_GIB=2228` + `PREFIX_CACHE_GIB=1728`（`mem_guard` 自动压入 **`1,512 GiB` CPU `ZKV1`**，约 `~170M+` 无损 DRAM KV 池，`Swap Δ=0`，宿主机仍留 `~401 GiB` 可用内存）及 `GPU_RESERVE_GIB=6.5`（兼容 Driver 595 大页表开销与多卡 RM 保留差异，实得 `17.37M` 纯显存统一 KV），完整跑通 `C=1 → 48` 12 格同口径实测（原始数据见 [`tp8_c48_1512g_mtp240_20261217.json`](bench/reports/tp8_c48_1512g_mtp240_20261217.json)）：

| 上下文 × 并发 | 冷 Prefill 总吞吐 | 并发 Decode（重叠峰 / 窗口墙钟） | 单流 Decode 中位 | 缓存命中 | 整机 GPU 功耗 |
|---|---:|---:|---:|---:|---:|
| **`8K × 1`** | `39,062 tok/s` | **`620.0`** / `620.0 tok/s` | `620.0 tok/s` | `100.0%` | `848 W` |
| **`8K × 4`** | `51,272 tok/s` | **`1,266.7`** / `1,150.7 tok/s` | `322.1 tok/s` | `100.0%` | `1,303 W` |
| **`8K × 16`** | `55,291 tok/s` | **`2,319.5`** / `2,068.5 tok/s` | `149.4 tok/s` | `100.0%` | `1,978 W` |
| **`8K × 32`** | `62,926 tok/s` | **`3,374.9`** / `2,879.0 tok/s` | `109.7 tok/s` | `100.0%` | `2,268 W` |
| **`8K × 48`** | `62,240 tok/s` | **`3,872.0`** / `3,335.2 tok/s` | `83.4 tok/s` | `100.0%` | `2,357 W` |
| **`64K × 16`** | `80,141 tok/s` | **`2,527.5`** / `2,175.4 tok/s` | `164.8 tok/s` | `100.0%` | `2,674 W` |
| **`64K × 32`** | **`81,134 tok/s`** | **`3,244.7`** / `2,713.6 tok/s` | `103.6 tok/s` | `100.0%` | `2,664 W` |
| **`64K × 48`** | `80,796 tok/s` | **`3,792.9`** / `3,129.0 tok/s` | `81.9 tok/s` | `100.0%` | `2,684 W` |
| **`128K × 32`** | `80,994 tok/s` | **`3,402.9`** / `2,785.7 tok/s` | `110.2 tok/s` | `100.0%` | `2,707 W` |
| **`128K × 48`** | `80,683 tok/s` | **`3,773.7`** / `3,081.7 tok/s` | `81.0 tok/s` | `100.0%` | `2,724 W` |
| **`512K × 32`** | `76,606 tok/s` | **`3,113.6`** / `2,300.6 tok/s` | `97.9 tok/s` | `100.0%` | `2,764 W` |
| **`512K × 48`** *(25.17M > 17.37M VRAM)* | `75,453 tok/s` | `120.0 tok/s`（墙钟，ZKV1 往返） | `90.2 tok/s` | `45.8%` | `2,671 W` |

> **关键工程结论与运行时调优（2026-12-17）**：
> - **`MTP_TOKEN_BUDGET` 三档实测对比（`192` vs `240` vs `320`，`c=48`）**：[`tp8_c48_mtp192_sweep_20261217.json`](bench/reports/tp8_c48_mtp192_sweep_20261217.json) 与 [`tp8_c48_mtp320_sweep_20261217.json`](bench/reports/tp8_c48_mtp320_sweep_20261217.json) 实测表明 **`MTP_TOKEN_BUDGET=240` 全段最优**——`8K×1` 达 `620.0 tok/s`（`192`: `564.2`, `320`: `600.6`），`8K×16` 达 `2,319.5 tok/s`（较 `192/320` 高 `+7.5%`），且 `8K×48` / `64K×48` 墙钟吞吐均居首位，`start-hyperflare-tp8.sh` 已按 `MAX_CONCURRENCY>=48` 自动选择 `240`。
> - **`:8000` 网关升级**：粘滞前缀路由默认 LRU 容量由 `100,000` 扩至 **`250,000`**（可通过 `TF500_PROXY_STICKY_MAX_ENTRIES` / `--max-entries` 配置），并修正单端口 TP8 探测标签为 **`HyperFlare · TP8`**；`:8000` 端到端 `8K×48` 压测（开启鉴权）实测冷 Prefill `61,404 tok/s`、Decode 重叠峰 `3,843.8 tok/s`（`100%` 命中、`0` 错误），与直连 `:30000` 差距 `< 0.8%`。
> - **超大 ZKV1 池（`1,512 GiB`）显存保留说明**：每卡映射 `1,512 GiB` 锁页主机内存约额外占用 `~2.2 GiB` GPU 页表开销，因此在 `start-hyperflare-tp8.sh` 中将默认 `GPU_RESERVE_GIB` 设为 `6.5`（1 TiB 机器配 `560 GiB` ZKV1 时可改回 `GPU_RESERVE_GIB=1.0` 获取完整 `25.01M` 纯显存 KV）。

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
│   ├── cli.py                                 # `ignition-86kd`（4+4）与 `ignition-ds41-tp8`（TP8）独立 CLI
│   ├── recipe.py                              # 84G 专属 `deepseek41_86kd` 4+4 Recipe（保留 Vision+DSpark、解锁 T->0）
│   ├── recipe_tp8.py                          # 🆕 单实例 TP8 `deepseek41_tp8` Recipe（适配 72G PRO 5000 / 6000D / 6000，原生 chunk=16384 + row-shard-attention + Vision=8）
│   └── ram_offload.py                         # NUMA mem_guard 内存护栏核算（同时支持 4+4 双池与 TP8 单池 / 可选 --kv-cache-extend）
├── deploy/
│   ├── env.sh                                 # `/data/hyperflare` 隔离工具链环境变量
│   ├── export-86kd-tp4.sh                     # 停机窗口导出 84G 专属 TP4 runtime core
│   ├── export-ds41-tp8.sh                     # 🆕 导出单实例 TP8 runtime core（288→320 + native/csf + 融合 mHC + ulimit -Sn 65536）
│   ├── start-hyperflare-4x2.sh                # 4+4 双实例编排（NUMA0 :30001 + NUMA1 :30002 + flock + mem_guard）
│   ├── start-hyperflare-tp8.sh                # 🆕 单实例 TP8 编排（:30000，支持 c=48 + 1,512G CPU ZKV1 + budget=240 或 c=32 + 560G，可选 KV_CACHE_EXTEND=48M）
│   ├── tf500_console_card.py                  # `:8100` 启动台新卡片模块（可选，仅挂接现有控制台时需要）
│   ├── tf500_dual_proxy.py                    # 双模式自动探测（单飞锁）+ 前缀粘滞路由 + SSE 行缓冲模型别名改写核心库
│   ├── standalone_4x2_router.py               # 零依赖独立 `:8000` 网关（已升级 HTTP/1.1 Keep-Alive + TCP_NODELAY + 上游连接池，同时支持 4+4 与 TP8）
│   ├── crontab-watchdog.fixed                 # 修复 crontab watchdog `|| ... &&` 优先级日志刷屏
│   └── patches/
│       ├── flashinfer-pcie-sm120.patch        # 必打：解锁 twoshot_pairwise 128/256/512 + 解锁 remote_push_rsag 完整网格 + 🆕 修复 110-SM RTX PRO 5000 split-lagged mHC 越界
│       ├── hyperflare-recipes-sm120-pcie.patch# 4+4 必打：禁用慢速融合 mHC + 补齐 FusedSwiGLUDown benchmark_call
│       ├── hyperflare-recipes-tp8-n64.patch   # 🆕 TP8 必打：288→320 n64_repack 零填充 + CSF + world_size=8 解锁
│       └── integrate_tf500.md                 # 可选：挂入现有 tf500_console.py / tf500_api_proxy.py 指南
├── bench/
│   ├── verify_4x2_gates.py                    # 4+4 轻量门禁脚本
│   ├── full_4x2_validation.py                 # 4+4 五维全量验收与速度矩阵
│   ├── run_matrix_hf4x2.py                    # 4+4 48 格（8K→1M × 1→32）断点续跑压测脚本
│   ├── run_dsh_hf_e2e.py                      # 真实 @deepseek-ai/dsh 端到端编程闭环与多并发对比压测
│   ├── run_matrix_tp8.py                      # 🆕 单实例 TP8 1:1 同口径 48 格长上下文压测脚本
│   ├── verify_tp8_gates.py                    # 🆕 TP8 五维门禁验收（Keep-Alive / Vision 8路 / 精度+1M NIAH / 抗卡顿 / CPU ZKV1 卸载）
│   ├── probe_tp8_tuning.py                    # 🆕 TP8 运行时 MTP budget / alpha / scheduler / VMM 扩展 4 点快测
│   ├── render_tp8_report.py                   # 🆕 高清看板与 6000D vs PRO 5000 对比图渲染脚本
│   └── reports/
│       ├── 01-tf500-hyperflare-4x2-验证与调优报告.md
│       ├── 02-tf500-hyperflare-4x2-同口径长上下文测速矩阵.md
│       ├── 03-tf500-hyperflare-4x2-v3-深度优化与对比报告.md
│       ├── 04-rtx5000-hyperflare-tp8-48格长上下文测速与调优报告.md   # 🆕 RTX PRO 5000 TP8 完整 48 格报告
│       ├── matrix-tp8-rtx5000-48of48.json / matrix-tp8-rtx5000-v1-csf-48of48.json / validation-tp8-results.json / tuning-tp8-ablation.json / probe-tp8-tier1-2.json
│       ├── rtx6000d-4x2-vs-rtx5000-tp8-comparison.png / tp8-rtx5000-dashboard.png / tp8-vs-4x2v3-vs-w4-comparison.png
│       ├── matrix-hf4x2-v3-48of48.json / matrix-hf4x2-v2-48of48.json
│       ├── validation-4x2-v3-results.json / dsh-hf-4x2-v3-results.json / routing-stress-v3-results.json
│       ├── v3-vs-v2-vs-w4-comparison.png / sparkdash-hf4x2.png / tf500-console-two-cards.png
└── tests/
    ├── test_recipe_and_mem_guard.py           # 4+4 Recipe 契约与 NUMA mem_guard 单测
    ├── test_tp8_recipe_and_mem_guard.py       # 🆕 TP8 Recipe、mem_guard、--kv-cache-extend 与 4+4 隔离单测
    └── test_dual_proxy_and_console.py         # 代理、粘滞路由、故障转移、HTTP/1.1 Keep-Alive 与启动台卡片端到端测试
```

---

## 四、从零部署步骤（其他机器独立复现）

> **前提**：本仓库不包含模型权重与已导出的 `.safetensors` runtime core（`~474 GiB`），部署者需自行准备 `DeepSeek-V4.1-Flash-1017` 原始权重（全程只读）并在目标机器上本机执行一次导出（绑定本机 GPU 架构与 PCIe 拓扑调优结果，约 1.5 小时）。

### 1. 基础环境与依赖版本（已验证基线）
- **硬件**：8 × SM120 Blackwell GPU（支持 **RTX PRO 5000 72GB [单实例 TP8]**、**RTX PRO 6000D 84GB [4+4 / TP8]**、**RTX PRO 6000 96GB [4+4 / TP8]**），推荐主机内存 `1–2 TiB`（`512 GiB` / `256 GiB` 见下方适配表），磁盘可用空间 `>= 1.2 TB`。
- **工具链**：CUDA Toolkit `13.2.2`、PyTorch `2.14.1+cu132`（Python `3.12`）、`nvidia-cutlass-dsl==4.8.1`、Rust `1.94+`、系统包 `numactl` / `liburing-dev` / `nasm` / `protobuf-compiler` / `pkg-config` / `libssl-dev`。

### 2. 拉取 3 个上游仓并打入必选补丁（缺一不可）

```bash
export HYPERFLARE_ROOT=/data/hyperflare   # 可改为任意大空间目录
mkdir -p "${HYPERFLARE_ROOT}/src" "${HYPERFLARE_ROOT}/bin" "${HYPERFLARE_ROOT}/cores" "${HYPERFLARE_ROOT}/logs"
cd "${HYPERFLARE_ROOT}/src"

# 1) Rust 推理引擎 Helios (flare) — 无需补丁（TP8 与 --kv-cache-extend 已在 9ab3c99d 验证）
git clone https://github.com/NVIDIA/hyperflare-inference.git
# 4+4 V3 验证基线: 3d1614cc；TP8 + PR #970 最新验证基线: 9ab3c99d
git -C hyperflare-inference checkout 9ab3c99d
# 按上游 README 编译 flare 二进制并放到 ${HYPERFLARE_ROOT}/bin/flare

# 2) FlashInfer (b12x PCIe 分支) + 必打补丁（含 110-SM RTX PRO 5000 修复）
git clone https://github.com/local-inference-lab/flashinfer.git
git -C flashinfer checkout 9c1dd0ac
git -C flashinfer apply /path/to/hyperflare_86kd/deploy/patches/flashinfer-pcie-sm120.patch

# 3) HyperFlare Recipes + 补丁
git clone https://github.com/local-inference-lab/hyperflare-recipes.git
git -C hyperflare-recipes checkout 07fa087d
# 若部署 4+4：应用 hyperflare-recipes-sm120-pcie.patch；若部署 TP8（含 72GB RTX PRO 5000）：应用 hyperflare-recipes-tp8-n64.patch
git -C hyperflare-recipes apply /path/to/hyperflare_86kd/deploy/patches/hyperflare-recipes-tp8-n64.patch

# 4) 在隔离 Python 3.12 venv 中以 editable 方式安装
pip install -e ./flashinfer --no-build-isolation --no-deps
pip install -e ./hyperflare-recipes --no-deps
pip install -e /path/to/hyperflare_86kd --no-deps
```

**为什么这些补丁必打？**
- [`flashinfer-pcie-sm120.patch`](deploy/patches/flashinfer-pcie-sm120.patch)：① **自研突破**——将 `twoshot_pairwise` CTA 线程解锁为 `(128, 256, 512)` 硬件实测择优，无 Switch AllReduce 延迟降低 **`9%–18.5%`**；② **🆕 解锁 `remote_push_rsag` 完整 `(blocks, threads)` 网格**（在 `iommu=pt + RelaxedOrdering=1` TP8 主机上选中 `b=64, t=512`，单次通信再降 `11.9%–12.0%`，零影响 `4+4`）；③ 剪枝 `>16 KiB` 慢速候选；④ **🆕 修复 110-SM RTX PRO 5000 在 `_split_lagged.py` 中的 `readonly_fn_m8_grid_ctas` 缓冲区越界**（零影响 `>=128 SM` 6000D 与 `48 SM` GB10）。
- [`hyperflare-recipes-sm120-pcie.patch`](deploy/patches/hyperflare-recipes-sm120-pcie.patch)（4+4）：屏蔽无 Switch 下慢速融合 mHC AllReduce 并补齐 `PreparedFusedSwiGLUDown._benchmark_call`。
- [`hyperflare-recipes-tp8-n64.patch`](deploy/patches/hyperflare-recipes-tp8-n64.patch)（TP8）：在 `load_fp4_experts` 中实现 `288 → 320` 零填充 `n64_repack` + 在线 CSF，并解锁 `bootstrap.py` / `trellismx.py` 的 `world_size=8` 支持。

### 3. 导出与启动：4+4 模式 vs 单实例 TP8 模式（含 RTX PRO 5000 72GB）

**方式一：🆕 单实例 TP8（推荐 8×RTX PRO 5000 72GB，亦支持 6000D / 6000）**
```bash
# 1) 导出单文件 TP8 核心（约 1.5 小时，需 8 卡空闲，自动设置 ulimit -Sn 65536）
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214 \
HYPERFLARE_ROOT=/data/hyperflare \
bash deploy/export-ds41-tp8.sh

# 2) 启动 TP8 冠军配置（:30000；25.01M 纯显存 KV + 560 GiB CPU ZKV1 DRAM + budget=160；如需 48M VMM 加 KV_CACHE_EXTEND=48M）
HYPERFLARE_ROOT=/data/hyperflare \
bash deploy/start-hyperflare-tp8.sh

# 3) 启动统一 HTTP/1.1 Keep-Alive + TCP_NODELAY 网关（:8000/v1 -> :30000）
python3 deploy/standalone_4x2_router.py \
  --host 0.0.0.0 --port 8000 \
  --ports 30000 --max-inflight 32
```

**方式二：4+4 双 TP4 模式（原 `tf500` 8×RTX PRO 6000D 84GB / 96GB）**
```bash
# 1) 导出本机 TP4 Runtime Core（约 1.5 小时，需 4 卡空闲）
MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017 \
GPUS=0,1,2,3 \
HYPERFLARE_ROOT=/data/hyperflare \
bash deploy/export-86kd-tp4.sh

# 2) 拉起双 TP4 实例 (:30001 & :30002)
HYPERFLARE_ROOT=/data/hyperflare \
bash deploy/start-hyperflare-4x2.sh

# 3) 拉起统一 HTTP/1.1 Keep-Alive 流式路由 (:8000/v1 -> :30001/:30002)
python3 deploy/standalone_4x2_router.py \
  --host 0.0.0.0 --port 8000 \
  --ports 30001,30002 \
  --max-inflight 16 --max-skew 10 \
  --api-key "sk-your-secret-key"
```

> 首次使用本地自签名 Core 前，若处于非交互终端，可在首次 `flare run` 附加 `--dangerously-approve-key <日志打印的公钥指纹> --dangerously-accept-publisher local-development` 写入 `~/.config/flare/trust.toml`，后续即可通过启动脚本无感拉起。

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
# 运行全部 46 项离线单测（含 4+4 / TP8 Recipe、mem_guard、--kv-cache-extend、HTTP/1.1 Keep-Alive 网关与单飞锁端到端 Mock）
pytest -v
```

停机窗口导出与上线步骤见 [`docs/03-cutover-and-verification-runbook.md`](docs/03-cutover-and-verification-runbook.md)。

---

## 八、自改 TP8（`288 → 320`）落地进展与双 PEX89144 展望

> **2026-12-15 已在无 Switch 双路 EPYC + `8 × NVIDIA RTX PRO 5000 72GB` 上完成完整落地与 V2 无损版 48/48 格实测通关**（详见 [`bench/reports/04-rtx5000-hyperflare-tp8-48格长上下文测速与调优报告.md`](bench/reports/04-rtx5000-hyperflare-tp8-48格长上下文测速与调优报告.md)），实测冷 Prefill **48/48 全格通杀 6000D（峰值 `79,396 tok/s` / probe `81,606 tok/s`）**、单流 Decode **`468–751.0 tok/s`**、`1M×1` 冷 TTFT **`15.01 s`**、纯显存统一 KV **`25.01M`**（`csf` 可达 `27.25M`），已全面验证并超越此前单流理论预估！原 PEX89144 架构调研与逐字节显存核账留档于 [`docs/04-tp8-pex89144-roadmap-and-n64-padding-plan.md`](docs/04-tp8-pex89144-roadmap-and-n64-padding-plan.md)。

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
