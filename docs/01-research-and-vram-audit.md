# 01 · HyperFlare 调研与 84GB RTX PRO 6000D 逐字节显存核账

> 调研日期：2026-12-03
> 目标机型：`tf500`（8 × NVIDIA RTX PRO 6000D `85,651 MiB = 83.64 GiB`/卡、SM120、双路 Xeon 6737P、1 TiB DDR5、无 NVSwitch / 无 PCIe Switch）
> 目标模型：`/data/models/DeepSeek-V4.1-Flash-1017`（commit SHA `1bae0e1088993b9b82de08f59de5be5a34e42170`，与官方 `deepseek41` recipe 100% 字节一致）

---

## 一、上游仓库与核心机制

- **核心运行时**：`NVIDIA/hyperflare-inference`（Apache-2.0），采用「编译期 Python `Ignition` + 运行期零 Python Rust `Helios`」架构；
- **官方配方**：`local-inference-lab/hyperflare-recipes`（Apache-2.0），内置 `deepseek41` 配方，原生支持外部独立 recipe 仓包装（零上游补丁）；
- **预编译参考包**：`local-inference-lab/DeepSeek-V4.1-Flash-1017-FLARE`（`gb202` 分支，面向 4×96GB RTX PRO 6000）。

### 为什么实测快很多？
1. **纯 Rust 零 Python 调度 + 单图融合 DSpark 投机验证**：proposal + GPU 前缀分配 + target 校验 + 状态提交全在单张 CUDA Graph 内执行（4×96G 实测单步 `5.55 ms`）；
2. **Inline 1-bit CSF 无损压缩 MXFP4 Expert Scale**（`flashinfer#191`）：省 `~3.4 GiB/卡` 且零 `STS` 寄存器直接解码；
3. **Row-Sharded Prefill + 仅用 TP4**：在双路无 Switch 服务器上，拆成 `NUMA 0 (GPU 0–3)` + `NUMA 1 (GPU 4–7)` 两个独立 TP4 实例，**彻底绕开跨 UPI `SYS` 通信瓶颈**。

---

## 二、逐字节显存核账（直接实测 HF `gb202/weights/tp4/rank-0`）

| 组成项 | 精确字节 / GiB（每卡） | 备注 |
|---|---:|---|
| 40 层骨干 CSF 权重（`layer-000..039`） | `65.919 GiB` | 均值 `1,687.53 MiB/层`，TP4 物理下限 |
| 基础杂项（Embedding + LM Head + DSpark 3层 + **Vision**） | `4.366 GiB` | `misc.safetensors` `6.690 GiB` 减去 `row-shard-attention` `2.324 GiB`；其中 Vision + 4 图像槽合计 `< 1 GiB` |
| **保留 Vision + DSpark 纯权重底盘** | **`70.285 GiB`** | 不可再省 |
| `--row-shard-attention`（前 20 层全头复制） | `+2.324 GiB` | **84G 定制版关闭**：Decode **0% 损失**，冷 Prefill 仅差 `~11–12%`，每实例多赚 `+2.8M` GPU KV（双实例 `+5.6M`） |
| 运行缓冲（`initial-state` `0.86G` + Scratch + DMA + CUDA 图 + 驱动余量） | `~3.7–4.5 GiB`（定制 `C=16, chunk=4096`）<br>`~6.3 GiB`（官方 `gb202` `C=64, chunk=16384`） | `gb202` 已加载 `77.48 GiB` + 驱动安全余量 `~1.4 GiB` = `~78.9 GiB` |

### 精确 KV 池换算（实查 `deepseek41/pool.py`）
- **KV 精度**：主 KV 为 **4-bit（FP4）**（`COMPRESSED_RECORD_BYTES = 288 B` = `256 B` FP4 + `32 B` scale），稀疏索引器为 **MXFP4**（`68 B`），局部 128-token SWA 为 **FP8**（`528 B`，存于续传状态槽不占全局页池）。
- **每页字节**：`128 token` 逻辑页 = `(64×3 + 128) × (288 + 68)` = **`113,920 字节`** → **`890 字节/token/卡`**（每 `1 GiB` ≈ **`1.206M` token**）。

| 4+4 双实例方案（8 × 83.64 GiB 6000D，保留 Vision） | 单卡总固定占 | 单卡剩给 KV | 单实例 GPU KV | **双实例总 GPU KV** |
|---|---:|---:|---:|---:|
| 直跑官方 `gb202` 预编译包 | `~78.9 GiB` | `~4.7 GiB` | `~5.7M` | **`~11.4M`** |
| **84G 定制导出（本仓默认：`C=16×2=32`, `chunk=4096`, `cap=128`, 关 `row-shard-attention`）** | `~74.0–74.8 GiB` | `~8.8–9.6 GiB` | `~10.6M–11.6M` | **`~21.2M–23.2M`** |

> **物理边界结论**：4+4 纯 GPU 显存上限在 **`~21M–23M`**，无法把 32 路 × 1M（32M）同时塞进显存（硬缺 ~4 GiB/卡）；因此**必须配合 1 TiB 主机内存做 NUMA 本地 KV 卸载**兜底多轮工作集，同时在 `:8100` 保留原 `TP8 + DP8`（`108.29M` 纯显存）卡片承接极端长文高并发。

---

## 三、已核验的关键上游 PR 与生产注意事项

| 编号 | 性质 | 对 `tf500` 的影响与应对 |
|---|---|---|
| `hyperflare-inference#661` / `#681` / `#663` | 12-01/02 已合入 `main` | 活跃 Decode 期间自动切小块 Prefill 穿插，SM120 `mixed-c32` `>250ms` 卡顿 **`-74.9%`**；**必须用最新 `main` 编译 `flare`** |
| `hyperflare-inference#628` | 12-01 已合入 `main` | 修复 SM120 + `595.x` 驱动下内存 KV Copy Engine 与图内 Peer Copy 的硬件死锁（门控错峰提交） |
| `hyperflare-inference#665` | 12-02 已合入 `main` | 抗扫描双轮换前缀缓存淘汰（防单次长扫描冲刷热点前缀） |
| `hyperflare-recipes#144` | 12-03 待合入 PR | Overlapped MoE 预留 2 SM 防 CUDA Graph 死锁（导出前核查是否已合入） |
| `hyperflare-inference#530` | Open Issue | `json_schema` / `json_object` 约束下 MTP 降级为 width=1（降速 `~2–3×`），验收时需实测抓取任务 |
| `hyperflare-inference#445` / `#685` | Open Issues | DeepSeek 思考模式下 `tool_choice: "required"` 回退为 `auto`、流式工具参数解析完善中，验收需覆盖 |
| 驱动参数 `EnablePCIERelaxedOrderingMode` | `tf500` 当前为 `0` | 首轮实测可不改；追求满速可在后续重启窗口设 `NVreg_EnablePCIERelaxedOrderingMode=1` |
| 线上 15% 请求传 `temperature=0.0` | 官方包锁死 `1.0` | **本仓 `recipe.py` 已解锁 `temperature ∈ [1e-6, 1.5]`**，客户端 `0.0` 自动钳位到 `1e-6` 等效贪婪解码 |
