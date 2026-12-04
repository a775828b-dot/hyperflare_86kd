# 04 · 双 PEX89144（`x32 平衡 + x32 fabric`）自改 TP8 方案与速度/KV 预估

> **文档状态**：工程设计 & 理论预估（基于已实测 `tf500` V2 4+4 数据、`nvbandwidth`/`nccl-tests` 实测基线，以及 `hyperflare-recipes` + `flashinfer/b12x` 源码逐行审计）  
> **适用目标机**：双路 AMD EPYC Genoa (9004) / Turin (9005) + 24 通道 DDR5（1 TiB）+ **2 × Broadcom PEX89144 PCIe 5.0 Switch（`x32 平衡 + x32 fabric`）** + 8 × SM120 Blackwell GPU（RTX PRO 6000D 84GB 或 RTX PRO 6000 96GB）  
> **适用模型**：`DeepSeek-V4.1-Flash-1017`（MXFP4 专家 + FP4 MLA KV + DSpark 7-draft + Vision）

---

## 一、为什么要做 TP8？以及为什么必须搭配 PCIe 5.0 Switch

在无 PCIe Switch 的双路直通服务器（如现役 `tf500`，双 Xeon 6737P）上，`4+4（2×TP4）` 是避开跨 CPU UPI `SYS` 通信的最优解，但付出了**两份完整模型权重（`~568 GiB`）+ 两份主机 Engram（`~378 GiB`）**的代价，导致每实例纯显存 KV 只有 `9.66M`（双实例合计 `19.31M` 且不共享）。

当目标主机升级为 **双 PEX89144（`x32 平衡 + x32 fabric`）** 拓扑后，底层互联发生质变：

| 对比维度 | 现役无 Switch 直通机（本机实测基线） | 双 PEX89144（`x32 平衡 + x32 fabric`） | 工程影响 |
|---|---|---|---|
| **同组 4 卡 P2P（单向）** | `NODE`（绕 CPU Mesh）：**`41.0–41.6 GB/s`** | `PIX`（Switch 内直通，`<115 ns`）：**`54–58 GB/s`** | 带宽 **`+30% ~ +40%`** |
| **跨组 8 卡 P2P（单向）** | `SYS`（跨双路 UPI）：**`35.4–39.6 GB/s`** | `PXB`（`x32` PCIe 5.0 Fabric）：**`50–55 GB/s`** | 带宽 **`+35% ~ +50%`**，无跳数衰减 |
| **4 卡 NCCL AllReduce** | 大包 `32.1–33.4 GB/s`；32–64 KB **`28.8–32.7 µs`** | 大包 `42–48 GB/s`；32–64 KB **`~16–24 µs`** | 延迟降 ~30–40% |
| **8 卡 NCCL AllReduce** | 默认 `24.4` / `SYS` `28.0 GB/s`；64–256 KB **`43.3–102.5 µs`** | 大包 **`40–46 GB/s`**；64–256 KB **`~22–45 µs`** | 吞吐 **`+45% ~ +88%`**，延迟近砍半 |
| **主机内存带宽** | 16 通道 DDR5（`~614–716 GB/s`） | **24 通道 DDR5**（Genoa `921` / Turin `1,229 GB/s`） | 内存通道 **`+50%`**，利好 Engram 与 KV 卸载 |
| **每 4 卡上行 CPU 带宽** | `4×x16 = x64`（256 GB/s，1:1 无收敛） | `2×x16 = x32`（128 GB/s，2:1 收敛） | 对显存推理 + KV 卸载几乎无负面影响（仅纯 CPU 权重卸载受限） |

> **关键结论**：在无 Switch 机上硬改 TP8 会被每步 ~120 次跨 UPI AllReduce 吃光收益；但在双 PEX89144 + `x32 fabric` 新机上，**TP8 可以同时收获「更快的低并发单流速度 + 3.5×–5× 统一共享纯显存 KV 池 + 省一半主机 Engram 内存」**。

---

## 二、HyperFlare `deepseek41` 自改 TP8 源码审计

直接审计 `hyperflare-recipes/recipes/deepseek41/` 与 `flashinfer/experimental/b12x/` 源码，现状如下：

### 1. 已经原生就绪的底层能力（无需重写）
- **FlashInfer `b12x` PCIe 通信层**：`_collective_tuning.py`、`pcie_hierarchical.py`、`pcie_allreduce.py` 原生已支持 `world_size=8`（并包含 `_tp8_ro_fused_cute.py` 融合路径）。
- **模型主干维度几乎完美整除 8**：
  - `hidden_size = 5120` → `640/卡`（64 对齐）
  - `num_attention_heads = 64` → `8 头/卡`
  - `o_groups = 8` → **每卡刚好 `1` 组**（零 padding，比官方 TP3/TP6 更整齐）
  - `engram` 24 头 → `3 头/卡`（`768` 列，64 对齐）
  - `index_n_heads = 32` → `4 头/卡`
  - `vocab_size = 129280` → `16160/卡`（自动 64 对齐）
- **采样与共享专家**：
  - `vocabulary_sampling.py` 的 Triton 跨 rank 归约已泛型化（`WORLD=self.world`、`RANK_PAD=triton.next_power_of_2(self.world)`）。
  - `shared_experts.w2` 已内置 `should_pack_unpadded_k64(interval_width, device)` 自动兼容 `288` 列。

### 2. 需要放开的配置白名单（改动极小）
当前上游 `hyperflare_recipes/recipes/deepseek41/recipe.py` 仅将以下字段写死为 `(3, 4, 6)`：
1. `RECIPE.ranks`、`RECIPE.plain_ranks`、`RECIPE.speculative_methods["dspark"]`：加入 `8`；
2. `DeepSeek41Parameters.vocabulary_parallel_world_sizes`：由 `(4, 6)` 扩展为 `(4, 6, 8)`；
3. `row_shard_prefill`：TP8 首版先设为 `False`（跑通并完成精度/CUDAGraph 验收后再按需单独验证 `row_shard_prefill_world_sizes=(4, 8)`）。

---

## 三、【核心技术点】MoE 宽度 `2304 / 8 = 288` 与 `288 → 320` 复用 `n64_repack` 黄金方案

### 1. 官方只发 `(3, 4, 6)` 的真正原因
`DeepSeek-V4.1-Flash` 的 `moe_intermediate_size = 2304`：
- `TP3`：`2304 / 3 = 768`（`% 128 == 0`）
- `TP6`：`2304 / 6 = 384`（`% 128 == 0`）
- `TP4`：`2304 / 4 = 576`（`% 128 == 64`，命中 `b12x` 专门实现的 **`w4a8_n64_repacked`** 零浪费快路径）
- **`TP8`：`2304 / 8 = 288`（`% 128 == 32`）**——既不是 128 倍数，也没命中 `% 128 == 64`！

查看 `flashinfer/experimental/b12x/moe/fused_moe/_impl.py:1678`：
- 当 `w4a8_mx` 未命中 `n64_repacked` 且 `n % 128 != 0` 时，`_dynamic_kernel_intermediate_size(288)` 会自动执行 **`align_up(288, 128) = 384`** 零填充，造成 **`+33.3%`** 显存与 MoE 带宽浪费（约 `~11.2 GiB/卡`）。

### 2. 三档改造方案对比（为什么 `288 → 320` 是绝杀）

Blackwell SM120 的 `w4a8_mx`（FP8×FP4）Tensor Core MMA 最小 `K` 步长本身就是 **`64`**（每拍消耗 2 组 `e8m0_k32` scale）：
- 算 `288` 至少需要 **`ceil(288 / 64) = 5` 拍** `k64` MMA；
- 算 `320` 同样是 **`320 / 64 = 5` 拍** `k64` MMA（**已达到硬件 MMA 拍数物理下限**）；
- 而默认补到 `384` 需要 **`6` 拍** `k64` MMA。

| 方案 | 实际执行宽度 | SM120 `k64` MMA 拍数 | 相对纯 288 权重冗余 | MoE 带宽缩减（vs TP4 `576`） | 84G / 96G 纯显存 KV | 开发成本与风险 |
|:---|---:|---:|---:|---:|---:|:---|
| **A. 默认直接跑** | `384` | `6` 拍 | `+33.3%`（`~11.2 GiB/卡`） | `1.50×` | `33–35M` / `47–50M` | 0 算子改动（仅关 CSF 或验 CSF 兼容） |
| **B. `288 → 320` 复用 `n64_repack`（强烈推荐）** | **`320`** | **`5` 拍（物理下限）** | **仅 `+11.1%`（`~3.7 GiB/卡`）** | **`1.80×`** | **`42–44M` / `56–59M`** | **极低：~20 行 Python，0 CUDA 改动** |
| **C. 手写纯 `288`（`n32_repack`）** | `288` | **仍是 `5` 拍** | `0%` | `2.00×` | `46–48M` / `60–63M` | **极高：重写十余处 CuTe DSL / TMA / swizzle** |

### 3. 方案 B（`288 → 320`）实现原理（数学 100% 比特无损）
无需触碰任何 CUDA / CuTe 内核，仅在 `weights.py` 加载路由专家（`load_mxfp4_experts` / `load_mxfp4_csf_experts`）切片为 `local = 288` 时做尾部 `32` 列零填充至 `local_padded = 320`：
1. **`w13`（`gate_proj` 与 `up_proj`）**：各追加 `32` 行全 `0` 权重与最小合法 `e8m0` scale → 激活阶段 `SiLU(0) × 0 = 0`；
2. **`w2`（`down_proj`）**：追加 `32` 列全 `0` 权重 → 对输出隐藏态贡献严格为 `0`；
3. 填充后的逻辑宽度 **`320 % 128 == 64`**，直接精准命中现成且已充分验证的 **`w4a8_n64_repacked`** 快路径（连 CSF 压缩分支 `n64_repack=(local % 128 == 64)` 都天然对齐，可选开或关）。

---

## 四、新机 TP8 逐字节显存、KV 池与速度预估

### 1. 显存与统一 KV 容量核账（`DeepSeek-V4.1-Flash-1017`）

> 换算基准（实查 `deepseek41/pool.py`）：每卡每 token 占 `890 B`（`1 GiB ≈ 1.206M` tokens）；主权重 `~253 GiB`（MXFP4 专家，原生 scale `+15.8 GiB` 共 `~269 GiB`）；运行缓冲 + CUDAGraph（`C=32`）+ CUDA 上下文 + `1 GiB` reserve 合计约 `~6.7 GiB/卡`。

| 配置方案 | 单卡固定占用 | 单卡剩给 KV | **纯 GPU 显存 KV** | **1 TiB 内存 KV 卸载** | **总工作集特点** |
|---|---:|---:|---:|---:|---|
| 现役 `tf500` · **4+4（8×84GB，实测）** | `~75.6 GiB` | `8.06 GiB` | `19.31M`（2×`9.66M` 分隔） | `400 GiB`（2×200G ≈ `~103M` 分隔） | 双份权重 + 双份 Engram，需粘滞路由 |
| 新机 · **TP8 方案 A（`384`，8×84GB）** | `~55.8 GiB` | `~27.8 GiB` | **`33M – 35M` 统一共享** | `550–640 GiB` 单池（`~75–85M`） | 单会话显存 KV **3.5×**，0 重复 |
| 新机 · **TP8 方案 B（`320`，8×84GB）** | `~48.3 GiB` | `~35.3 GiB` | **`42M – 44M` 统一共享** | `550–640 GiB` 单池（`~75–85M`） | 单会话显存 KV **4.4×**，0 重复 |
| 新机 · **TP8 方案 A（`384`，8×96GB）** | `~55.8 GiB` | `~39.8 GiB` | **`47M – 50M` 统一共享** | `550–640 GiB` 单池（`~75–85M`） | 单会话显存 KV **5.0×**，0 重复 |
| 新机 · **TP8 方案 B（`320`，8×96GB）** | `~48.3 GiB` | `~47.3 GiB` | **`56M – 59M` 统一共享** | `550–640 GiB` 单池（`~75–85M`） | 单会话显存 KV **6.0×**，0 重复 |

> **主机内存卸载口径说明**：TP8 省去第 2 份 `188.8 GiB` Engram 表，可在 1 TiB 主机上给 `--prefix-cache-memory` 分配 `550–640 GiB` 单池（仍预留 `150–200 GiB` 系统余量，保持 `Swap = 0`）。因 Helios `MemoryStore` 按 rank 落盘（TP8 8 份 rank 副本约 `7,120 B/tok`，为 TP4 的 2 倍），`550–640 GiB` 单池折算 **`~75–85M` 统一不重复 token**——单会话可覆盖历史窗口比现役 4+4 单半区（`~51M`）大 **50%+**。

### 2. 速度预估对比（锚定现役 `tf500` V2 实测 `10.90 ms/step` 拆解）

> **推导口径**：现役 `tf500` V2 TP4（`8×84GB 6000D`）实测 `batch=1, width=8` 单步耗时 `10.90 ms` ≈ 计算与权重读取 `~7.1 ms` + `~120` 次小包集合通信 `~2.7 ms` + 固定开销 `~1.1 ms`。  
> 迁移至双 PEX89144（`x32 fabric`）跑 TP8 后：8 卡小包集合通信约 `~2.6–3.4 ms`；方案 A（`384`）计算/权重读取降至 `~4.7 ms`（单步 `~8.5–9.3 ms`）；方案 B（`320`）降至 `~4.0–4.3 ms`（单步 `~7.8–8.6 ms`）。若新机装配满血 96GB RTX PRO 6000（更高显存带宽/频率），Decode 速率可在此基础上再上浮约 `+8%–12%`。

| 压测档位（同配 8×84GB 6000D） | 现役 TF500 4+4（**已实测**） | 新机 PEX89144 4+4（**预估**） | 新机 TP8 · 方案 A `384`（**预估**） | 新机 TP8 · 方案 B `320`（**预估**） |
|---|---:|---:|---:|---:|
| **C=1 单流 Decode（8K–16K）** | `468 – 476 tok/s` | `~500 – 535 tok/s` | `~530 – 600 tok/s` | **`~570 – 650 tok/s`** |
| **C=1 长文 Decode（128K–256K）** | `328 – 380 tok/s` | `~355 – 415 tok/s` | `~380 – 500 tok/s` | **`~410 – 540 tok/s`** |
| **C=1 单流冷 Prefill（0 缓存）** | `25K – 28K tok/s` | `~27K – 30K tok/s` | `~42K – 50K tok/s` | **`~45K – 54K tok/s`**（256K 首字 ~5s） |
| **C=8 同步并发总 Decode** | `1,530 – 1,631`（单 `215`） | `~1,700 – 1,850`（单 `~230`） | `~1,700 – 2,000`（单 `~230`） | **`~1,850 – 2,200`**（单 `~245`） |
| **C=32 满并发总 Decode** | `2,788 – 3,152`（单 `102–115`） | **`~3,200 – 3,550`**（单 `~120`） | `~2,800 – 3,300`（单 `~98`） | `~3,100 – 3,550`（单 `~105–112`） |

> **选型结论**：
> - 若业务特征以 **1–8 并发超长上下文为主**（例如实盘 95%+ 活跃时间在 1–2 并发、输入 P90 达 768K），双 PEX89144 上 **TP8 方案 B（`288 → 320`）** 综合体验全面最优；
> - 若业务长期处于 **24–32+ 满并发重混跑**且对“大冷 Prefill 插会话绝对零抖动”有极致要求，则 **新机 4+4（两半物理隔离）** 依然保有抗卡顿与极限并发总吞吐优势。

---

## 五、新机到货后的落地与 A/B 验收清单

1. **BIOS 与内核基线确认**：
   - 关闭 **PCIe ACS**、开启 **Resizable BAR / Above 4G**；
   - AMD EPYC 内存域设为 **`NPS1`**（每颗 CPU 1 个 NUMA 节点）；
   - Linux 内核加 `amd_iommu=on iommu=pt`，NVIDIA 驱动加 `NVreg_EnablePCIERelaxedOrderingMode=1`；
   - 向厂家确认双 PEX89144 间 `x32 fabric`（直连 x16 + `Slot2 ↔ Slot11` 桥接 x16）已启用原生跨 Switch P2P 路由。
2. **硬件通信门禁（导出前必跑）**：
   - `nvidia-smi topo -m`：同组 4 卡为 **`PIX`**，跨组 8 卡为 **`PXB`**（不退化到 `SYS`）；
   - `nvbandwidth` 单向 P2P：同组 `>= 52 GB/s`，跨组 `>= 48 GB/s`；
   - `nccl-tests` 8 卡 `all_reduce_perf`：大包 `busbw >= 40 GB/s`，64 KB 延迟 `< 30 µs`。
3. **同机 A/B 实测上线**：
   - 先用本仓现成的 `4+4` 流程导出并跑一轮基准测速；
   - 随后打上 **TP8 方案 B（`288 → 320` 零填充复用 `n64_repack`）** 补丁导出 TP8 核心，对比 `HYPERFLARE_DISABLE_FUSED_MHC_ONESHOT=0/1`（真 Switch + `iommu=pt` 下可实测 `oneshot` 与 `twoshot_pairwise` 谁更快）；
   - 完成 Vision / 精度 / 抗卡顿 / 内存卸载 / `dsh` E2E 五维验收后择优正式上线。
