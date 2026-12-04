# 02 · 4+4 双实例 NUMA 本地内存 KV 卸载方案（借鉴 XTier NVMe 方案）

> 参考基线：XTier 硬盘 KV 卸载定稿方案（v2.1：重启清零、零上游侵入/周更便捷、热条目保护、严格 `mem_guard` 内存护栏、四项验收门禁）
> 实现基础：HyperFlare 原生 Rust `flare-selene` 分层前缀缓存（`--prefix-cache-memory` + `--lossless-kv-compression gpu`）

---

## 一、核心设计原则（对齐 XTier 工程红线）

1. **零上游源码补丁，周更无阻塞**：不修改 `NVIDIA/hyperflare-inference` 与 `local-inference-lab/hyperflare-recipes`；全部定制通过外部 Recipe 仓（`hyperflare_86kd/recipe.py`）和标准启动参数（`hyperflare_86kd/ram_offload.py`）完成。
2. **重启清零，无跨重启脏状态**：仅启用纯内存 `MemoryStore`（`--prefix-cache-memory`），不落盘持久化，进程退出自动清零，避免崩溃恢复与缓存指纹错配风险；配合 `flock` 防多实例重入。
3. **双路 NUMA 物理隔离（0 跨 UPI 读内存）**：
   - **实例 A（`:30001`）**：`numactl --cpunodebind=0 --membind=0` + `GPU 0,1,2,3`（独享 Socket 0 的 512 GiB DDR5）
   - **实例 B（`:30002`）**：`numactl --cpunodebind=1 --membind=1` + `GPU 4,5,6,7`（独享 Socket 1 的 512 GiB DDR5）
   - 每条恢复请求直接从本槽 DDR5 经本槽 PCIe Gen5 x16 进本槽 4 张 GPU，**零跨 CPU UPI 内存访问**。
4. **严格每槽 `mem_guard` 内存护栏**：启动脚本启动前调用 `hyperflare_86kd.ram_offload` 强制校验每 Socket 剩余内存，低于安全红线（`64 GiB/Socket`）直接拒绝启动，绝不触发 Swap 或 OOM Killer。

---

## 二、每 Socket 内存精确预算表（`tf500` 双路共 `1,024 GiB` DDR5）

| 占用项（单 Socket / 单个 TP4 实例） | Engram 放 RAM（默认推荐） | Engram 放 Disk（极限大缓存模式） | 说明 |
|---|---:|---:|---|
| 物理可用内存（单 Socket） | `512.0 GiB` | `512.0 GiB` | 双路 Xeon 6737P 各半 |
| Engram 词表驻留 | `188.8 GiB` | `4.0 GiB`（行缓存） | `ram` 模式零盘 I/O 最快 |
| **`--prefix-cache-memory` 内存 KV 池** | **`200.0 GiB`** | **`360.0 GiB`** | 独立 NUMA 本地 `MemoryStore` |
| Rust 进程 + 锁页 Staging + OS 缓冲 | `28.0 GiB` | `28.0 GiB` | 计入 `mem_guard` 保守预算 |
| **合计规划占用** | **`416.8 GiB`** | **`392.0 GiB`** | — |
| **单 Socket 预留安全余量（`mem_guard ≥ 64 GiB`）** | **`95.2 GiB` ✅** | **`120.0 GiB` ✅** | 双路总计留出 `190+ GiB` |
| **等效可恢复热前缀 KV 容量（双实例合计）** | 未压缩 **`~120M`**<br>开 `gpu` rANS 压缩 **`~150M+`** | 未压缩 **`~217M`**<br>开 `gpu` rANS 压缩 **`~270M+`** | 保守按 4 卡各自存页算；GPU 编解码工作区仅占 `32 MiB/卡` |

---

## 三、并发高压下的 4 项防护措施

1. **Copy Engine 防死锁门控（`PR #628`）**：必须使用最新 `main` 编译的 `/data/hyperflare/bin/flare`，确保模型执行含 `Peer Copy` 的 Prefill 图时自动门控错峰提交卸载/恢复 DMA，杜绝 SM120 + `595.x` 驱动死锁。
2. **抗扫描淘汰保护（`PR #665`，对应 XTier CLOCK 热条目续命）**：防止偶发单次超长冷文档冲掉高频多轮 Agent 的热点前缀。
3. **前缀粘滞 + 过载防倾斜（`tf500_dual_proxy.py`）**：`:8000` 代理对双实例维持 `dp_size=2` 的前缀粘滞 LRU（默认单边 `max_inflight=16`、`max_skew=4`），避免长会话扎堆打爆单边 `11M` GPU 池造成乒乓抖动。
4. **物理死边界明示**：正在 Decode 中的活跃请求不会换出到内存；当单实例瞬时在飞总长度接近 `~10.6–11.6M`（双实例 `~21–23M`）时，新到达请求自动排队，不会 OOM。若需 64 并发同时在飞 `512K–1M`，一键切回 `:8100` 原 `ds41-86kd`（`TP8 + DP8` `108M` 纯显存）卡片。

---

## 四、验收门禁（复用 XTier 端到端标准）

由 `bench/verify_4x2_gates.py` 执行：
1. **正确性与精度回归**：`temperature=0.0` 贪婪一致性、Vision 多模态图文请求、Tool Calling 与结构化输出（记录 `#530` JSON Schema 实测速率）；
2. **插会话抗卡顿门禁（核心痛点）**：在持续活跃 Decode 流运行期间插入 32K/128K 冷 Prefill 会话，记录老会话 ITL P50/P95/P99 与 `>250ms` 卡顿次数，对比 `xtier_86kd` 基线；
3. **超 GPU 池内存 KV 卸载读回门禁**：并发多轮总工作集拉到 `> 25M`（超过 `~22M` 双实例 GPU KV 池）轮流切换，验证切回请求命中 RAM 恢复、TTFT 显著低于冷 Prefill、且无 Copy Engine 死锁/显存泄漏；
4. **双路 `mem_guard` 与零 Swap 检查**：压测全程验证 `SwapUsed == 0`、两颗 Socket 剩余内存均高于安全红线、每卡显存无缓慢爬升。
