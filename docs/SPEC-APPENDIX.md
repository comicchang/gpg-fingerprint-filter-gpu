# GPG Fingerprint Filter GPU 其他常青约束与来源台账

> **版本**：`v1.0` ｜ **最后更新**：`2026-12-04 11:27` ｜ 配套：`docs/GOLDEN-RULES.md`

## 1. 协作、沟通与交付偏好

- 用户以中文下达需求；允许直接修复、补文档和测试，不要只停在建议。`[H] 2026-11-30 [omp:01a22cf7]`
- 用户明确停止 Slang/手动优劣比较与 5.2× 归因；不再把“谁更好”作为推进前置。`[H] 2026-12-04 11:46 [omp:01a23c4a]`
- 用户要求“全修”时，优先把算法/性能文档、CLI 示例和基准数据一起收口，而不是只改一个文件。`[H] 2026-11-30 [omp:01a22cf7]`；`2026-11-29 [omp:01a224fc]`

## 2. 环境、多端与数据隔离口径

- 本机主环境：macOS arm64（M4 Pro），Vulkan 经 MoltenVK；这是本地 A/B 环境，不是 native AMD/NVIDIA 结论。`[E]`
- 目标硬件：用户近期可用 RTX 3080 一代，也要兼顾 RTX 5090。`[H] 2026-12-02 [agy:84f74ffe]`
- 跨平台目标：macOS / Windows / Linux；Windows 需 `.dll` + MSVC/vcpkg + `_WIN32`。`[H] 2026-11-29 [omp:01a224fc]`
- Colab/GCP：Colab 用于性能实验；GCP 用于另一条翻墙基础设施线。不要把 GCP/翻墙配置写进本项目规格。`[H] 2026-11-30 [omp:01a222f3]`；`2026-12-01 [omp:01a23030]`

## 3. 待裁决 / 开放项

> 以下不是用户已批准的需求；不得把它们写成 `[H]` 硬规则。

- **PQC / ML-KEM / ML-DSA**：工程侧提出的研究/适配方向，用户尚未明确要求；SHA-256 多块与 P0/P1/P2 计划不得冒充用户目标。
- **Slang 生产后端**：实验分支/可行性研究；允许新增后端但不强制全量重写。按既定方向继续推进，不再以优劣比较作为前置。
- **native AMD/NVIDIA Vulkan 验证**：本地只有 MoltenVK；subgroup 默认关闭与 native 测试计划是工程安全决策，不是用户红线。
- **P1.5/P3 计划**：P1.5（外部 SPIR-V manifest/Slang provider）与 P3（4-way ILP）仍是工程提案；未见用户明确要求。

## 4. 来源覆盖台账（可审计）

| Agent | 数据源 | 覆盖会话数 | 时间跨度 | 状态 |
|---|---|---:|---|---|
| OMP | `~/.omp/agent/sessions/` + magpie session index | 7 | 2026-11-27 至 2026-12-04 | 已扫 |
| Antigravity / agy | `~/.gemini/antigravity*/` + magpie session index | 1 项目会话（另 1 个系统性能会话无项目用户输入） | 2026-11-26 至 2026-12-02 | 已扫 |
| OpenCode | `~/.local/share/opencode/opencode.db` | 0 命中 | — | 已探测；无项目会话 |
| Alma | `~/Library/Application Support/alma/chat_threads.db` | 0 命中 | — | 已探测；无项目会话 |
| DSH | `~/.dsh/sessions` | 0 命中 | — | 已探测；无项目会话 |
| Claude Code | `~/.claude/projects` | 不可用 | — | 根目录不存在，未覆盖 |
| Codex | `~/.codex/sessions` | 不可用 | — | 根目录不存在，未覆盖 |

已纳入来源（按会话）：

| 会话 | 日期 | 用途 |
|---|---|---|
| `agy:84f74ffe` | 2026-11-26 → 12-02 | 初始性能/代码/文档审查；3080/5090、字符串匹配、数学方法 |
| `omp:01a21a10` | 2026-11-27 | 接手 AGY；补充 GPG 算法 |
| `omp:01a224fc` | 2026-11-29 | 跨平台、架构解耦、稳定性、文档/打包、完整验证 |
| `omp:01a22cf7` | 2026-11-30 → 12-01 | Colab 性能测量；文档“全修” |
| `omp:01a23030` | 2026-12-01 → 12-02 | Colab/GCP 实验；性能测量 |
| `omp:01a2370c` | 2026-12-02 → 12-03 | 接手 AGY 未完成项 |
| `omp:01a222f3` | 2026-11-29 → 12-03 | GCP/Colab 资源线；仅取与本项目相关的实验目标 |
| `omp:01a23c4a` | 2026-12-03 → 12-04 | Slang 调研、unroll 合并、Slang 分支、最终口径 |

未纳入：GCP/翻墙设施配置、系统卡顿排查、其他仓库任务；这些属于其他工作线，不作为本项目规格。
