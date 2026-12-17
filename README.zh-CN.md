<p align="center">
  <img src="docs/assets/gpg-fingerprint-filter-gpu-banner.png" alt="gpg-fingerprint-filter-gpu — 面向 OpenPGP v4/v5/v6 与 OpenSSH 的寄存器驻留 GPU 靓号指纹生成器" width="900">
</p>

<h1 align="center">gpg-fingerprint-filter-gpu</h1>

<p align="center">
  <strong>面向 OpenPGP（v4 / LibrePGP v5 / RFC 9580 v6）与 OpenSSH 密钥/证书的单核寄存器驻留 GPU 靓号指纹生成器 —— 零中间显存读写，覆盖 CUDA、Vulkan、Metal 与 ARMv8-SHA2 CPU。</strong>
</p>

<p align="center">
  <a href="https://github.com/comicchang/gpg-fingerprint-filter-gpu/actions/workflows/fast-ci.yml"><img src="https://github.com/comicchang/gpg-fingerprint-filter-gpu/actions/workflows/fast-ci.yml/badge.svg" alt="Fast CI"></a>
  <a href="https://github.com/comicchang/gpg-fingerprint-filter-gpu/actions/workflows/repo-hygiene.yml"><img src="https://github.com/comicchang/gpg-fingerprint-filter-gpu/actions/workflows/repo-hygiene.yml/badge.svg" alt="Repo Hygiene"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg" alt="C++17">
  <img src="https://img.shields.io/badge/Backends-CUDA%20%7C%20Vulkan%20%7C%20Metal%20%7C%20CPU-34d399.svg" alt="Backends">
</p>

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<p align="center">
  <a href="#核心特性">核心特性</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#实测性能与跨硬件估算">实测性能</a> ·
  <a href="#支持算法族">支持算法</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#仓库结构">仓库结构</a> ·
  <a href="#文档导航">文档导航</a> ·
  <a href="#许可证与安全声明">许可与安全</a>
</p>

---

## 核心特性

传统靓号密钥生成器要么在 CPU 上反复序列化数据包，要么在显存中来回搬运海量中间摘要。`gpg-fingerprint-filter-gpu` 在运行时将你的模式 DSL 直接 JIT 编译为**单个全寄存器驻留 GPU 内核**：

- **零中间显存（VRAM）流量**：候选哈希全程留在 GPU 寄存器中，仅命中时间戳通过每槽 260 字节的原子环形缓冲区回传主机。
- **全轮代数化简与早退剪枝**：80 轮 GF(2) Chunk 0 线性消息扩展 + Rounds 0–5 常量折叠、SHA-1 第 75 轮（`h4`）早退、SHA-256 Block 0 预计算 + 第 60 轮（`h7`）早退，以及多子句尾部守卫的精确逻辑 subsumption 剪枝。
- **微架构自适应 CUDA 代码生成**：在 `sm_70+` 上自动启用 4-way ILP Chunk 0 + 全 4-way ILP Chunk 1 仅保留 `h4` 冷路径重算（`regs=40, lmem=0`，Ada SM 100% 满占）；在 Volta 之前架构（`sm_50..sm_62`，如 GTX 1080 Ti）自动切换 2-way ILP + 平衡加法树（`regs=39, lmem=0, occ=6`）并按占用率整波对齐启动网格（`2 × sm_count × occ_blocks`）。
- **单核心多后端解耦架构**：纯 C++17 核心（`src/core/`，零 GPU SDK 头文件依赖）通过热加载插件 ABI v1（`dlopen` / `LoadLibraryA`）或静态编译模式（`-DGPG_STATIC_BACKENDS=ON`）统一驱动 CUDA、Apple Metal、Vulkan 与 ARMv8-SHA2 CPU。
- **主机二次校验与排他落盘**：每个 GPU 命中结果都会先在 CPU 上重算复核，再以 `0600` 权限（`O_EXCL` / `CREATE_NEW`）排他写入私钥文件，全程零联网、零遥测。

---

## 系统架构

<p align="center">
  <img src="docs/assets/architecture-overview.svg" alt="gpg-fingerprint-filter-gpu 系统架构图" width="100%">
</p>

CPU 后端即“可执行真源规格”：各后端目录（`src/backends/`）仅负责内核编译与双槽异步派发，而密钥生成、OpenPGP/OpenSSH 数据包序列化、模式 AST 编译与命中复核全部收口于共享的 `src/core/` 模块。

---

## 实测性能与跨硬件估算

<p align="center">
  <img src="docs/assets/benchmarks-and-profile.svg" alt="NVIDIA L4 与双卡 GTX 1080 Ti CUDA 实测性能演进" width="100%">
</p>

> **口径说明**：**`★`** = 本仓真机实测值（多次重复取中位数，方法见 [`bench/README.md`](bench/README.md)）；**`~`** = 基于实测锚点按架构算力换算的估算值，换算口径与误差范围均在表下注明。

### 核心实测亮点与历史演进（对比旧版两阶段引擎 `740efd8`）

| 硬件 / 里程碑 | 实测结果（`★`） | 说明 |
|---|---|---|
| **Tesla T4（`sm_75`）— 融合内核 vs 旧版** | `ed25519`: `3.55 → 6.80–6.85 GH/s`（**1.92×**）· `cv25519`: `1.49 → 3.40–3.64 GH/s`（**2.44×**） | 彻底消除 ~40 GB 中间显存占用（每槽仅 `260 B`）；单核 `fast_25519` 密钥生成提速 **~300×**（`~120k–142k keys/s`） |
| **NVIDIA L4（`sm_89`，72W TDP）** | `nistp384`: 单卡 **`7.83 GH/s`** / 双卡 **`15.44 GH/s`**（较基线 **`+10.05%`**） | 全 4-way ILP + `h4` 冷路径重算（`regs=40, lmem=0, occ=6`，Ada SM 100% 满占） |
| **双 GTX 1080 Ti（`sm_61`，Pascal）** | `nistp384`: 默频 **`10.76 GH/s`** / 热态调优 **`11.49 GH/s`** @ 83–84°C *（单卡不降频 **`6.65 GH/s`** @ 1835 MHz）* | 自动 Volta 之前 2-way ILP + 平衡加法树（`regs=39, lmem=0, occ=6, grid=336`，IPC `+1.76%`）；显存 `-2000` + 核心 `+100 MHz` + 100% 风扇 |
| **Apple M4 Pro（16C GPU / 12C CPU，插电）** | Metal: `ed25519` **`4.54 GH/s`**、`nistp384` **`2.23 GH/s`**、`ed25519-v6` **`1.49 GH/s`**、`ed448` **`836 MH/s`** | Metal `extr`+`mul64` 双管线 + Carry-Forward `Maj`：`ed25519-v6` **`+10.4%`**（内核 `1.55 GH/s`），`ed448` **`+5.8%`**（内核 `862 MH/s`）；12C ARMv8-SHA2 CPU `ed25519-v6` **`460.2 MH/s`** |

### 全算法实测矩阵（Tesla T4 CUDA vs Apple M4 Pro）

| 算法（`-a`） | 格式与每时间戳块数 | 单核 CPU 生成耗时（M4 Pro） | Tesla T4 CUDA（`★`） | M4 Pro Metal（`★`） | M4 Pro Vulkan（`★`） | M4 Pro 12T CPU（`★`） |
|---|---|---:|---:|---:|---:|---:|
| `ed25519` | v4 · 1×SHA-1 | `8.4 µs` | **6.51–6.85 GH/s** | **4.54 GH/s** *(内核 4.70)* | **4.47 GH/s** | 92–101 MH/s |
| `cv25519`（`x25519`） | v4 · 2×SHA-1 | `7.0 µs` | **3.40–3.64 GH/s** | **2.32 GH/s** | — | 62.6 MH/s |
| `nistp256` / `nistp384`（`+ecdh`） | v4 · 2×SHA-1 | `5.3 / 9.8 ms` | **3.37–3.93 GH/s** | **2.23 GH/s** *(内核 2.32)* | **1.58 GH/s** | 46.0 MH/s |
| `nistp521` / `brainpool512`（`+ecdh`） | v4 · 3×SHA-1 | `19.7 ms` | **2.30–2.68 GH/s** | **1.44 GH/s** | **0.85 GH/s** | 41.2 MH/s |
| `rsa2048` / `rsa3072` / `rsa4096` | v4 · 5 / 7 / 9×SHA-1 | `40 / 306 / 384 ms` | **0.85 / 0.50 / 0.11 GH/s** | **0.84 / 0.56 / 0.32 GH/s** | — | 23.5 / — / 5.5 MH/s |
| `ed448` / `cv448` | v5 · 2×SHA-256 | `3.8 / 5.2 ms` | **1.31–1.49 GH/s** | **836.1 MH/s** *(内核 862)* | **740.5 MH/s** | **218.4 MH/s** *(ARMv8-SHA2)* |
| `ed25519-v6` / `x25519-v6` | v6 · 1×SHA-256 | `8.4 / 7.0 µs` | **2.30 GH/s** | **1.49 GH/s** *(内核 1.55)* | **1.33 GH/s** | **460.2 MH/s** *(ARMv8-SHA2)* |
| `ssh-rsa` / `ssh-ed25519` / `ssh-cert` | OpenSSH SHA-256 | — | GPU（`ssh-rsa`） | **337.0 MH/s**（`ssh-rsa`） | — | **1.18 MH/s**（`ed25519`）· **~15.5 MH/s**（`cert`） |

### 跨硬件吞吐与靓号期望耗时（CUDA 与 Apple Silicon）

#### CUDA（NVIDIA 显卡）— 锚定实测 T4 / GTX 1080 Ti / L4

| 显卡型号 | 架构与 SM 数 | `ed25519`（1×SHA-1） | `nistp384`（2×SHA-1） | `ed25519 x{12}`（44b） | `nistp384 x{14}\|..`（50.4b） | `ed25519 x{16}`（60b） |
|---|---|---:|---:|---:|---:|---:|
| **Tesla T4**（`★`） | `sm_75` · 40 SM | **6.51–6.85 GH/s** ★ | **3.93 GH/s** ★ | 43 分钟 | 4.4 天 | 5.4 年 |
| **GTX 1080 Ti（单卡）**（`★`） | `sm_61` · 28 SM | ~9.4 GH/s | **5.38 GH/s** ★ | ~31 分钟 | **3.2 天** | ~3.9 年 |
| **双 GTX 1080 Ti**（`★`） | `sm_61` · 56 SM | ~18.8 GH/s | **10.76 GH/s** ★ *(调优 11.49)* | ~16 分钟 | **1.6 天** *(调优 1.5 天)* | ~1.9 年 |
| **NVIDIA L4（单卡）**（`★`） | `sm_89` · 58 SM | ~13.7 GH/s | **7.83 GH/s** ★ | ~21 分钟 | **2.2 天** | ~2.7 年 |
| **双 NVIDIA L4**（`★`） | `sm_89` · 116 SM | ~27.0 GH/s | **15.44 GH/s** ★ | ~11 分钟 | **1.1 天** | ~1.4 年 |
| RTX 3060 *(估算)* | `sm_86` · 28 SM | ~5.9 GH/s | ~3.4 GH/s | ~49 分钟 | ~5.1 天 | ~6.1 年 |
| RTX 4060 *(估算)* | `sm_89` · 24 SM | ~7.0 GH/s | ~4.0 GH/s | ~42 分钟 | ~4.3 天 | ~5.2 年 |
| RTX 3080 *(估算)* | `sm_86` · 68 SM | ~13.9 GH/s | ~7.9 GH/s | ~21 分钟 | ~2.2 天 | ~2.6 年 |
| RTX 4070 *(估算)* | `sm_89` · 46 SM | ~13.6 GH/s | ~7.8 GH/s | ~22 分钟 | ~2.2 天 | ~2.7 年 |
| A100 80GB *(估算)* | `sm_80` · 108 SM | ~18.2 GH/s | ~10.4 GH/s | ~16 分钟 | ~1.7 天 | ~2.0 年 |
| RTX 4080 *(估算)* | `sm_89` · 76 SM | ~22.8 GH/s | ~13.0 GH/s | ~13 分钟 | ~1.3 天 | ~1.6 年 |
| RTX 4090 *(估算)* | `sm_89` · 128 SM | ~38.5 GH/s | ~22.0 GH/s | ~8 分钟 | ~19.0 小时 | ~347 天 |
| RTX 5090 *(估算)* | `sm_120` · 170 SM | ~88.0 GH/s | ~50.3 GH/s | ~3 分钟 | ~8.3 小时 | ~152 天 |

<sub>CUDA 估算以实测 `sm_89` L4（`58 SM × ~1.98 GHz`、`dc5ae7a` 4-way ILP 实测 `7.83 GH/s` `nistp384`）为锚点，按 `SM × Boost 频率 × 每 SM INT32 宽度` 换算（误差 `±25–35%`，受功耗墙、稳态频率及 Blackwell `2× INT32/SM` 双发效率影响）；`ed25519` 相对 `nistp384` 按 `~1.75×` 换算（T4 实测 `1.73×`，M4 Pro 实测 `1.82×`）。</sub>

#### Metal（Apple Silicon M 系列）— 锚定实测 Apple M4 Pro（16 核 GPU）

| Apple Silicon 芯片 | GPU 核心 | `ed25519`（1×SHA-1） | `nistp384`（2×SHA-1） | `ed25519 x{10}`（36b） | `ed25519 x{12}`（44b） | `ed25519 x{14}`（52b） | `ed25519 x{16}`（60b） |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 *(估算)* | 8C | ~1.36 GH/s | ~0.67 GH/s | ~50 秒 | ~3.6 小时 | ~38.3 天 | ~26.8 年 |
| M1 Pro *(估算)* | 16C | ~2.72 GH/s | ~1.33 GH/s | ~25 秒 | ~1.8 小时 | ~19.1 天 | ~13.4 年 |
| M4 *(估算)* | 10C | ~2.84 GH/s | ~1.39 GH/s | ~24 秒 | ~1.7 小时 | ~18.4 天 | ~12.9 年 |
| M2 Pro *(估算)* | 19C | ~3.50 GH/s | ~1.71 GH/s | ~20 秒 | ~1.4 小时 | ~14.9 天 | ~10.5 年 |
| M3 Pro *(估算)* | 18C | ~3.86 GH/s | ~1.89 GH/s | ~18 秒 | ~1.3 小时 | ~13.5 天 | ~9.5 年 |
| **M4 Pro**（`★`） | **16C** | **4.54 GH/s** ★ | **2.22 GH/s** ★ | **15 秒** | **1.1 小时** | **11.5 天** | **8.0 年** |
| M5 Pro *(估算)* | 20C | ~6.54 GH/s | ~3.20 GH/s | ~11 秒 | ~45 分钟 | ~8.0 天 | ~5.6 年 |
| M4 Max *(估算)* | 40C | ~11.35 GH/s | ~5.55 GH/s | ~6 秒 | ~26 分钟 | ~4.6 天 | ~3.2 年 |

<sub>Apple Silicon 估算以插电实测最新版 80 轮 GF(2) + `t^1` 内核下的 Apple M4 Pro 16C（`ed25519` **`★ 4.54 GH/s`**、`nistp384` **`★ 2.22 GH/s`**）为锚点，结合 3DMark / Geekbench 6 Compute 比值中位数与同代 GPU 核心数换算（误差 `±20%`，受机身散热余量影响）。</sub>

#### 模式难度与期望耗时速查

| 匹配模式 | 难度（`E[H]`） | 实务体感 |
|---|---:|---|
| `x{8}`（末尾 8 位连号） | `28.0 bits`（`2.68×10⁸`） | 任意 GPU 秒出（M4 Pro Metal 17.8 秒跑完 22 算法全集） |
| `x{10}`（末尾 10 位连号） | `36.0 bits`（`6.87×10¹⁰`） | 现代 GPU 数秒至 1 分钟级 |
| `x{12}`（末尾 12 位连号） | `44.0 bits`（`1.76×10¹³`） | 桌面 GPU / Apple Silicon 数分钟至 ~2 小时 |
| `x{14}\|x{14}.\|x{14}..`（后 16 位含 14 连号） | `50.4 bits`（`1.50×10¹⁵`） | 比固定末尾 `x{14}` 快 `~3×`（双 L4 / 双 1080 Ti 约 1–2 天） |
| `x{14}`（末尾 14 位连号） | `52.0 bits`（`4.50×10¹⁵`） | 视显卡档位需数天至数周 |
| `x{16}`（末尾 16 位连号） | `60.0 bits`（`1.15×10¹⁸`） | 旗舰卡数月级（比指定固定 16 字符快 `16×`） |
| 固定 16 位字面量（如 `deadbeefdeadbeef`） | `64.0 bits`（`1.84×10¹⁹`） | 旗舰卡亦需数年（`--dry-run` 超过 64 bits 会自动提示） |

<sub>上表耗时均为**期望（均值）耗时**（`E[H] / 速率`）；50% 概率命中的中位耗时为 `0.693 × 均值`。每增加 `K` 条互斥 OR 子句，期望耗时线性除以 `K`。</sub>

---

## 支持算法族

| 数据包 / 密钥格式 | 指纹类型 | 支持算法（`-a`） | 每时间戳哈希块数 |
|---|---|---|---|
| **OpenPGP v4**（RFC 4880） | 40 位十六进制 SHA-1 | `ed25519`、`cv25519`、`nistp256/384/521`（`+ecdh`）、`brainpool256/384/512`（`+ecdh`）、`secp256k1`、`rsa2048/3072/4096` | `1`–`3`（ECC）· `5`–`9`（RSA） |
| **LibrePGP v5**（GnuPG 2.5+） | 64 位十六进制 SHA-256 | `ed448`（主钥）、`cv448` / `x448`（子钥，支持 `--primary-key` 绑定） | `2` × SHA-256 |
| **OpenPGP v6**（RFC 9580） | 64 位十六进制 SHA-256 | `ed25519-v6`（主钥）、`x25519-v6`（子钥，支持 `--primary-key` 绑定） | `1` × SHA-256 |
| **OpenSSH 密钥与证书** | `SHA256:<43 字符 Base64>` | `ssh-ed25519`、`ssh-nistp256/384/521`、`ssh-rsa`（`2048/3072/4096`）、`ssh-cert`、`ssh-rsa-cert` | `1`–`9` × SHA-256 |

> **提示**：使用 OpenPGP 时建议显式传入 `-a ed25519`、`-a cv25519` 或 `-a nistp384`。历史默认 `-a rsa`（`rsa2048`）在主机端生成密钥开销大，且每个时间戳需哈希 5 个 SHA-1 块（而非 1–2 个）。

### 模式 DSL 示例

```bash
./build/gpg-fingerprint-filter-gpu -a ed25519 "deadbeef" ./out
./build/gpg-fingerprint-filter-gpu -a nistp384 "^cafe*beef$" ./out
./build/gpg-fingerprint-filter-gpu -a nistp384 "x{14}|x{14}.|x{14}.." ./out
./build/gpg-fingerprint-filter-gpu -a ed25519 "x{10}|(xy){5}|@asc(9)" ./out
./build/gpg-fingerprint-filter-gpu -a ssh-rsa "^Cafe*8$" ./ssh-out
```

对 OpenPGP 十六进制指纹，每增加 1 位固定字符难度提高 16×；反向引用如 `x{10}` 可匹配任意 10 位连续相同字符（`0000000000`..`ffffffffff`），比固定 10 位字面量快 16×。对 OpenSSH Base64 指纹，每位固定字符难度提高 64×（第 43 位末字符为 16×）。

---

## 快速开始

仅需 C++17 编译器与 `libgcrypt` 即可完全离线构建并完成全部自检（配置阶段会自动探测本机可用 GPU 后端）：

```bash
# 1. 配置与编译
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# 2. 运行确定性离线测试与仓库卫生门禁（无需任何 GPU）
ctest --test-dir build --output-on-failure
python3 tests/repo_hygiene_check.py

# 3. 查看本机可用后端与全部算法列表
./build/gpg-fingerprint-filter-gpu --device-info
./build/gpg-fingerprint-filter-gpu --list-algorithms

# 4. 仅估算模式难度（不启动搜索）
./build/gpg-fingerprint-filter-gpu --dry-run -a nistp384 "x{14}|x{14}.|x{14}.."

# 5. 搜索 OpenPGP 靓号密钥或 OpenSSH 密钥/证书
./build/gpg-fingerprint-filter-gpu -a ed25519 "deadbeef" ./out
./build/gpg-fingerprint-filter-gpu -a nistp384 -b 2019-12-31 -t 5y "deadbeef" ./out
./build/gpg-fingerprint-filter-gpu -a ssh-ed25519 "^SSH" ./ssh-out
./build/gpg-fingerprint-filter-gpu -a ssh-rsa-cert --ssh-principals alice,ops "^Cert" ./ssh-out
```

纯 CPU 构建（无需安装任何 GPU SDK）：

```bash
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_CUDA=OFF -DENABLE_METAL=OFF -DENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

### 计算后端支持矩阵

| 后端 | 编译依赖 | 运行时参数 | 验证状态 |
|---|---|---|---|
| **CPU** | C++17、`libgcrypt` | `--backend cpu` | 可执行参考实现（ARM64 / Apple Silicon 自动启用 ARMv8-SHA2 硬件指令） |
| **CUDA** | CUDA Toolkit（`libcuda`、`libnvrtc`） | `--backend cuda` | 已在 NVIDIA L4（`sm_89`）、Tesla T4（`sm_75`）、GTX 1080 Ti（`sm_61`）实测 |
| **Metal** | macOS + Metal Framework | `--backend metal` | 已在 Apple Silicon（M4 Pro）实测 |
| **Vulkan** | Vulkan Loader + Headers（`shaderc` 或 `glslangValidator`） | `--backend vulkan` | 已通过 MoltenVK 验证；Linux CI 强制校验全部 SPIR-V 输出 |

---

## 仓库结构

| 目录 | 职责 |
|---|---|
| [`src/core/`](src/core/) | 纯 C++17 密钥生成、OpenPGP v4/v5/v6 与 OpenSSH 序列化、GF(2) 预计算、模式 DSL AST 及 CUDA/MSL/GLSL/Slang 内核生成器 |
| [`src/backends/`](src/backends/) | 共享 `gpu_runner` 契约、Plugin ABI v1 与 CUDA / Metal / Vulkan / CPU 执行后端 |
| [`tests/`](tests/) | 离线单元测试（[`test_all.cpp`](tests/test_all.cpp)）、脱敏/二进制白名单/断链门禁（[`repo_hygiene_check.py`](tests/repo_hygiene_check.py)）与 Mock Vulkan 头文件 |
| [`docs/`](docs/) | 使用/构建/导入/架构指南与视觉素材（[`docs/assets/`](docs/assets/)） |
| [`bench/`](bench/) | 可复现基准测试脚手架（[`bench.py`](bench/bench.py)）与 CUDA block/grid 扫描脚本（[`block_sweep.py`](bench/block_sweep.py)） |
| [`scripts/`](scripts/) | NIST P-384 密钥校验与导入助手（[`import_nistp384_key.sh`](scripts/import_nistp384_key.sh)）及批量处理脚本 |
| [`.github/`](.github/) | Fast CI、Repo Hygiene、跨平台构建工作流、Issue/PR 模板与 [`CODEOWNERS`](.github/CODEOWNERS) |

---

## 文档导航

- [构建与安装指南](docs/build-and-install.md)（English）— Linux / macOS / Windows (MSYS2)、动态插件与静态构建
- [CLI 与模式 DSL 手册](docs/usage-and-dsl.md)（English）— 反向引用、字符类、锚点、`--dry-run` 与 CUDA 调优环境变量
- [OpenPGP 密钥导入与子钥绑定](docs/gpg-import-guide.md)（English）— v4/v5/v6 在 GnuPG/Sequoia 下的导入、口令与 UID 清理
- [SSH 公钥与 OpenSSH 证书靓号指南](docs/ssh-vanity-guide.md)（English）— Base64 模式、RSA 指数步进与 `*-cert-v01@openssh.com`
- [架构与内核设计详解](docs/architecture.md)（English）— 寄存器驻留管线、GF(2) 调度、早退守卫与插件 ABI
- [基准测试说明](bench/README.md)（English）— 吞吐复现与块大小扫描方法
- [路线图 (Roadmap)](ROADMAP.md) · [变更日志 (Changelog)](CHANGELOG.md) · [贡献指南](CONTRIBUTING.md) · [行为准则](CODE_OF_CONDUCT.md)

---

## 许可证与安全声明

- **开源许可**：采用 [MIT License](LICENSE) 发布。上游致谢与动态链接 `libgcrypt`（LGPL-2.1-or-later）的合规说明见 [NOTICE](NOTICE)。
- **私钥安全与免责说明**：命中密钥以排他方式（`0600` / `O_EXCL` / `CREATE_NEW`）写入**未加密**私钥文件（`s2k = 0`）以便本地导入。导入 GnuPG 后请立即设置强口令、添加真实 User ID 并删除 `NONAME` 占位 UID（NIST P-384 可直接使用 [`scripts/import_nistp384_key.sh`](scripts/import_nistp384_key.sh)；OpenSSH 请立即用 `ssh-keygen -p` 加密）。靓号指纹仅改变指纹外观，不增强也不削弱底层密码学安全性。
- **安全漏洞上报**：请阅读 [SECURITY.md](SECURITY.md)，如发现密码学实现或文件权限缺陷，请通过 GitHub Security Advisories 私密上报。
