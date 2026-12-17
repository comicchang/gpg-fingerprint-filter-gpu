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
  <a href="#实测性能与亮点">实测性能</a> ·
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
- **微架构自适应 CUDA 代码生成**：在 `sm_70+` 上自动启用 4-way ILP Chunk 0 + 全 4-way ILP Chunk 1 仅保留 `h4` 冷路径重算（`regs=40, lmem=0`，Ada SM 100% 满占）；在 Volta 之前架构（`sm_50..sm_62`，如 GTX 1080 Ti）自动切换 2-way ILP（`regs=38, lmem=0`）并按占用率整波对齐启动网格（`2 × sm_count × occ_blocks`）。
- **单核心多后端解耦架构**：纯 C++17 核心（`src/core/`，零 GPU SDK 头文件依赖）通过热加载插件 ABI v1（`dlopen` / `LoadLibraryA`）或静态编译模式（`-DGPG_STATIC_BACKENDS=ON`）统一驱动 CUDA、Apple Metal、Vulkan 与 ARMv8-SHA2 CPU。
- **主机二次校验与排他落盘**：每个 GPU 命中结果都会先在 CPU 上重算复核，再以 `0600` 权限（`O_EXCL` / `CREATE_NEW`）排他写入私钥文件，全程零联网、零遥测。

---

## 系统架构

<p align="center">
  <img src="docs/assets/architecture-overview.svg" alt="gpg-fingerprint-filter-gpu 系统架构图" width="100%">
</p>

CPU 后端即“可执行真源规格”：各后端目录（`src/backends/`）仅负责内核编译与双槽异步派发，而密钥生成、OpenPGP/OpenSSH 数据包序列化、模式 AST 编译与命中复核全部收口于共享的 `src/core/` 模块。

---

## 实测性能与亮点

<p align="center">
  <img src="docs/assets/benchmarks-and-profile.svg" alt="NVIDIA L4 与双卡 GTX 1080 Ti CUDA 实测性能演进" width="100%">
</p>

| 指标 | 实测结果 | 硬件与范围 |
|---|---|---|
| **中间显存流量** | **`0 字节`**（每槽仅 `260 B` 原子命中缓冲区） | 全部 GPU 后端（CUDA / Metal / Vulkan） |
| **Ada (`sm_89`) `nistp384` 吞吐** | 单卡 **`7.83 GH/s`** / 双卡 **`15.44 GH/s`**（较基线 `+10.05%`） | NVIDIA L4（72W TDP），`regs=40, lmem=0, occ=6` |
| **Pascal (`sm_61`) `nistp384` 吞吐** | 纯代码优化 **`10.76 GH/s`**（`+10.1%`）/ 散热调频后 **`11.46 GH/s`** | 双 GTX 1080 Ti（热稳态），`regs=38, lmem=0, occ=6` |
| **Turing (`sm_75`) 与 Apple Silicon** | `ed25519`: **`~6.8 / ~3.8 GH/s`** · `nistp384`: **`~3.9 / ~2.1 GH/s`** | Tesla T4 / Apple M4 Pro（Metal） |
| **离线正确性门禁** | **`11,301+` 条确定性断言**（含三端 GPU 内核 CPU 垫片 + SPIR-V 校验） | 零 GPU 依赖（`ctest` + `repo_hygiene_check.py`） |

---

## 支持算法族

| 数据包 / 密钥格式 | 指纹类型 | 支持算法（`-a`） | 典型吞吐（T4 / M4 Pro） |
|---|---|---|---|
| **OpenPGP v4**（RFC 4880） | 40 位十六进制 SHA-1 | `ed25519`、`cv25519`、`nistp256/384/521`（`+ecdh`）、`brainpool256/384/512`（`+ecdh`）、`secp256k1`、`rsa2048/3072/4096` | `ed25519`: ~6.8 / ~3.8 GH/s；`nistp384`: ~3.9 / ~2.1 GH/s |
| **LibrePGP v5**（GnuPG 2.5+） | 64 位十六进制 SHA-256 | `ed448`（主钥）、`cv448` / `x448`（子钥，支持 `--primary-key` 绑定） | `ed448`: ~1.5 / ~0.8+ GH/s（M4 Pro CPU: ~191 MH/s） |
| **OpenPGP v6**（RFC 9580） | 64 位十六进制 SHA-256 | `ed25519-v6`（主钥）、`x25519-v6`（子钥，支持 `--primary-key` 绑定） | `ed25519-v6`: ~1.3+ GH/s（M4 Pro CPU: ~429 MH/s） |
| **OpenSSH 密钥与证书** | `SHA256:<43 字符 Base64>` | `ssh-ed25519`、`ssh-nistp256/384/521`、`ssh-rsa`（`2048/3072/4096`）、`ssh-cert`、`ssh-rsa-cert` | `ssh-rsa`: ~50–70 MH/s CPU（GPU 多 GH/s）；`ssh-cert`: ~15.5 MH/s |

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
