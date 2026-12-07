# GPU 搜索优化与 2026-12 PQC 新闻评估

日期：2026-12-04。范围：GPG 靓号时间戳搜索的 GPU 优化；2026-12-01/03 的 RSA/ECC/后量子新闻；是否适配新算法。
证据快照：本仓库 `exp/vulkan-unroll@af5a1aa`；学术/工业来源见文末。

## TL;DR

- **性能**：当前最大的确定性收益已经拿到——Vulkan 显式展开使 `ed25519` 从 ~0.70–0.74 GH/s
  到 **3.76–3.88 GH/s（~5.2×）**，`rsa2048` ~444 → **760 MH/s（~1.7×）**；不依赖 Slang，也不增加运行时依赖。
- **算法**：剩下的量级杠杆不多。`Round-75 early-exit` 已接近 SHA-1 的硬下界（任一输出字在 75 轮前
  不定型）；全量预计算 W16..W79 会翻寄存器/腰斩 occupancy，业界不这么做；4-way ILP 需要 Ada/Blackwell 实机；
  bitslicing、64-bit packing、persistent kernel、CUDA graph 对本负载基本无收益。
- **新闻**：2026-12 的“RSA/ECC 不安全”是误读。Anthropic 的四篇论文针对的是 **格密码**
  （ML-KEM/ML-DSA 的数学基础），是 >2^1000 量子操作量级的理论结果，对现行参数不可行；没有已证实的
  RSA/ECC 实际破解。NSA/ONCD/CISA 的公告是**迁移风险信号**，不是“已经破了”。
- **PQC 适配**：现在不要给靓号工具加 PQ 密钥生成。先做无算法风险的地基：把 SHA-256 指纹预映像从硬编码
  1–2 块扩到任意块（PQ 子密钥约 20–42 块），用 RFC 9980 向量验证；真加时先加
  **ML-KEM-768+X25519（算法 ID 35，加密子密钥）**，**ML-DSA-65+Ed25519（ID 30）** 等 GnuPG 实际支持后再做。
- **Slang**：仍然是可选的 offline codegen provider，不是算法优化；本次 P0 证明手写生成器也能拿到同样的
  unroll 收益。

## P0：Vulkan 显式展开（已完成）

详见 [`bench/experiments/vulkan-explicit-unroll.md`](../../bench/experiments/vulkan-explicit-unroll.md)。根因是 shaderc/glslang 对生成的
Vulkan SHA-1/SHA-256 不认 `#pragma unroll`，SPIR-V 保留动态 `i` 索引；Metal 也踩过同一个坑
（`pattern_compiler.cpp` 的 `#pragma clang loop unroll(full)`，约 4.7×）。

| 算法 | 之前 | 之后 |
|---|---:|---:|
| `ed25519` | ~0.70–0.74 GH/s | **3.76–3.88 GH/s** |
| `rsa2048` | ~444–450 MH/s | **760 MH/s** |
| `ed25519-v6` | 未测 | **1.18 GH/s** |
| `ed448` | 未测 | **566 MH/s** |

`make check` 通过（10,545 assertions）；16 位 `beef` 匹配在 ed25519/rsa2048/v5/v6 全部主机校验通过。
显式展开后 subgroup early-exit 在 MoltenVK 上中性略负（off 3.79 vs on 3.76 GH/s），
之前的 +6.64% 是未展开时的数据，不能叠加；native AMD/NVIDIA 仍待实测。

## 学术界/工业界：还有哪些优化

### 1. 不要全量预计算 W16..W79

hashcat 的 SHA-1/SHA-256 GPU 变换使用 **16 字滚动窗口**，每个 W 现算现用，K 常量以立即数直接嵌入；
scallion 的 GPG OpenCL 内核同样用 `x0..x15` 滚动，W/H 全在私有寄存器。全量预计算会把寄存器需求翻数倍，
occupancy 腰斩，通常负收益。

- 来源：[hashcat inc_hash_sha1.cl](https://github.com/hashcat/hashcat/blob/master/OpenCL/inc_hash_sha1.cl)、
  [inc_hash_sha256.cl](https://github.com/hashcat/hashcat/blob/master/OpenCL/inc_hash_sha256.cl)、
  [scallion kernel.cl](https://github.com/lachesis/scallion/blob/gpg/scallion/kernel.cl)。

### 2. JIT 特化比“预计算更多字”更有价值

SHA-1 的 message schedule 是 GF(2) 仿射的，所以 `Wbase ⊕ Δ(timestamp)` 在代数上成立。业界真正的做法是
**JIT 特化**：判定哪些 W[t] 与变动字段无关后编译期常量化、用 Gray-code 让相邻候选的 Δ 只差一次 XOR、
Round 0 整轮常量折叠。scallion 的 `KernelGenerator.cs` 把 pattern/mask/exponent offset 注入生成源码，
是这类做法的工业先例。

- 来源：[scallion KernelGenerator.cs](https://github.com/lachesis/scallion/blob/gpg/scallion/KernelGenerator.cs)。

### 3. 选择 grind 哪个字段，比指令级优化更值钱

scallion 的 `Midstates` + `LastWs` 预计算之所以能省 3–7×，是因为它 grind 的字段（RSA 指数）在报文**末尾**，
前面的块可以复用 midstate。我们的靓号工具 grind 的是**创建时间戳**，它在 OpenPGP 公钥包的前部，
midstate 基本无效；这是 OpenPGP 格式决定的，不是实现问题。除非改成 grind 其他字段（会改变密钥语义/
兼容性），否则没有这条捷径。

- 来源：[scallion](https://github.com/lachesis/scallion)（README 对 midstate/LastWs 的说明）。

### 4. Round-75 是硬下界，不要再找“更早的整轮 early-exit”

SHA-1 的 `out4 = e79 = a75`；在 75 轮之前任一输出字都不定型。当前的 Round-75 h4 gate 已经贴着这个下界。
能做的只有：更便宜的 h4 check、subgroup 收敛/跳过、以及让候选过滤更早（但不会早于 75 轮）。

- 来源：本仓库 [`bench/experiments/vulkan-subgroup-early-exit.md`](../../bench/experiments/vulkan-subgroup-early-exit.md)；GPU near-collision
  搜索中的 partial-round 淘汰先例：[sha1_gpu_nearcollisionattacks](https://github.com/cr-marcstevens/sha1_gpu_nearcollisionattacks)。

### 5. 4-way ILP 值得在 Ada/Blackwell 实测，但不要盲上

现有 2-way ILP 在 T4 已到 88–93% INT32 发射上限；4-way 独立 kernel 编译 0 spill，但 95/95/92 寄存器
（2-way 是 40/40/56），推断占用率降到 21 warps。Ada/Blackwell 的统一/双 INT32 管线可能受益，但也可能
因 occupancy 下降而回退；必须真机 A/B。仓库已有独立研究：[`bench/experiments/cuda-4way-ilp-ablation.md`](../../bench/experiments/cuda-4way-ilp-ablation.md)。

### 6. 指令级：LOP3/SHF 已到位，别迷信“强制 LOP3”

NVIDIA sm_89 实测：IADD3 1.102 cycle，IMAD 2.070，LOP3 2.102，SHF 2.102；混合 MAD/ADD 时加法可藏在乘法下。
njuffa 的 SHA-256/RIPEMD-160 讨论也指出强制 LOP3 有时反而 -1–2%，rotates 应落成单一 SHF。
本仓库 CUDA 已用 LOP3/funnel；继续手改的边际收益很小。

- 来源：[NVIDIA sm_89 issue rates](https://forums.developer.nvidia.com/t/measured-sass-issue-rates-on-sm-89-iadd3-1-10-vs-imad-lop3-shf-2-10-cycles-is-ptxass-own-imad-mov-imad-iadd-substitution-costing-throughput/379800)、
  [SHA-256 cycle reduction](https://forums.developer.nvidia.com/t/cycle-reduction-in-chained-sha-256-ripemd-160-device-function-ada-sm-89/368985)、
  [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)。

### 7. 不建议的方向

bitslicing、64-bit packing、persistent kernel、CUDA graph 对这个“每线程独立、无全局内存、窗口很大”的负载
基本是负收益或 <0.1%；scout 明确建议不做。多 GPU/多 stream 只在窗口小、host 调度占比高时有意义；当前
dual-slot 已经覆盖大部分重叠。

### 8. 工业基准参考

hashcat 7.0.0 在 RTX 4090：SHA-1（mode 100）47.3–49.9 GH/s，SHA-256（mode 1400）18.2–19.0 GH/s
（Vec:1/4, Thr:512）。这是“纯哈希”上限；我们的融合内核还带 pattern/early-exit，不能直接对标。

- 来源：[hashcat 4090 benchmark](https://gist.github.com/fyxme/843b3bc58cd75af62650e99acf18f164)。

## 2026-12 新闻：RSA/ECC 到底怎么了

### 实际发生的事

- **2026-11-30**：Anthropic 发布四篇**格密码**理论论文（使用未发布 Claude 模型发现），针对
  Module-LWE/Module-SIS（ML-KEM/ML-DSA 的数学基础），是量子算法层面的渐进结果；论文和
  Trail of Bits/CIRG 都明确说对现行参数不可行、对 RSA/ECC/AES/SHA-2 无实际影响。
  - [Anthropic 原帖](https://x.com/AnthropicAI/status/2127538548119339339)、
    [Nature](https://www.nature.com/articles/d41586-026-03913-3)、
    [Trail of Bits](https://blog.trailofbits.com/2026/12/01/answering-your-questions-about-anthropics-lattice-cryptography-results/)、
    [MIT Tech Review](https://www.technologyreview.com/2026/12/01/1150237/anthropics-bombshell-cryptography-breakthrough-is-kind-of-fine-actually)。
- **2026-12-01/02**：因为此前有“AI 破了 RSA”的谣言，市场/媒体恐慌；随后 Anthropic/媒体澄清：
  **没有破 RSA/ECC**。
- **2026-12-02**：NSA 发布“立即加速 PQC”公告；ONCD/NSA/CISA 联合声明称 AI 公司披露了影响在用密码的
  发现，但没有“即时且广泛”的威胁；Cloudflare CEO 公开表示“应假设 RSA/ECC 受影响”。
  - [NSA 新闻稿](https://www.nsa.gov/Press-Room/Press-Releases-Statements/Press-Release-View/Article/4662430/nsa-advises-immediate-transition-to-post-quantum-cryptography-to-protect-nation/)、
    [CISA 联合声明](https://www.cisa.gov/news-events/news/joint-statement-recent-advances-cryptographic-and-cybersecurity-capabilities)。
- **NSA 清单的解读**：Filippo Valsorda 逐段分析指出，公告点名“P-384/P-521 以外的 ECDH/ECDSA 曲线、
  EdDSA”，被业界读作 256-bit ECC（含 Ed25519/Cv25519）的降级信号；但这是**推断/政策信号**，
  不是“已破解”的数学结论，也没有公开的攻击细节。
  - [Valsorda 解读](https://words.filippo.io/nsa-advisory/)。

### 结论

**RSA/ECC 没有在 2026-12 被实际破解。** 发生的是：
1) 对**格密码**（PQC 自身）的理论攻击，离实用极远；
2) 美国政府/云厂商借机推动 PQC 迁移与 crypto-agility；
3) 媒体把“AI 发现密码弱点”误读成“RSA 已破”。

真正要防的是**长期风险**：量子计算（Shor）和“先收集、后解密”（harvest-now-decrypt-later）。
对长期加密密钥，混合 PQC 是合理方向；对签名，紧迫性较低。

## 是否给靓号工具适配新算法

### 现在不建议做 PQ 密钥生成

- OpenPGP PQ 还在草案/实验阶段：`draft-ietf-openpgp-pqc-16` 定义 **ML-KEM-768+X25519（ID 35）**、
  **ML-DSA+Ed25519**、**SLH-DSA** 等；GnuPG 2.5 与 Sequoia 在 RFC 9980 模式下的互操作仍不一致
  （GnuPG 写 v5 子密钥包），实际生态没有稳定到可以替换现有路径。
  - [draft-ietf-openpgp-pqc-16](https://datatracker.ietf.org/doc/draft-ietf-openpgp-pqc/16/)、
    [GnuPG PQC 计划讨论](https://lists.gnupg.org/pipermail/gnupg-users/2026-April/068248.html)。
- 现有 v4 Ed25519/Cv25519 仍是 GnuPG 默认且全互通；v6 Ed25519/X25519/SHA-256 是 RFC 9580 标准，
  但 GnuPG 2.5.24 跟随 LibrePGP，把 `ietf27`/`ietf25` 标为 `INVALID_ALGO`，不能用于 GnuPG 加密；
  v6 目前只适合 Sequoia/OpenPGP.js 6 生态。RSA-3072/nistp384 可作为过渡，但没必要现在新增算法。
- 纯 PQ 不是答案：业界方向是**混合/复合**（经典 + PQ），避免把安全性押在单一新数学问题上。

### 若将来加，先加哪个

1. **ML-KEM-768+X25519（算法 ID 35）** 用于加密子密钥——优先，因为 harvest-now-decrypt-later 对
   长期加密数据的风险最直接。
2. **ML-DSA-65+Ed25519（算法 ID 30）** 用于签名，等 GnuPG 真正支持且互操作稳定后再做。
3. SLH-DSA 作为保守签名备选，但密钥/签名更大，优先级低。

### 真正的工程前置：SHA-256 预映像要支持任意块

PQ 子密钥的 OpenPGP 公钥包约 1.2–2.7 KB；SHA-256 预映像会到 **约 20–42 个块**（ML-KEM 约 20，
ML-DSA-65 约 32，ML-DSA-87 约 42，量级估算）。当前仓库的硬限制：

- `Sha256SearchJob` 固定 `w[2][16]`、`n_blocks` 只允许 1–2（`src/core/pattern_compiler.hpp:127`）；
- `build_sha256_search_block` 的 `kMaxPreimage = 119`（`src/core/pattern_compiler.cpp:844`）；
- CPU runner 只显式压缩 block 0/1（`src/backends/cpu_runner.cpp:113`）；
- Metal 的 `static_assert(sizeof(Sha256SearchJob) == 4 + 2*16*4)`。

**建议先做 1–2 天的地基**：把预映像/块数改成通用循环 + 动态/编译期上限，GPU kernel 按 `n_blocks` 循环，
用 RFC 9980 Appendix A 向量验证。这一步不引入任何 PQ 密钥生成，也不改变现有 v4/v5/v6 行为，是后续
任何 PQ 适配的前置。做完再评估 ML-KEM 子密钥；否则现在加 PQ 会在 2 块硬墙上直接卡死。

## 建议的下一步（按优先级）

1. **P0 已提交**：Vulkan 显式展开（`exp/vulkan-unroll@af5a1aa`）；native AMD/NVIDIA 复测。
2. **P1**：拆 backend 身份 / KernelDialect + capability 描述符；ABI 跳号并解耦 `20+slots`。
3. **P1.5**：把外部 SPIR-V 钩子正式化为最小 manifest 契约（entry/stage/layout/caps），Slang 作为
   offline provider 的落点；不要让 libslang 进 CORE_SRCS。
4. **P2**：任意块 SHA-256 预映像（PQC 前置）；用 RFC 9980 向量验证。
5. **P3**：4-way ILP 在 Ada/Blackwell 实机 A/B；不要在无硬件时盲改生产 kernel。
6. **不做**：现在加 ML-KEM/ML-DSA 密钥生成；不做全量 W 预计算、bitslicing、persistent kernel、
   CUDA graph；不因新闻恐慌禁用 RSA/ECC。

## 来源

- hashcat: <https://github.com/hashcat/hashcat/blob/master/OpenCL/inc_hash_sha1.cl>、
  <https://github.com/hashcat/hashcat/blob/master/OpenCL/inc_hash_sha256.cl>
- scallion: <https://github.com/lachesis/scallion>、
  <https://github.com/lachesis/scallion/blob/gpg/scallion/kernel.cl>、
  <https://github.com/lachesis/scallion/blob/gpg/scallion/KernelGenerator.cs>
- NVIDIA issue rates: <https://forums.developer.nvidia.com/t/measured-sass-issue-rates-on-sm-89-iadd3-1-10-vs-imad-lop3-shf-2-10-cycles-is-ptxass-own-imad-mov-imad-iadd-substitution-costing-throughput/379800>
- SHA-256 cycle discussion: <https://forums.developer.nvidia.com/t/cycle-reduction-in-chained-sha-256-ripemd-160-device-function-ada-sm-89/368985>
- PTX ISA: <https://docs.nvidia.com/cuda/parallel-thread-execution/>
- CUDA advanced kernels: <https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html>
- GPU SHA-1 near-collision: <https://github.com/cr-marcstevens/sha1_gpu_nearcollisionattacks>
- gECC (IMAD→IADD3): <https://arxiv.org/abs/2501.03245>
- hashcat 4090 numbers: <https://gist.github.com/fyxme/843b3bc58cd75af62650e99acf18f164>
- Anthropic lattice papers: <https://x.com/AnthropicAI/status/2127538548119339339>、
  <https://www.nature.com/articles/d41586-026-03913-3>、
  <https://blog.trailofbits.com/2026/12/01/answering-your-questions-about-anthropics-lattice-cryptography-results/>
- NSA: <https://www.nsa.gov/Press-Room/Press-Releases-Statements/Press-Release-View/Article/4662430/nsa-advises-immediate-transition-to-post-quantum-cryptography-to-protect-nation/>
- CISA joint statement: <https://www.cisa.gov/news-events/news/joint-statement-recent-advances-cryptographic-and-cybersecurity-capabilities>
- Valsorda NSA analysis: <https://words.filippo.io/nsa-advisory/>
- OpenPGP PQC draft: <https://datatracker.ietf.org/doc/draft-ietf-openpgp-pqc/16/>
- GnuPG PQC plans: <https://lists.gnupg.org/pipermail/gnupg-users/2026-April/068248.html>
- Cloudflare CEO statement coverage: <https://cryptobriefing.com/cloudflare-ceo-post-quantum-cryptography-warning/>
