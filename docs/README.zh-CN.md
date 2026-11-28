<div align="center">

<h1>basalt-colab</h1>

<p><b>在单张 Google Colab G4（RTX PRO 6000 Blackwell 96 GB）上运行无审查 DeepSeek-V4.1-Flash，基于 <a href="https://github.com/jesdga95/basalt">Basalt v0.6.0</a>。</b><br>
100–193 tok/s 无损解码 · 最高 1M 共享 FP8 KV · 32 GiB 磁盘对话缓存 · 零闲置开销动态视觉。<br>
零第三方依赖 Python 3.11+ CLI · 统一 Web 控制台 · OpenAI / Anthropic 兼容网关。</p>

<p>
  <a href="#快速开始"><b>快速开始</b></a> ·
  <a href="#量化档位">量化档位</a> ·
  <a href="#真机实测性能">实测数据</a> ·
  <a href="#工作原理">工作原理</a> ·
  <a href="#控制台与编程客户端">客户端接入</a> ·
  <a href="#计费与-6-层防烧钱">计费与安全</a> ·
  <a href="#文档导航">文档导航</a>
</p>

<p>
  <a href="https://github.com/HyacinthLo/basalt-colab/actions/workflows/test.yml"><img src="https://github.com/HyacinthLo/basalt-colab/actions/workflows/test.yml/badge.svg" alt="Test Suite"></a>
  <a href="https://github.com/HyacinthLo/basalt-colab/releases/tag/prebuilt-v0.6.0"><img src="https://img.shields.io/badge/Basalt-v0.6.0%20sm__120-2ea043" alt="Basalt v0.6.0"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B%20%28%E9%9B%B6%E4%BE%9D%E8%B5%96%29-3776ab" alt="Python 3.11+ 零依赖">
  <img src="https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-58a6ff" alt="Linux macOS Windows">
  <a href="../LICENSE"><img src="https://img.shields.io/badge/License-MIT-6e7681" alt="MIT License"></a>
</p>

<p><sub><a href="../README.md">English</a> · <b>简体中文</b></sub></p>

</div>

---

## 快速开始

**前置条件：** Python **3.11+**、OpenSSH 客户端（`ssh`、`ssh-keygen`），以及 **Google AI Pro**（200 CU/月）或 **Colab Pro**（100 CU/月）订阅。零第三方 Python 运行时依赖，已在 **Linux / macOS / Windows 10/11** 跨平台 CI 验证（同时支持 WSL2、Docker/Remote SSH 与 Termux）。

```bash
# 推荐：使用 uv 全局安装
uv tool install git+https://github.com/HyacinthLo/basalt-colab.git

# 或克隆仓库进行可编辑安装
git clone https://github.com/HyacinthLo/basalt-colab.git && cd basalt-colab
pip install --no-deps --no-build-isolation -e .
```

一键启动 Colab G4 端点（首次运行会自动安装 `google-colab-cli==0.8.0` 并引导完成 Google OAuth）：

```bash
basalt-colab up                    # 默认 UD-IQ1_M（~95–108s 冷启，150–190+ tok/s）
basalt-colab up --quant ud-iq2_xxs # 更高精度 2-bit 档（157s 冷启，100–161 tok/s）
basalt-colab console               # 打开 http://127.0.0.1:18080/_console（不唤醒 GPU）
basalt-colab connect dsh           # 生成 DeepSeek Harness / Claude / Codex / OpenCode 配置
```

<details>
<summary><b>真实冷启输出示例（Colab G4 · Basalt v0.6.0 · UD-IQ2_XXS）</b></summary>

```text
basalt-colab 0.3.0 · DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS (Basalt v0.6.0)

Starting a Colab G4 GPU · ~1.5-2 minutes (prebuilt binary)

   0:01  ✓  storage layout planned        (ram+hybrid · 0 专家落盘)
   0:05  ✓  abliteration edit downloaded  (43 KB)
   0:14  ✓  Basalt prebuilt-v0.6.0 ready  (SHA-256 校验通过，0 秒编译)
   1:20  ✓  Engram SSD tail downloaded    (22.75 GiB 稀疏盘段，并行隐藏)
   1:30  ✓  model backbone downloaded     (162.85 GiB -> /mnt/ram)
   1:33  ✓  abliteration baked into weights (62/62)
   1:53  ✓  model loaded onto GPU + RAM   (14.6s · 179+32 VRAM + 205 RAM)
   1:54  ✓  backbone punched & reclaimed  (model.basalt -> 1.6 GiB)
   1:54  ✓  Engram RAM windows sized      (80.25 GiB 双窗口 · extra=0.00 GiB)
   2:36  ✓  Engram table loaded
   2:36  ✓  warmup answer done

✓ Ready after 2:37

  Console    http://127.0.0.1:18080/_console
  Web UI     http://127.0.0.1:18080/
  Base URL   http://127.0.0.1:18080/v1
  API key    sk-ds41-...
  Model      DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS (effort high, uncensored)
  Engine     UD-IQ2_XXS · 262K×2 FP8 KV · vision dynamic · route exact · ~141 tok/s

  Try it     basalt-colab ask "Hello!"
  Console    basalt-colab console
  Agents     basalt-colab connect [dsh|claude|codex|opencode|openai]
  Shell env  eval "$(basalt-colab env)"
  Stop       basalt-colab down

  About 9 compute units/hr · stops after 30 min idle
```

</details>

---

## 量化档位

`basalt-colab` 会先探测本地高速 NVMe 盘（`>600 MiB/s`，否则回退 `/content`），再读取远端 64 KiB `.basalt` 头自动规划存储，保证 **0 个路由专家落 SSD**：

| 量化档（`--quant`） | 包体积 | G4 存储模式 | 精度（对比 BF16） | 无损 `exact` 速度 | 状态 |
| --- | :---: | --- | --- | --- | --- |
| **`ud-iq1_m`** *(默认)* | 260 GB | **`ram+ram`**（100% 驻留 RAM+VRAM，0 SSD I/O） | KLD `0.2779` · Top-1 `83.88%` | **148–193.8 tok/s** | 官方 HF 直链 |
| **`ud-iq2_xxs`** | 285 GB | **`ram+hybrid`**（`179` VRAM 常驻 + `32` 动态 VRAM 扩展槽 + `205` RAM 常驻 = 全部 `384/384` 专家；实测 **`80.25 GiB` 双窗口 RAM Engram** + `22.75 GiB` 稀疏 SSD + `4 GiB RowCache`） | KLD `0.2408` (**-13.4%**) · Top-1 `85.15%` | **100–141 tok/s**（代码段 **161.4**） | 官方 HF 直链 · G4 实测通过 |
| **`ud-q2_k_xl`** | 344 GB | **`wave+hybrid`**（Stage 1 微波流式加载：**0 字节 Backbone 落 SSD**，~20 GiB 分块拉取→加载→打洞；Layer 1 3/4-gram 进 RAM + 过滤 `RowCache`） | KLD `0.1501` (**-46.0%**) · Top-1 `88.42%` | **100–210 tok/s** *(上游参考)* | 已就绪，传 `--pack-url`（[自转脚本](../scripts/build_q2k_xl_pack.py)） |
| `NVFP4` | 428 GB | **快速失败拦截**（0 CU 浪费） | — | — | Backbone（`~294 GiB`）超出 G4 RAM+VRAM |

<details>
<summary><b>怎么选量化档位？</b></summary>

- **`ud-iq1_m`** *(默认)*：冷启最快（`~95–108s`）、零盘读、吞吐最高（`148–193.8 tok/s`），适合日常高频编码与双并发 Agent。
- **`ud-iq2_xxs`**：KLD 显著降低 `13.4%`，在 Basalt `v0.6.0` + 双窗口 RAM Engram 下实测仍可达 **100–141 tok/s**（代码输出段 **161.4 tok/s**），Layer 1 100% 驻留 RAM。
- **`ud-q2_k_xl`**：逼近 BF16 精度（`KLD 0.1501`，PPL `2.7356` vs BF16 `2.7314`），`v0.6.0`（`#481`）与 Stage 1 `wave+hybrid` 均已原生就绪；在官方 HF 包发布前可用 [`scripts/build_q2k_xl_pack.py`](../scripts/build_q2k_xl_pack.py) 自转并配合 `--pack-url` 使用。

</details>

---

## 真机实测性能

以下全部数据均在单张 Google Colab G4（**RTX PRO 6000 Blackwell 96 GB** + 176.9 GiB RAM）、**100% 无损 `exact` 路由**、开启 DSpark Q8_0 投机解码与 62/62 原地去审查下实测：

<p align="center">
  <img src="assets/benchmarks.svg" width="900" alt="Colab G4 实测吞吐与量化精度对比图">
</p>

| 指标 | `UD-IQ1_M`（`ram+ram`）<sup>1</sup> | `UD-IQ2_XXS`（`ram+hybrid`，`v0.6.0`） |
| --- | --- | --- |
| VM 冷启动（`prebuilt-v0.6.0` `sm_120`） | **~95–108s**（`build.sh` 6–14s） | **157s**（`build.sh` 14s，`/load` 14.6s） |
| `/v1/chat/completions`（单流解码） | **148–160.4 tok/s** | **100–141.2 tok/s**（代码段峰值 **161.4 tok/s**） |
| `/v1/responses`（OpenAI Responses API） | **193.8 tok/s** | **114.8 tok/s**（命中 `96.4%`，PCIe `0.9%`，TTFT `0.4s`） |
| `/v1/messages`（Anthropic Messages API） | **152.5 tok/s** | **100.4 tok/s**（命中 `97.1%`，PCIe `0.6%`，TTFT `0.6s`） |
| 2 路并发解码 | **159.0 tok/s 合计**（`78.7 + 80.3`） | 原生支持（`parallel = 2` 共享 KV 池） |
| 上下文与 KV 缓存 | **单槽最高 1M**（FP8：`262K` 仅 `0.24 GiB`、`1M` 仅 `0.97 GiB`；可选 FP16） | 同左（加载完毕 VRAM 仍余 `3,761 MiB`） |
| 磁盘对话缓存 | **32 GiB**（`/content/conv_cache`，轮换会话 `99.8%` KV **0.5 ms** 恢复） | 同左 |
| 视觉能力（`dynamic` 模式） | **0 MiB 闲置显存 / 0 MiB 闲置内存**，发图按需编码 ~1.0–1.6s | 同左 |
| 断连秒级中止（`MSG_PEEK`） | 客户端断开后 **0.48s** 中止远端 GPU 解码 | 同左 |

<sub><sup>1</sup> `UD-IQ1_M` 吞吐基线测自 Colab G4 + Basalt `v0.5.7`（`v0.6.0` 叠加 `#802`/`#573` 预期持平或更快）；`UD-IQ2_XXS` 数据为 Basalt `v0.6.0`（`prebuilt-v0.6.0`）端到端真机实测。</sub>

---

## 工作原理

<p align="center">
  <img src="assets/architecture.svg" width="900" alt="basalt-colab 端到端架构图">
</p>

- **零 SSD 专家分层：** 热点专家常驻 96 GB Blackwell 显存（`UD-IQ2_XXS` 占 `179` 常驻 + `32` 动态扩展槽 = `211/384`），其余 `205/384` 专家全部锁定在 `MADV_HUGEPAGE` 主机内存（合计覆盖全部 `384/384` 路由专家）；`/load` 期间通过 `FALLOC_FL_PUNCH_HOLE` 边读边打洞，将 `/mnt/ram/model.basalt` 回收至 **`1.6 GiB`**。
- **多窗口懒加载 Engram（`BASALT_ENGRAM_LAZY_OPEN=1`）：** 混合模式下先在 `/load` 分配 `4 GiB RowCache`（`INFLIGHT=256`），打洞回收后读取真实 `MemAvailable` 定容紧凑 RAM 窗口（`UD-IQ2_XXS` 实测 `80.25 GiB` 双窗口覆盖 Layer 1 全部 + Layer 14 3/4-gram），稀疏 SSD 尾段早在 `t = 2s` 就已并行下载并加了 `+4 KiB` 跨页防零读保护。
- **Stage 1 微波流式加载（`wave+hybrid`）：** 针对 Backbone 超出 tmpfs 的 `UD-Q2_K_XL`，`Loader::run()` 严格在 `[experts_lo, experts_hi)` 区间内通过零 fork 的 HTTP/1.1 `--keepalive` 按 ~20 GiB 升序微波拉取、加载并立刻打洞，峰值内存 ≤ 141 GiB，**0 字节 Backbone 写盘**。
- **原地 Rank-2 去审查：** 用独立 OpenMP C 工具（`abliterate.c`）将 43 KB `abliteration-edit.npz` 以随机舍入原地写入全部 62/62 个目标张量（耗时 ~3s，解码零减速，支持 `--uncensor-scale` 调节强度）。

深度阅读：[架构与原理解析](how-it-works.md) · [`UD-Q2_K_XL` 加速与 Engram 优化蓝图](q2k-xl-acceleration.md)

---

## 控制台与编程客户端

**DeepSeek Harness（`dsh`）· Claude Code · Codex CLI · OpenCode · Cursor · OpenAI / Anthropic SDK**

- **统一 Web 控制台（`basalt-colab console`）**：打开 `http://127.0.0.1:18080/_console`（通过 `#key=` 片段自动鉴权、零 CDN 依赖），支持启停 G4、一键复制各客户端配置、在线热改 `config.toml`、查看实时 `tok/s` / VRAM 命中率及 14 天 CU 账单曲线。
- **Basalt 原生 Web UI（`http://127.0.0.1:18080/`）**：G4 就绪后 `/` 原生直通 Basalt 内置聊天与诊断界面。
- **一行生成客户端配置与环境变量**：
  ```bash
  basalt-colab connect [dsh|claude|codex|opencode|openai]
  eval "$(basalt-colab env)"
  basalt-colab ask --image screenshot.png "解释这个报错"
  ```

完整指南：[控制台与客户端接入指南](clients.md)

---

## 计费与 6 层防烧钱

Colab G4 运行时约 **8.9 CU/小时**，停机后 **0 CU**：

| 订阅计划 | 每月计算单元 | 约可用 G4 时长 |
| --- | :---: | :---: |
| **Google AI Pro** | 200 CU / 月 | 约 22 小时 |
| **Colab Pro** | 100 CU / 月 | 约 11 小时 |

**6 层独立成本安全防线：**
1. **`0.5s` `MSG_PEEK` 断连取消**：客户端挂断立刻中止 GPU Prefill/Decode 与冷启等待。
2. **孤儿冷启熔断**（`orphan_boot_s = 30s`）：所有等待客户端断开后自动取消开机。
3. **空闲自动停机**（`idle_min = 30m`，支持在线热改）。
4. **代理硬时长上限**（`max_hours = 6h`，支持在线热改）。
5. **独立 `_watchdog` 守护进程**：即便本地代理被 `SIGKILL` 也能兜底关停远端 G4。
6. **VM 端硬超时自毁定时器**：本机休眠或断网也会在远端自杀进程并擦除 `/content/secrets`。

---

## 文档导航

- **入门与环境：** [英文首页](../README.md) · [安装与开发参考](../SETUP.md)
- **日常使用：** [控制台与客户端接入](clients.md) · [配置项、档位与 CLI 手册](configuration.md) · [排错与运维指南](troubleshooting.md)
- **底层原理：** [工作原理详解](how-it-works.md) · [`UD-Q2_K_XL` 加速蓝图](q2k-xl-acceleration.md) · [离线自转 `UD-Q2_K_XL` 脚本](../scripts/build_q2k_xl_pack.py)
- **AI 编程助手入口：** [AGENT_START_HERE.md](../AGENT_START_HERE.md)

---

## 致谢与许可

MIT 协议（[LICENSE](../LICENSE)）。基于 jesdga95 的 [Basalt](https://github.com/jesdga95/basalt)、DeepSeek-V4.1-Flash、Unsloth Dynamic V3.1 量化（`UD-IQ1_M` / `UD-IQ2_XXS` / `UD-Q2_K_XL`）、mrfakename 的 43 KB rank-2 `abliteration-edit.npz`、Google `google-colab-cli`，并受 [leonxger/deepseek-colab](https://github.com/leonxger/deepseek-colab) 启发构建。
