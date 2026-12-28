# 中文字幕打轴 Chinese Subtitle Aligner

> English: A Docker-based forced-alignment tool that turns a Chinese manuscript and narration audio into movie-style SRT subtitles. It uses Qwen3-ForcedAligner for character timing, faster-whisper only for boundary location and omission checks, and a dynamic-programming line breaker for width-limited Chinese subtitles.
>
> 项目主页与创作者工具文章：[qunzeng.com](https://qunzeng.com)


文稿 + 配音 → 强制对齐 → 电影字幕风格 SRT。已用一期 20 分 53 秒繁体文稿完整验证：486 条字幕、每行最多 14 宽、跨句合并 0 处、分词词内断行 0 处、长停顿后字幕起点与发音起点差中位数 29ms。

> **GPU 路径未实测，如实说明**：开发验证环境无 GPU，全部精度数据来自 CPU（torch 2.8.0+cpu bf16）。Docker 镜像换成同版本 CUDA 构建（torch 2.8.0 + CUDA 12.8），`--device auto` 时 Qwen 走 `cuda:0` bf16、faster-whisper 走 float16，这条 GPU 代码路径没有在真机上跑过，速度和显存占用峰值都未实测，本文不编造数字。权重本身 1.84GB bf16，RTX 3060 12GB 容量足够；CPU 上整期 Qwen 推理约 17.7 分钟，GPU 预计快得多，但请以你机器首次运行日志里的每块 `infer` 秒数为准。

## 架构

```
input/ep.mp3 + input/ep.txt
        │
        ├─ ffmpeg 解码 16kHz 单声道 + 静音检测（-35dB / 0.25s）
        ├─ faster-whisper small 整期转录（词级时间戳）
        │    只用于定位段落边界 + 漏读检查，识别稿不作字幕文本
        ├─ 段落边界吸附到 ≥0.3s 静音中点，分组为约 60–90 秒块
        ├─ 每块：繁体文稿 zhconv 1:1 转简体 → Qwen3-ForcedAligner-0.6B
        │    强制对齐 → 逐字时间映射回繁体原文
        │    （简体稿直接对齐；标点等无时间字符由相邻锚点插值）
        └─ 断行：电影标点清理 + jieba 分词（转简分词、词界映射回繁体）
             + 动态规划，每行最大宽度可调（默认 14）
             → output/ep.srt
```

字幕规则（已验证口径）：

- 显示文本只保留必要标点《》？！、型号连字符（FP-7）、小数点；删除，。；：、引号、括号符号（括号内文字保留）。
- 删除的标点**不显示、不占宽度，但保留在逐字时间轴里**（`display=false`）参与断行：。？！；处强制断行、禁止跨句合并；，、：处强偏好断行。先删标点再断行会拆词跨句，不要改这个顺序。
- 中文字符宽 1，英文/数字/空格宽 0.5；型号、数字、英文词组（Blue River）禁止拆行，英文空格保留。
- 宁可行短也不拆词跨句，平均行宽约 11 是正常结果，不是没填满。

## 前置条件

1. **Docker Desktop**，Settings → General 勾选 *Use the WSL 2 based engine*。
2. **NVIDIA 驱动**更新到支持 CUDA 12.8 的版本（RTX 3060 用最新 Game Ready / Studio 驱动即可）。在 PowerShell 里 `nvidia-smi` 能看到显卡和驱动版本。
3. 验证容器能用 GPU（第一条要执行的命令，镜像 tag 真实存在）：

```powershell
docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi
```

能打印出 RTX 3060 的表格，说明 Docker Desktop 的 GPU 直通正常。若报错，先更新驱动和 Docker Desktop，不要往下走。

## 目录准备

把整个 `chinese-subtitle-aligner` 目录放到 Windows 本地磁盘（建议 SSD 上的普通路径，如 `D:\chinese-subtitle-aligner`；不要放 OneDrive 同步目录）。结构：

```
chinese-subtitle-aligner/
├─ README.md            本文档
├─ Dockerfile
├─ docker-compose.yml   独立项目名 subtitle-aligner，无端口映射
├─ requirements.txt     版本钉死到已验证版本（torch 由基础镜像提供）
├─ .env.example         可选：模型下载源/镜像，复制为 .env 生效
├─ run.ps1              示例调用脚本（可选，主体是 CLI）
├─ LICENSE              本仓库自有代码 MIT License
├─ THIRD_PARTY_NOTICES.md 第三方库、模型与镜像许可证声明
├─ src/
│  ├─ align.py            单一 CLI 入口（转录定位/分块/对齐/断行/重断行）
│  └─ subtitle_breaker.py 断行层（动态规划）
├─ tests/               断行单元测试（12 个）
├─ input/               放音频和文稿
├─ output/              SRT 和中间产物
└─ models/              模型权重（首次运行自动下载到这里）
```

对已有 Docker 环境的影响：compose 项目名独立（`subtitle-aligner`），**不映射任何端口**，只挂载 `input/`、`output/`、`models/` 三个目录，不会动你已有的容器和卷。容器内以 root 运行（WSL2 绑定挂载下非 root 经常写不了 output/models，Dockerfile 里有说明；介意的话取消 docker-compose.yml 里 `user:` 的注释）。

## 构建

在项目目录打开 PowerShell（或 CMD，命令相同）：

```powershell
cd D:\chinese-subtitle-aligner
docker compose build
```

基础镜像 `pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime` 约数 GB，首次拉取需要时间。模型权重**不打进镜像**，运行时下载到 `models/` 卷，换机器只需拷这个目录。

## 首次运行与模型下载

把音频和文稿放进 `input\`，例如 `input\ep01.mp3`、`input\ep01.txt`（文稿 UTF-8，段落之间空一行；繁体简体都可以）。然后：

PowerShell：

```powershell
docker compose run --rm aligner --audio /data/input/ep01.mp3 --text /data/input/ep01.txt --output /data/output/ep01.srt
```

CMD：

```bat
docker compose run --rm aligner --audio /data/input/ep01.mp3 --text /data/input/ep01.txt --output /data/output/ep01.srt
```

注意容器内路径固定是 `/data/input/...`、`/data/output/...`，对应 Windows 的 `input\`、`output\`，不要写 Windows 路径进容器参数。

首次运行会自动下载两个模型到 `models\`：

| 模型 | 大小 | 用途 | 落点 |
|---|---|---|---|
| Qwen/Qwen3-ForcedAligner-0.6B | 约 1.84GB | 强制对齐主引擎 | `models\Qwen3-ForcedAligner-0.6B\`（ModelScope 源）或 `models\hf\`（HF 源） |
| faster-whisper small | 约 0.5GB | 段落边界定位 | `models\faster-whisper\` |

下载源切换（国内网络建议 ModelScope 下 Qwen 权重）：把 `.env.example` 复制为 `.env`，改一行：

```
MODEL_SOURCE=modelscope
```

或单次运行覆盖：

```powershell
docker compose run --rm -e MODEL_SOURCE=modelscope aligner --audio /data/input/ep01.mp3 --text /data/input/ep01.txt --output /data/output/ep01.srt
```

faster-whisper small 仍从 Hugging Face 下载；HF 慢的话在 `.env` 里加镜像：

```
HF_ENDPOINT=https://hf-mirror.com
```

下载中断不用怕：重跑同一命令会续传/跳过已完成部分；已对齐的块也会跳过（见下文缓存说明）。模型下完后，后续每期不再下载。

## 参数表

| 参数 | 默认 | 说明 |
|---|---|---|
| `--audio` | 必填 | 音频路径（容器内 `/data/input/...`），mp3/wav/m4a 等 ffmpeg 可读格式 |
| `--text` | 必填 | 文稿 txt 路径，UTF-8，段落间空行 |
| `--output` | 必填 | 输出 SRT 路径（容器内 `/data/output/...`） |
| `--max-width` | `14` | 每行最大显示宽度；中文=1，英文/数字/空格=0.5 |
| `--device` | `auto` | `auto`=有 CUDA 用 GPU、无则降级 CPU 并打印提示；`cuda`=强制 GPU（不可见直接报错）；`cpu`=强制 CPU |
| `--whisper-model` | `small` | 定位模型；可换 `medium`/`large-v3-turbo` 提高边界定位，代价是下载和耗时 |
| `--models-dir` | `/data/models` | 模型目录，一般不用改 |
| `--model-source` | 读 `MODEL_SOURCE`，否则 `hf` | `hf` 或 `modelscope`（Qwen 权重下载源） |
| `--work-dir` | 输出目录下 `<stem>_work` | 中间产物目录 |
| `--force` | 关 | 忽略缓存，重新转录并对齐全部块 |
| `--rebreak` | — | 只用已有逐字 JSON 重新断行（改宽度不用重跑对齐），见下 |

改每行字数示例（16 宽）：

```powershell
docker compose run --rm aligner --audio /data/input/ep01.mp3 --text /data/input/ep01.txt --output /data/output/ep01.srt --max-width 16
```

只改宽度重断行（用上次的逐字 JSON，秒级完成）：

```powershell
docker compose run --rm aligner --rebreak /data/output/ep01.chars.json --output /data/output/ep01-12.srt --max-width 12
```

## 输出文件

以 `--output /data/output/ep01.srt` 为例，`output\` 下生成：

| 文件 | 说明 |
|---|---|
| `ep01.srt` | 最终字幕 |
| `ep01.chars.json` | 逐字时间戳（原稿全字符 + `display` 字段），`--rebreak` 的输入 |
| `ep01.chars-clean.json` | 只含显示字符的逐字时间戳 |
| `ep01.chunks.json` | 分块计划（每块音频区间、字数、边界定位方法） |
| `ep01.validation.json` | 校验数字：条数、行宽、跨句合并、词内断行、停顿起点差等 |
| `ep01.report.md` | 中文报告：分块表、每块推理耗时、校验结论 |
| `ep01_work\` | 中间产物：16kHz wav、whisper 转录缓存、逐块对齐 JSON |

缓存与续跑：同一期重跑会跳过已转录、已对齐的块；改了文稿或音频要加 `--force`。换新一期用新文件名即可，互不影响。

## 显存与速度预期

- Qwen 权重 1.84GB bf16，faster-whisper small float16 约 0.5GB，两者先后加载不同时占满；RTX 3060 12GB 容量足够。峰值显存未实测（GPU 路径未在真机验证，见文首说明）。
- CPU 参考值（已实测）：20 分 53 秒音频，whisper small 定位约 4 分钟，Qwen 推理合计约 17.7 分钟。GPU 速度以你首次运行日志为准，报告 `ep01.report.md` 里有每块推理秒数和 RTF。

## 常见故障排查

**GPU 不可见 / 日志打印 "no CUDA device visible, falling back to CPU"**
先跑文首的 `docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi`。失败就更新 NVIDIA 驱动、确认 Docker Desktop 是 WSL2 后端并已重启。想强制暴露问题用 `--device cuda`，会直接报错而不是悄悄降级。

**模型下载失败或极慢**
Qwen 权重切 `MODEL_SOURCE=modelscope`；faster-whisper 在 `.env` 里设 `HF_ENDPOINT=https://hf-mirror.com`。下载到一半中断直接重跑，会续传。也可以手动把权重放进 `models\Qwen3-ForcedAligner-0.6B\`（含 `model.safetensors` 等文件），程序检测到本地目录就不再下载。

**文稿和音频不对应**
日志 `[plan] exact matched` 低于 50% 会打印警告。常见原因：文稿是改稿前版本、音频多了一段片头/广告、集数对错。先核对再跑；片头音乐长的话，把音频裁掉片头或把片头文案补进文稿开头。

**显存不足（OOM）**
3060 12GB 跑这个模型正常不会 OOM；若同时开着 ComfyUI 等占显存的程序，先关掉或加 `--device cpu` 降级（慢但能跑完）。whisper 定位阶段 OOM 可换更小模型 `--whisper-model base`。

**输出目录写不进去**
确认 `output\`、`models\` 不是只读、没被同步软件锁定；容器默认 root 运行一般不会有权限问题，若你改了 compose 的 `user:` 先改回来。

**断行有个词老被拆开**
在 `src/align.py` 的 `JIEBA_CUSTOM_WORDS` 里加这个词（简体写法），重建镜像 `docker compose build` 后用 `--rebreak` 秒级重断行，不用重跑对齐。

## 自检（可选）

```powershell
docker compose run --rm --entrypoint python aligner -m unittest discover -s tests -v
```

12 个断行单元测试应全部通过。

## 版本说明

钉死到已验证版本：qwen-asr 0.0.6、faster-whisper 1.2.1、jieba 0.42.1、zhconv 1.4.3、modelscope 1.40.3；torch 2.8.0 由基础镜像提供（验证环境是 2.8.0+cpu，镜像是 2.8.0+cu128）。升级任何一项前，先用一期真实音频复测再替换。

## 许可证与第三方组件

本仓库自有代码使用 MIT License，见 `LICENSE`。第三方库、模型权重、FFmpeg 与 Docker 基础镜像不随本仓库打包，分别遵循其自身许可证，详见 `THIRD_PARTY_NOTICES.md`。模型权重在首次运行时从官方源下载到本地 `models/`，请在使用或再分发前阅读对应模型页条款。

特别注意：`zhconv` 官方包元数据标注为 GPL-2.0-or-later。若你分发预构建 Docker 镜像或其他打包产物，而不是仅分发本仓库源码，需要自行评估并履行 GPL 等第三方许可证义务。
