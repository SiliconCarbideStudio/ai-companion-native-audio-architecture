# 给原生听觉 AI 伴侣直传「原声录音」：本地转码中枢、静音精裁防空烧、零破缓存字幕与三协议柔护栏架构分享

<p align="center">
  <img src="assets/native-audio-architecture-overview.png" alt="给原生听觉 AI 伴侣直传原声录音 · 全链路架构图" width="780" />
</p>

> **姐妹篇索引**：本仓库是上一篇 [**`ai-companion-voice-architecture`**（给无原生听觉模型装本地 STT + 环境声校准）](https://github.com/SiliconCarbideStudio/ai-companion-voice-architecture) 的正统下篇。  
> - **没有原生听觉的模型**（Claude、DeepSeek、纯文本/图文模型）→ 看上篇（STT 转文字 + CED 细微声响个人校准）。  
> - **自带原生听觉的多模态模型**（Gemini 原生多模态、GPT-audio、Qwen-Omni 等）→ 看本篇（**原声音频直传 + 可选短视频直传**）。
>
> **仓库目录速览**：核心脱敏参考源码已拆分为 7 份零宿主耦合文件，Python 文件均自带本地模拟演示与断言验证（可直接 `python3 src/<文件名>` 一键跑通）：
> - 媒体标准化转码与 TTL 清理 [`src/media_transcoder.py`](src/media_transcoder.py)
> - 浏览器 48kHz→16kHz 因果抗混叠重采样 + 2.0s 防底噪无限续命断句 [`src/streaming_vad_resampler.py`](src/streaming_vad_resampler.py)
> - 首尾静音精裁 + 句中超长死寂交叉淡化压缩 + 纯空白硬拦截 [`src/silence_trimmer.py`](src/silence_trimmer.py)
> - 模型模态推导 + 422 三键柔护栏 + 后台字幕双优先队列与零破缓存历史投影 [`src/modality_guard_and_caption.py`](src/modality_guard_and_caption.py)
> - 三协议原生音频/视频出站封装（Gemini / ACP / OpenAI）与字节预算防爆 [`src/protocol_adapters.py`](src/protocol_adapters.py)
> - 输出端零回执流式 `〔说〕` + 链式 FIFO 防乱序 + `tts_epoch` 代数锁 [`src/say_fifo_stream.py`](src/say_fifo_stream.py)
> - 浏览器同源静态 AudioWorklet（过严格 CSP + 物理三锁关麦接入指南）[`src/pcm-capture-worklet.js`](src/pcm-capture-worklet.js)
> - 原生听觉模型通用提示词模板 [`prompts/native-audio-rules-template.md`](prompts/native-audio-rules-template.md)

这是一套为**具备原生听觉（及多模态视频理解）能力的大模型**打造的**原声音频直传（+ 可选短视频直传）语音交互与工程治理架构**。

它能实现的实际效果是：**不用再把你的声音费劲拆成“文字转写 + 环境声分类词”，而是把你说话时的停顿、尾音发抖、笑声、叹气、哭腔、贴近话筒的低语与周围环境声，以极轻量的 64 kbps MP3 原声直接送进模型的耳朵**；同时补齐真机跑通必须解决的全套硬核防线——**挂在标准聊天消息树上的实时通话、按住发语音条/短视频条、通话与语音条双通道静音精裁（杜绝几十秒空白音烧 Token）、点「关麦」物理三锁死不断连秒恢复、不破坏 Prompt Cache 的后台本地字幕留档、防撞 HTTP 400 的三键柔护栏，以及输出端省整整一轮读缓存的零回执流式 `〔说〕` 播报**。

> [!NOTE]
> **写给人，也刻意写给你的 AI 助手**：我们自己的线上系统运行在自建的「本地聊天网关 + 本地总控台」上，但**大家手头没有这套网关和总控台完全没关系**。下面第二节会先把「网关」和「总控台」到底是什么、怎么拆成 5 个极简接口边界讲透——你可以直接把整篇 README 和 `src/` 源码喂给你的 AI 助手，让它按你自己的后端/反代/网页框架完整复刻。

---

## 一、先讲思路：为什么原生听觉模型彻底改变了语音架构？

### 1.1 上篇（Mode A · STT 转文字）vs 本篇（Mode B · 原音直传）

如果你用的是 Claude、DeepSeek 这类听不懂音频的模型，只能走上篇的 **Mode A（STT 路线）**：本地跑 ASR 把说话转成字，再拿 CED 527 类音频模型做个人校准，把水流声、轻吟、急促呼吸翻译成氛围文字喂给 AI。

但如果你的 AI 伴侣跑在 **Gemini 原生多模态、GPT-audio、Qwen-Omni** 这类自带听觉编码器的模型上，继续做复杂的 STT + 环境声校准就完全绕远路了——**直接把原声录音喂给它，它自己就能听懂语气、撒娇、委屈、停顿、笑声和环境声，信息零损失！**

而且从成本看，原音直传远比大多数人想象得便宜：
- 以 Gemini 原生多模态口径为例：**音频仅约 `32 tokens / 秒`**（整整 1 分钟语音不到 `2,000 tokens`，比一篇长文本还便宜）；
- 即使顺手打开可选的**短视频直传**，压到 `480p / 3 fps` 后也仅约 **`100 tokens / 秒`**（15 秒短视频 ≈ `1,500 tokens`）。

### 1.2 先祛魅：直接发原音，是不是“录个文件 POST 给模型”就完事了？

**真在手机和电脑上跑几天就会发现：如果只是裸发录音文件，很快就会撞上 6 个致命痛点：**

1. **格式碎片化必炸 HTTP 400**：iPhone Safari 录出来是 `48kHz / audio/mp4 (m4a)`，桌面 Chrome 是 `webm/opus`，实时通话是裸 PCM16；而 OpenAI `input_audio` 严格只认 `mp3` 或 `wav`，视频随便一拍 1080p 60fps 动辄几十 MB 直接撑爆单帧限制。
2. **几十秒超长空白音空烧 Token & 点了关麦还在录（线上真实踩出的大坑！）**：
   - 实时通话若后端另攒裸缓冲区或前端写抢跑提交定时器，开麦干等的 30~70 秒纯空气会被原封不动打包发出去；说完话时轻微呼吸/被子摩擦不断重置倒计时导致永远不自动断句；普通按住录语音条忘点停止空放几十秒也全按秒吃钱。
   - 点界面「关麦」若只改一个前端状态或只发异步 HTTP 而不物理关闭 `micTrack.enabled` + 后端入口硬拒收，用户以为关麦了，后台其实还在继续录！
3. **一不小心就会炸掉整窗 Prompt Cache**：很多教程会教你“隔几轮把历史录音删掉换成文字省 Token”——**这是巨坑！** 只要改了历史前文的字节，整窗 Prompt Cache 当场全炸，重新灌一遍 10 万 Token 缓存花的钱远超留着那几百 Token 的录音。
4. **发出去的语音没法搜、切模型就“失忆”**：如果只存音频文件不留文字，过几天你想搜“上次聊到某件事是哪条语音”根本搜不到；而且一旦你在同一窗口临时切去 Claude / DeepSeek（纯文本模型），历史音频全发不出去，模型瞬间丢掉那几轮记忆。
5. **切到纯文本模型时直接撞 400 报错**：日常经常在不同模型间切换，拨片还停在“原音直传”时随手发一条语音给纯文本模型，如果没做能力拦截，要么静默吞掉你的话，要么直接报红炸请求。
6. **真机收放回声与 iPhone Safari 锁麦地狱**：iPhone Safari 17+ 只要音频会话顺序错一步就会直接把麦克风锁死；打开浏览器自带 `echoCancellation` 又会把 ElevenLabs 外放音质毁成听筒哑巴声；输出端并发流式 TTS 不加顺序门控，短句还会反超长句抢播。

### 1.3 我们打磨出来的 6 条核心设计原则

整套原音直传架构的每一行代码，都是围绕这 6 条原则长出来的：

1. **输入走原生原音，输出仍走「零回执流式 `〔说〕` + 定制 TTS」**：听觉吃原生多模态红利，发声依然保留你最爱的定制音色（ElevenLabs / GPT-SoVITS / GOVE）与省整整 1 轮读缓存的流式拦截。
2. **依然长在标准聊天消息树上（不做割裂的电话页）**：实时通话切出的每段原音、按住录的每条语音/短视频，全部作为标准 `user` 附件消息进对话树。思考块、工具调用、编辑、重 roll、切分支 100% 共存。
3. **拨片显式双路切换，零黑盒猜测**：提供清晰的主模式拨片 **`[A 转文字 | B 原生直传]`**，以及独立的正交副开关（`附带短视频`、`后台本地字幕`、`收音端`、`放音端`），拨哪边严格走哪条路。
4. **发包前必过「静音精裁 + 64 kbps MP3 黄金规格」**：无论实时通话还是普通语音条，发给模型前统一剥离超长首尾空白、温和压缩句中超长死寂、硬拦截纯空白误触，再经 `ffmpeg` 压成 `16 kHz` 单声道 `64 kbps MP3`（约 `8 KB/s`，1 分钟才 `~480 KB`），细节全保留且三协议通吃。
5. **后台本地字幕「三不原则」：零等待、不污染热窗、跨模型自动顶班**：发原音时不等转写直接发给模型；后台用本地小 ASR 悄悄转一份 `local_caption` 存库，专供前端折叠回看与 FTS5 搜索；**发给原生模型的热窗绝不拼入字幕**，仅在切纯文本模型或用户手动排除录音时才自动抬升为替身。
6. **前置柔护栏绝不盲发 400 + 关麦物理三锁死**：发之前校验目标模型原生输入模态，不支持立刻弹三键柔护栏绝不丢录音；点「关麦」同步锁死浏览器硬件轨、采集回调与服务端入口，同时保持 WS 不断连实现秒级恢复。

---

## 二、整体架构：先说清楚「我们的网关与总控台」是什么，再看全链路

### 2.1 给没有这套系统的读者：我们的「网关」和「总控台」到底是什么？

因为很多人没有看过我们的底层工程，这里先用最直白的话拆清楚我们系统的两个核心角色，方便你映射到自己的技术栈：

- **本地聊天网关（Gateway）**：就是夹在「你的聊天网页」和「各家大模型 API / CLI」之间的一层自建后端服务。它负责保存聊天记录（SQLite + FTS5 全文索引）、管理附件文件、维护历史分支/重 roll、保护上游 Prompt Cache 不被破坏，并把同一份对话翻译成不同模型协议（Google Gemini / OpenAI / Anthropic / 原生多模态代理）发出去。
- **本地总控台（Console）**：就是一台专门管现实世界外设的独立本地服务（在我们的系统里统一托管麦克风、扬声器、TTS、摄像头、蓝牙传感器等）。在语音场景下，你完全可以把它理解成一台黑盒**「本地音频与转码中枢」**——负责把浏览器或电脑麦克风采来的原始声音降采样、防底噪切句、首尾静音精裁、`ffmpeg` 标准化转码、后台低优先级转字幕，以及接住模型吐出的 `〔说〕` 去调流式 TTS 播放。

> **关键结论**：你**完全不需要**照搬我们整套大系统！哪怕你手里只是一个极简 FastAPI/Node 后端 + 自建聊天网页，只要补上下面表里的 **5 个极简接口边界**，就能把整套原音直传架构 100% 跑通。

| 接口边界 | 归属层 | 负责什么 | 自己复刻时的最小实现方式 |
| :--- | :--- | :--- | :--- |
| **1. 实时收音上行口** (`WS /voice/input`) | 总控台（音频中枢） | 接收浏览器 AudioWorklet 推来的原始 PCM16 流（首帧 `hello` 协商采样率，适配 iPhone `48kHz`），单源 `TurnTracker`（`1.2s` 预卷 / `2.0s` 停顿切句 / 防呼吸续命）+ `trim_pcm16_silence` 首尾精裁后转 `64k MP3` 回传 `heard_media`；支持不断连 `mute_state` 物理锁麦。 | 若暂时只做“按住发语音条”不做免提实时通话，**此口可先跳过**，直接用接口 2 即可跑通 80% 体验。 |
| **2. 媒体精裁、转码与降级口** (`POST /voice/trim-clip`, `/transcode-media`, `/fallback-transcribe`) | 总控台（音频中枢） | `/trim-clip` 给普通录语音条做首尾静音精裁与纯空白拦截；`/transcode-media` 经 `ffmpeg` 转 64k MP3 / 480p 3fps MP4；遇纯文本模型柔护栏时 `/fallback-transcribe` 借道本地 ASR 转文字（短视频顺手抽 3~5 帧 JPEG 关键帧）。 | 直接复用本仓库 [`src/silence_trimmer.py`](src/silence_trimmer.py) 与 [`src/media_transcoder.py`](src/media_transcoder.py) 挂成 HTTP 路由。 |
| **3. 附件存取与字幕回填口** (`POST/GET /attachments` & `PATCH /messages/{id}/local-caption`) | 网关（聊天宿主） | 按 SHA-256 落盘录音/视频（下载必须支持 `HEAD` 与 `Range 206` 兼容 iPhone 播放器）；接收后台异步回填的 `local_caption` 写入消息扩展字段并更新 FTS5 索引。 | 任何支持文件上传的后端都能 30 行实现；**切记别把 `local_caption` 混进热窗发送给原生听觉模型**。 |
| **4. 模态守卫与协议出站口** (`TurnRouter` + `ProtocolAdapter`) | 网关（聊天宿主） | 发模型前校验 `input_modalities`（不支持返 `422` 弹三键柔护栏）；把标准附件按目标协议封装为 `inlineData` / `audio` / `input_audio` 并严控单请求字节预算。 | 直接复用本仓库 [`src/modality_guard_and_caption.py`](src/modality_guard_and_caption.py) 与 [`src/protocol_adapters.py`](src/protocol_adapters.py)。 |
| **5. 朗读与控制下行口** (`WS /speaker/ws`) | 总控台（音频中枢） | 接收网关流式拦截出的 `〔说〕` 文本，按链式 FIFO 调流式 TTS 边下边播并归档 `.mp3`；向所有前端广播 `say_clip`、`tts_stop`（插话打断）与 `mouth.playing_state`（跨端防串麦）。 | 直接复用本仓库 [`src/say_fifo_stream.py`](src/say_fifo_stream.py)；仅手机端播音时无需部署宿主机 `ffplay`。 |

### 2.2 端到端数据流图（供人类速览，也供纯文本 AI 精准解析）

```mermaid
flowchart LR
    subgraph CAPTURE["1. 双姿势采集端 (手机 Safari HTTPS / 桌面 / 主机 PipeWire)"]
        CALL["免提实时通话 (静态 AudioWorklet -> PCM16 WS · 物理三锁关麦)"]
        CLIP["按住发语音条 / 短视频条 (MediaRecorder 分片录制)"]
    end

    subgraph CONSOLE["2. 本地音频与转码中枢 (总控台)"]
        RS["因果重采样 (48k->16k) + VAD 单源切句 (1.2s预卷 / 2.0s停顿 / 防呼吸续命)"]
        TRIM["首尾静音精裁 (独立 ONNX VAD · 护起音/去拖尾 · >2.5s压0.8s · <0.25s空白拦截)"]
        FF["ffmpeg 标准化 (64k MP3 <=120s / 480p 3fps MP4 <=30s)"]
        BG["低优先级本地 ASR 队列 (priority=1 单并发 / >25s 谷点切片)"]
    end

    subgraph GATEWAY["3. 聊天网关与历史投影层"]
        GUARD{"目标模型支持 audio/video?"}
        FALLBACK["HTTP 422 三键柔护栏 (借道转字+抽帧 / 切 Mode A / 换模型)"]
        PROJ["零破缓存投影: 热窗发原音不拼字幕 | 冷切/排除自动升格字幕"]
        PROTO["三协议适配 (Gemini inlineData / ACP audio+resource / OpenAI input_audio)"]
    end

    subgraph OUT["4. 原生模型与零回执发声闭环"]
        LLM["原生多模态大模型 (直接听见语气/叹气/笑声/环境声)"]
        SAY["流式拦截行首 〔说〕 (排代码/引用块) -> 链式 FIFO + tts_epoch"]
        SPK["手机唯一 audio / 主机唯一 ffplay (半双工 + 0.4s 尾保护)"]
    end

    CALL -- "PCM流 + hello(sampleRate) + mute_state" --> RS
    RS -- "完整原音段" --> TRIM
    CLIP -- "音频经 /voice/trim-clip" --> TRIM
    CLIP -- "短视频直进转码" --> FF
    TRIM -- "干净有效 PCM" --> FF
    FF -- "零等待直传 64k MP3/MP4" --> GUARD
    FF -. "后台异步提取 16k WAV" .-> BG
    BG -. "PATCH local_caption (仅回看与FTS5)" .-> PROJ
    GUARD -- "不支持" --> FALLBACK
    GUARD -- "支持" --> PROJ
    PROJ --> PROTO
    PROTO --> LLM
    LLM -- "SSE 文本流 (1轮完结)" --> SAY
    SAY -- "边合成边播 + 归档 mp3" --> SPK
    SPK -. "播放门控 / 插话 hush" .-> CALL
```

### 2.3 三组一眼看懂的正交控制拨片（界面设计语言）

不要把开关揉成一团难以理解的“智能自动模式”，拆成 **3 组互不打架的正交开关**，用户和 AI 都绝不迷糊：

1. **主路由拨片（二选一）**：`A 转文字 (text_asr)` ｜ `B 原生直传 (native_av)`
2. **Mode B 专属副开关**：
   - `允许附带短视频片段`（默认关，打开后录音旁多一个「拍视频」键，默认前摄 480p 3fps 压成轻量 MP4 连真实音轨直发）；
   - `后台本地字幕留档`（默认开，不影响发送延迟，后台悄悄补上淡色折叠字幕和全文搜索索引）。
3. **收放设备拨片（彼此独立）**：
   - 收音端：`关 / 手机端 / 电脑端`（点「关」立即触发物理三锁死且保持 WS 不断连，再点「手机端」秒恢复）
   - 放音端：`关 / 手机端 / 电脑端`
   - 辅开关：`同房跨端静音`（默认开：电脑播音时自动闭手机麦防串音；戴耳机或分房时一键关）。

### 2.4 给 AI 复刻者的最小协议帧契约 & 端到端串联时序（零歧义照抄）

如果你把本仓库丢给自己的 AI 助手去复刻，下面这两张契约能让它 **0 猜测直接写通前后端联调**：

**① 两条核心 WebSocket 的最小消息帧格式**

```json
// ===== WS 1: /voice/input （浏览器 -> 本地音频中枢）=====
// 1. 建连后首帧握手（上报浏览器真实采样率、当前模式与初始麦目标）
{"type": "hello", "sampleRate": 48000, "voice_mode": "native_av", "mic_target": "phone", "bg_caption_enabled": true, "conv_id": "conv_01"}
// 2. 持续推送二进制帧：小端 Int16 单声道 PCM（每包 2048 采样 = 4096 字节，必须为偶数字节）
//    注意：前端严禁另写 1.x 秒静音抢跑 commit 定时器，后端严禁另养无上限裸 pcm_buffer！
// 3. 物理关麦 / 开麦轻量控制帧（原地切态不断连 WS，可选 flush_before_mute 吐完半句话再锁麦）
{"type": "mute_state", "muted": true, "flush_before_mute": false}
//    服务端回执：{"type": "mute_state_ack", "ok": true, "muted": true, "mic_target": "off"}
// 4. 手机端开始/结束播音时同步半双工门控状态
{"type": "playback_state", "playing": true, "speaker_device": "phone"}
// 5. 服务端 TurnTracker 停满 2.0s 自动切句 + trim_pcm16_silence 精裁后，Mode B 回传标准 64k MP3：
{"type": "heard_media", "ok": true, "kind": "audio", "mime_type": "audio/mpeg", "duration_seconds": 3.4, "data_base64": "<mp3_b64>"}
// 6. 手动 {"type": "commit"} 但当前静音或已关麦时，绝不发空音频，明确回：
{"type": "commit_empty", "ok": true, "skipped": true, "reason": "no_speech"}

// ===== WS 2: /speaker/ws （本地音频中枢 <-> 浏览器播放端）=====
// 1. 网关拦截到 〔说〕 并合成/归档完毕后，推送给前端挂回气泡并按序自动播报（多标签仅最后活跃端 play=true）：
{"type": "say_clip", "play": true, "speaker_target": "mobile", "clip": {"clip_id": "c1", "message_id": "m2", "segment_index": 0, "tts_epoch": 3, "audio_url": "/console/voice/2027-01-01_21-30-00.mp3"}}
// 2. 用户点「插话/闭嘴」或重 roll -> 前端发 {"type": "hush"} -> 服务端秒停播并广播新代数锁：
{"type": "tts_stop", "tts_epoch": 4, "reason": "user_barge_in"}
```

**② 一条原声语音从“开口”到“回复播报 + 后台补字幕”的 6 步精确时序**

1. **采集、精裁与转码**：
   - **免提通话**：走 `/voice/input` WS，由 `StreamingResampler16k` 降采 + 单源 `NativeAudioTurnTracker`（`1.2s` 预卷、`2.0s` 停顿切句、防呼吸续命）→ `trim_pcm16_silence` 首尾精裁（纯空白 `<0.25s` 直接丢弃）→ `ffmpeg` 转 **`16kHz 64kbps MP3`**；
   - **按住发语音条**：`MediaRecorder` 录完先调 `POST /voice/trim-clip` 走同一套 `trim_pcm16_silence` + 64k MP3 标准化（纯空白直接提示丢弃，接口波动时平滑降级传原音频不丢录音）。
2. **上传落盘**：前端把 64k MP3 上传到网关 `POST /attachments`（按 SHA-256 去重存盘，返回 `{id, url, duration_sec}`，下载口支持 `HEAD` + `Range 206`）。
3. **发消息与柔护栏检查**：前端携附件 ID 调 `POST /conversations/{id}/turns`；网关用 `validate_turn_media_modalities()` 校验目标模型能力——不支持直接返 `HTTP 422` 弹三键柔护栏，支持则立刻把用户消息落库。
4. **双轨并发（零等待直发 + 后台低优字幕）**：
   - **主轨**：网关按 `project_history_for_model()`（**热窗绝不塞 `local_caption`**）和 `protocol_adapters.py` 封包直发给原生多模态模型；
   - **副轨**：若开启后台字幕，异步把 16k WAV 投入 `PriorityAsrScheduler(priority=1)` 慢慢转写，完成后调 `PATCH /messages/{msg_id}/local-caption` 写库、刷 FTS5 并通过 SSE 推给前端气泡更新折叠字幕。
5. **零回执流式发声**：模型返回 SSE 文本流，网关/前端旁路跑 `SafeInlineSayStream` 截出行首 `〔说〕` → 经 `FifoPlaybackGate` 并发调流式 TTS 边合成边播 + 本地归档 `.mp3` → 经 `/speaker/ws` 把 `say_clip` 挂回该条回复卡片供日后无限重播。
6. **防回声、物理关麦与插话**：播音期间自动门控麦克风 + 播完留 `0.4s` 尾保护；点「关麦」同步执行物理三锁死不断连，再点「开麦」秒恢复；点「插话/闭嘴」触发 `hush` 递增 `tts_epoch` 秒停播。

---

## 三、三大核心工程突破（为什么这样设计最稳、最省钱？）

<p align="center">
  <img src="assets/native-audio-highlights-comparison.png" alt="三大工程突破：Mode A/B 选型、零破缓存字幕与 422 护栏、真机防空白与物理三锁关麦闭环" width="780" />
</p>

### 3.1 突破一：黄金转码规格 + 三协议适配与 422 三键柔护栏

#### 1) 为什么定死「16kHz 单声道 64 kbps MP3」和「480p 3fps MP4」？

| 媒体类型 | 标准化规格 | 实测体积与成本 | 为什么选这组参数 |
| :--- | :--- | :--- | :--- |
| **原声语音（主线）** | 经静音精裁后压为 `16 kHz` 单声道、`64 kbps MP3`（`libmp3lame`），硬限 **120 秒** | **~8 KB/s**（1 分钟 ≈ 480 KB），约 **32 tok/s** | 比无损 WAV（32 KB/s）小 4 倍，人声情绪/呼吸/哭腔/轻声细节毫发无损，且 **100% 通吃 Gemini / ACP / OpenAI `input_audio`**（解决 OpenAI 拒收 `m4a`/`webm` 的硬坑）。 |
| **短视频（可选扩展）** | `H.264 480p`、`3 fps`、CRF 28、`AAC 64k`、`-movflags +faststart`，硬限 **30 秒 / 18 MB** | ~150–300 KB/s（15 秒 ≈ 2.5–4 MB），约 **100 tok/s** | 大多数原生多模态模型内部默认按 ~1 FPS 抽帧，直接传手机原片 1080p 60fps 纯属浪费带宽和撞帧上限；`+faststart` 让浏览器 `<video>` 秒开起播。 |

#### 2) 三大上游协议的精确出站差异（踩坑实测整理）

完整可直接复制的封装代码见 [`src/protocol_adapters.py`](src/protocol_adapters.py)：

| 上游协议类型 | 原生音频块格式 | 原生视频块格式 | 必须守住的硬边界 |
| :--- | :--- | :--- | :--- |
| **Google Gemini 官方协议**（`google-generative-ai`） | `{"inlineData": {"mimeType": "audio/mpeg", "data": "<b64>"}}` | `{"inlineData": {"mimeType": "video/mp4", "data": "<b64>"}}` | 最省心，图文音视频 PDF 全走 `contents[].parts[].inlineData`。 |
| **ACP 原生多模态通道**（有状态会话代理） | `{"type": "audio", "mimeType": "audio/mpeg", "data": "<b64>"}` | `{"type": "resource", "resource": {"uri": "attachment://<name>.mp4", "mimeType": "video/mp4", "blob": "<b64>"}}` | **两个隐形坑**：① 视频 `uri` 必须保留 `.mp4` 扩展名在末尾（清洗中文名时别把后缀切丢）；② 单帧上限 64 MiB，计入 base64 +33% 膨胀，本地必须前置卡死 **45 MiB** 原始水线。 |
| **OpenAI 兼容协议**（`gpt-audio` / 兼容中转） | `{"type": "input_audio", "input_audio": {"data": "<b64>", "format": "mp3"}}` | 仅显式开启兼容中转时走 `video_url`（默认严关） | **两个隐形坑**：① `input_audio.format` 严格只认 `mp3` 或 `wav`；② 无状态 HTTP 每轮要重发历史媒体，必须加 **32 MiB 单请求历史媒体字节预算** 防 OOM/413。 |

> **零侵入代理层黑科技（哨兵展开）**：如果你底层用的是不认音频块的第三方开源 SDK / Agent 框架，不想去魔改 `node_modules`，可以让上层在文本里塞一段确定性占位哨兵 `<<NATIVE_MEDIA:id:name>>`，再由本地 HTTP 出站代理拦截请求体原位展开成原生 `inlineData` / `input_audio` 块（详见 `protocol_adapters.py` 里的 `expand_sentinels_in_proxy_body`）。

#### 3) 防撞 400 的「三键柔护栏」

前后端共用同一套确定性能力推导表（`infer_model_input_modalities`）：当开关拨在 Mode B，但当前对话窗口切成了 Claude、DeepSeek 或 Codex 这类不支持原生音视频的模型时：
- **前端**在录完语音条或点发送瞬间拦截，**后端**做二次硬兜底返回结构化 `HTTP 422 (media_modality_unsupported)`；
- 界面亮起温和提示条，提供 **3 个一键出口**：
  1. **【本轮转文字发送】**：不改你的 Mode B 拨片，仅把这一条语音单次借道本地 ASR 转成文字发出；**如果是短视频，顺手用 `ffmpeg` 均匀抽 3~5 帧 JPEG 关键帧 + 音轨转文字，直接发给能看图的 Claude/GPT！**
  2. **【切回 Mode A】**：顺手把主模式拨回转文字。
  3. **【换多模态模型】**：打开模型选择器并自动高亮支持原生听觉/视频的模型。

---

### 3.2 突破二：Prompt Cache 命脉治理 ×「后台本地字幕（`local_caption`）」零污染双轨

这是整套架构里**最反直觉、也最值钱**的设计决策（完整可运行代码见 [`src/modality_guard_and_caption.py`](src/modality_guard_and_caption.py)）：

1. **铁律：严禁为了省几十个 Token 定时把历史录音删掉换成文字！**
   - 前缀哪怕改一个字节，整段长对话的 Prompt Cache 就会当场失效；重建 10 万 Token 缓存的费用是留着原声的几十倍。
   - **正确做法**：
     - **有状态通道**（如服务端持久化上下文的多模态会话）：热续聊每轮只发最新一条，历史录音零重复带宽、天然吃缓存；
     - **无状态 HTTP 通道**：热窗内原样保留吃 90%+ 缓存折扣；只在**用户主动点某条消息上的「排除此语音/视频」**（弹出缓存变更确认框后）或**触发 32 MiB 单请求上限**时，才移除旧媒体。
2. **后台本地字幕留档（`local_caption`）如何做到“既可回看搜索、又零污染热窗”？**
   - Mode B 发出原音或短视频的瞬间，**零等待直接送往多模态模型**；
   - 同时在后台提取 `16 kHz` WAV，塞进本地 CPU 轻量 ASR（如 `Qwen3-ASR-0.6B` + `SenseVoice ONNX` 兜底）的**双优先级队列**：
     - **前台任务（`priority = 0`）**：Mode A 实时说话、柔护栏单次借道转文字，永远插队优先执行；
     - **后台字幕（`priority = 1`）**：严格 `Semaphore(1)` 单并发排队，绝不把单路 CPU 占满饿死前台说话；
     - **长录音防幻觉切片**：超过 25 秒的录音自动在中间 60% 区间找最安静的 0.1s 能量谷点递归切段，分段转写再拼接（彻底解决小参数 ASR 遇 60~120 秒长音频尾部复读/截断问题）。
   - 转出的字幕回填到消息的 `extras.local_caption`，同步写入 **SQLite FTS5 全文检索表**，并在前端语音条下方显示为淡色折叠条「`本地字幕，仅回看与搜索`」。
   - **核心读取规则（写死在历史投影层）**：
     - 发给**原生听觉模型热窗** → **绝对不拼入 `local_caption`**（不干扰模型听语气、不付双份 Token、不破坏前文缓存字节）；
     - **切到纯文本模型冷重播**，或**用户手动排除了该段录音** → 历史投影层自动将原音附件剥离，并用 `[语音本地字幕：...]` 无缝顶替，做到**换模型零失忆**！

---

### 3.3 突破三：真机防超长空白 × 物理三锁关麦 × 双端防回声 & 零回执发声闭环

#### 1) 两个真实线上血泪大坑与根治方案（实机踩坑复盘）

**真坑 A：为什么发出去的语音经常带几十秒超长空白、甚至说完话卡住永远不断句？**

我们实测上线初期抓包发现，一段 73 秒的实时语音里，前 71 秒竟然全是纯空气！排查到底挖出 **3 个叠在一起的罪魁祸首**：
1. **后端另攒裸缓冲区 + 前端抢跑定时器**：早期 WS 服务里开麦第一毫秒就往一个无上限裸 `pcm_buffer` 里攒空气，同时前端又写了个 `1.1s` 静音自动发 `commit` 的定时器（比后端切句快！）。结果刚停 1.1 秒前端就抢跑发 `commit`，后端把没裁剪的整段裸缓冲（连带开口前干等 30~70 秒的空气！）原封不动压成超长 MP3 发了出去；
2. **轻微呼吸/被子摩擦无限续命**：早期把轻微底噪波动（`RMS > 0.01`，翻身、均匀呼吸、衣服蹭麦都能达到）跟真人说话当成同级，不断重置停顿倒计时，导致人明明说完了，只要房间里每隔一秒有一点微响就一直不收尾，逼得只能手点关麦；
3. **发包前没有首尾静音精裁**：无论是通话还是普通「开始录音 → 发送语音」录语音条，转 MP3 前都没做首尾空白裁剪，录完忘关麦空放 20 秒全按秒烧原生音频 Token。

**4 层全堵死方案**（完整可运行代码见 [`src/streaming_vad_resampler.py`](src/streaming_vad_resampler.py) 与 [`src/silence_trimmer.py`](src/silence_trimmer.py)）：
- **砍掉裸 `pcm_buffer` 与前端抢跑定时器**：统一由后端 `NativeAudioTurnTracker` 单源管理，未开口时永远只保留 `1.2s` 环形预卷（干等半小时也 0 秒多余空气混入）；未开口时点挂断或切录音直接丢弃，绝不推空音频。
- **说完满 `2.0s` 干脆自动断句 + 防底噪无限续命**：分级能量门限 + 连续帧去毛刺（普通微响需连续 `>= 2` 帧过 3× 底噪且 `> 0.016`；强非人声如大笑/明显叹气需连续 `>= 3` 帧过 4.5× 底噪且 `> 0.035`），且轻度非人声续命硬封顶在最近真实人声后 `3.5s`（`MAX_NON_SPEECH_TAIL_SEC`），彻底治好被子摩擦/呼吸吊死断句。
- **通话 & 普通语音条通吃的「智能首尾静音精裁 + 句中压缩」**：发包前用**全新独立的 Silero VAD ONNX 实例**（**绝不复用或污染**流式 `TurnTracker` 的隐状态！）联合自适应底噪扫描：开头保留起音过渡 `lead_pad_sec`（线上默认 `1.00s` 稳护轻声字头与轻吸气，可按需调至 `0.25s~1.00s`）、结尾保留 `0.30s` 自然余韵（干净切掉长空等和 `2.0s` 断句尾巴）；句中 `> 2.5s` 超长发呆死寂经 **10ms 线性交叉淡入淡出** 温和压缩至 `0.80s`，正常 `< 2.5s` 思考停顿、笑声与叹气 100% 保留。
- **纯空白/误触硬拦截**：有效发声累计 `< 0.25s` 直接丢弃 0 发送。实测对照：开口干等 35s + 说话 2.5s + 停顿 2.0s → 精裁后仅剩 3 秒多干净音频；普通录语音条空等 15s + 说话 3s + 忘关麦空放 20s（原长 38.02s）→ 自动裁成 3.78s 干净语音条！

---

**真坑 B：为什么用户明明点了「关麦」，后台其实还在继续录音？**

排查发现：早期点「关麦」按钮只发了一条异步 HTTP 把配置改为 `mic_target = "off"`，前端既没有同步关闭浏览器硬件麦克风轨 `micTrack.enabled`、也没有在采集回调层拦帧；后端 `/voice/input` 收音循环同样漏校了 `mic_target != "phone"`（甚至一改通道代次还会误把 WebSocket 整条断开，导致再点开麦直接失效）。

**「物理三锁死 + 不断连秒恢复」标准写法**：
1. **锁 1（前端同步物理断轨 + 采集层零帧上行）**：点「关麦」**第一行同步**执行 `micTrack.enabled = false` 与 `userMuted = true`（绝不等待异步 HTTP 返回），AudioWorklet / ScriptProcessor 回调遇静音直接 `return` 零帧上行；若同时在录普通语音条自动收尾。
2. **锁 2（沿同条 WS 发轻量 `mute_state`，不断连）**：立即通过已连上的 `/voice/input` 发 `{"type": "mute_state", "muted": true}`，服务端回 `mute_state_ack` 并原地切态（**绝不踢断 WebSocket**）；若关麦前刚说到一半且有效人声 `>= 0.35s`，支持可选 `flush_before_mute` 优雅吐完最后一句再锁麦。
3. **锁 3（后端收音入口硬拒收）**：后端收到任何二进制 PCM 帧强制校验 `if playback_gated or is_muted() or mic_target != "phone"` → 100% 丢弃、清空 `resampler` 与 `turn_tracker` 状态并回 `{"type": "vad", "speech": false, "muted": true}`。再次点「开麦」时同步恢复 `micTrack.enabled = true` + 同条 WS 发 `muted: false`，无需挂断重拨秒级续采！

```ts
// 点「关麦 / 开麦」同步三锁死参考写法（绝不等异步 HTTP，绝不断开 WebSocket）
function setMicMuted(muted: boolean) {
  // 锁 1：第一行同步切换浏览器物理轨与采集门控，关麦期间 0 帧上行
  capturePipeline.setUserMuted(muted); // 内部同步置 micTrack.enabled = !muted + worklet.port.postMessage({type:'pause', paused:muted})
  // 锁 2：沿同一条已建连 WebSocket 通知服务端原地切态（服务端锁 3 硬拒收所有非激活麦二进制帧）
  sendVoiceJson({ type: 'mute_state', muted });
  // 最后再异步同步持久化配置（即便网络抖动，物理轨也已 100% 锁死）
  void api.setConsoleVoiceMode({ mic_target: muted ? 'off' : 'phone' }).catch(() => {});
}
```

#### 2) 真机踩出来的「回声消除 & 防自听」矩阵

| 端侧环境 | 实测痛点 | 正确工程方案 |
| :--- | :--- | :--- |
| **Linux 桌面主机端** | 电脑喇叭外放 + 电脑麦收音会无限循环“自己听自己”；老方案养两个 `ffplay` 互相抢麦打架。 | ① 用 PipeWire 的 `libpipewire-module-echo-cancel` 设 **`monitor.mode: True`**（只建虚拟录音源，**不建** `echo-cancel-sink`），实现真全双工随时插话；拔插耳机/音箱自动检测默认 sink 变更并重建或平滑降级半双工。<br>② 全系统只保留**唯一流式 `ffplay` 播放器**，播完 `finally` 里**严禁立刻解静音**，必须强制保留 **0.4 秒尾静音保护**防房间余震回麦。 |
| **iPhone Safari / 手机网页端** | ① iOS 17+ 先切 `audioSession = 'playback'` 会直接锁死麦克风；<br>② 开启浏览器 `echoCancellation: true` 会触发 iOS 切入低音质听筒通话模式，毁掉 ElevenLabs 音质；<br>③ 严格 CSP `script-src 'self'` 直接拦死 Blob URL Worklet；<br>④ 音频采样率常为 `48kHz / 44.1kHz`。 | ① 在点击通话/录音的**同步手势栈最开头**（0 `setTimeout`）设 `navigator.audioSession.type = 'play-and-record'` → 立刻调 `getUserMedia({ audio: true })` → 同步建 `AudioContext` + 播 0.1s 静音 WAV 解锁唯一复用 `<audio>` 节点；<br>② 默认关闭 `echoCancellation` 保外放高音质，改用**前端播音强门控半双工（播音时停推 PCM + 400ms 尾保护）+ 大号「插话/闭嘴」键（毫秒停播 + 递增 `tts_epoch` + 立刻开麦）+ `WakeLock` 防锁屏**；<br>③ Worklet 必须放同源静态文件 [`src/pcm-capture-worklet.js`](src/pcm-capture-worklet.js)，且加 **1.25s 无帧自动回落 `ScriptProcessorNode`** + `track.onmute`（监听来电/锁屏/Siri）+ 全零帧静默告警（`peak < 8`）；<br>④ WS 握手带真实 `audioCtx.sampleRate`，服务端跑因果 overlap-save [`StreamingResampler16k`](src/streaming_vad_resampler.py) 降到 16kHz。 |
| **跨端同房场景**（电脑播音 + 手机开麦） | 电脑喇叭声音飘进手机麦形成跨设备回声。 | 总控台广播 `mouth.playing_state`，开启「同房跨端静音」时另一端自动门控闭麦，且按设备源（`computer` / `phone`）**分源记录静音计时**，手机断连绝不误砍电脑静音，也绝不覆写用户的手动闭麦。 |

**iPhone Safari 点击通话按钮的「同步手势保命顺序」参考片段（切勿在前面加 `await` 或 `setTimeout`）**：

```ts
async function startCallOnUserClick() {
  // 1) 同步手势最首位：先切 play-and-record（iOS 17+ 切 playback 会彻底锁死麦克风！）
  const nav = navigator as Navigator & { audioSession?: { type: string } };
  if (nav.audioSession) nav.audioSession.type = 'play-and-record';

  // 2) 同步发起最简 getUserMedia（默认不强开 echoCancellation，护住外放 TTS 音质）
  const streamPromise = navigator.mediaDevices.getUserMedia({ audio: true, video: false });

  // 3) 同步创建 AudioContext + 用 0.1s 静音 WAV 解锁页面唯一共享 <audio> 节点
  const ctx = new AudioContext();
  void ctx.resume().catch(() => {});
  unlockSharedAudioWithSilentWav();

  const stream = await streamPromise;
  // 4) 建连 /voice/input 并上报真实 ctx.sampleRate（iPhone 常为 48000 / 44100）
  // 5) 装载同源静态 /worklets/pcm-capture-worklet.js（若 1.25s 无帧自动回落 ScriptProcessorNode）
}
```

#### 3) 输出端「零回执流式 `〔说〕`」的 3 项生产级加固

延续上篇“正文行首写 `〔说〕...` 当场流式触发 TTS、**不走工具回执、省掉一整轮读缓存**”的核心红利，本篇配套代码 [`src/say_fifo_stream.py`](src/say_fifo_stream.py) 补齐了 3 个线上实战加固：
1. **围栏代码与引用块屏蔽**：追踪 Markdown 变长围栏（```` ``` ```` / ````` ```` ````` / `~~~`）与 `>` 引用行，AI 写代码示例或引用历史时绝不误把 `〔说〕` 念出来（思考块同样绝不喂入）。
2. **严格链式 `FifoPlaybackGate` 防乱序**：同一回复连续多句 `〔说〕` 并发调云端流式 TTS 时，即使第 2 句（短句）比第 1 句（长句）先合成完，也会在队列门前安静等待，严格按 `0 → 1 → 2` 顺序播报。
3. **`tts_epoch` 代数锁 + 手动插话半截留档**：点「插话/闭嘴」或重 roll 时瞬间递增 `tts_epoch` 停播一切迟到片段；如果是重 roll 或切换角色，旧残块直接丢弃；如果是通话中**手动插话**，已下完的半截音频仍静默落盘挂回消息气泡，方便事后手动重听。

---

## 四、通用提示词模板怎么写？（为什么比 STT 路线清爽得多）

完整脱敏模板保存在 [`prompts/native-audio-rules-template.md`](prompts/native-audio-rules-template.md)。核心要点只有 3 句：
1. **日常系统说明（固定不变，零破缓存）**：简短说明“对方有时会直接发原声语音/短视频，你会直接听见真实语气和环境声，自然回应即可”，再接上标准的 `〔说〕` 说话规则（无 Markdown、无第三人称旁白、可选 ElevenLabs 方括号音效标签）。
2. **通话模式中途提示（仅切换后首轮注入一次，零破缓存）**：通知模型“进入原声语音通话模式，把要开口说的话写在 `〔说〕` 后面”，挂断时再补一句切回日常。
3. **跨模型降级自动替身**：模型侧无需操心，网关切到纯文本模型时自动把历史录音替成 `[语音本地字幕：...]`。

---

## 五、三种落地路线对照（诚实讲门槛，丰俭由人）

| 路线 | 你需要准备什么 | 能跑通的完整度 | 适合谁 |
| :--- | :--- | :--- | :--- |
| **路线 A · 极简起步：按住发语音条 + 现成 Gemini API**（最易落地！） | 任意网页前端（`MediaRecorder`）+ 50 行后端转发 + 系统 `ffmpeg`（复用 `silence_trimmer.py` + `media_transcoder.py` + `protocol_adapters.py`） | **80% 核心听觉红利**：按住说话自动去首尾空白 + 64k MP3 直传 Gemini/GPT-audio、无限重听、可选短视频，不需要跑任何本地 AI 模型！ | **强烈推荐新手第一站！** 零本地算力门槛，连旧电脑和本地 ASR 都不必装就能先让 AI 伴侣听见你的真实声音。 |
| **路线 B · 家里常驻旧电脑 + 自建前端（完整双路闭环）** | 旧电脑（纯 CPU 即可）+ `ffmpeg` + Silero VAD + 轻量本地 ASR（仅用于后台字幕和柔护栏）+ Tailscale HTTPS | **100% 满血体验**：实时免提通话（2.0s 断句 + 物理三锁关麦 + 静音精裁）+ 按住发语音/短视频 + 后台本地字幕与全文检索 + 422 三键柔护栏 + 电脑 PipeWire 全双工 + 零回执 `〔说〕` 省缓存。 | 追求日常长聊、同时混用 Gemini（原音）和 Claude/DeepSeek（纯文本）的重度玩家。 |
| **路线 C · 云端多核 VPS + 自建网页** | 多核 Linux VPS + 域名与 HTTPS/WSS 证书 + Token 鉴权 | **90% 体验**（仅无“电脑本地麦/喇叭”选项，全走浏览器收放） | 家里不方便 24 小时开电脑，且能接受个人原声音频经过自有加密云主机的玩家。 |

---

## 六、可直接复用的脱敏源码说明（全部本地一键跑通）

[`src/`](src/) 下已整理好 7 份剥离全部私人路径、私人称呼与宿主耦合的干净参考代码（直接把 README + `src/` 丢给你的 AI 助手，即可让它吃透并按你的技术栈改造落地）：

| 文件 | 核心职责 | 依赖与一键演示 |
| :--- | :--- | :--- |
| [`src/media_transcoder.py`](src/media_transcoder.py) | `ffmpeg` 异步转码中枢：64kbps MP3、480p 3fps MP4、16k WAV、3~5 帧 JPEG 抽帧、时长/体积硬上限与 TTL+磁盘配额安全清理 | 标准库（装有系统 `ffmpeg` 时跑真实转码）<br>`python3 src/media_transcoder.py` |
| [`src/streaming_vad_resampler.py`](src/streaming_vad_resampler.py) | iPhone `48kHz/44.1kHz → 16kHz` 因果 overlap-save 抗混叠流式重采样 + `1.2s` 预卷 / `2.0s` 停顿切句 + 分级连续帧与 `3.5s` 防呼吸续命封顶 + `0.25s` 插话检测 | `numpy`<br>`python3 src/streaming_vad_resampler.py` |
| [`src/silence_trimmer.py`](src/silence_trimmer.py) | 通话与普通语音条共用静音精裁：独立离线 VAD 隔离 + 自适应底噪扫描 + 首尾去空白 + 句中 `>2.5s` 死寂经 10ms crossfade 压至 `0.8s` + `<0.25s` 纯空白硬拦截 + 安全 WAV 解包 | `numpy`<br>`python3 src/silence_trimmer.py` |
| [`src/modality_guard_and_caption.py`](src/modality_guard_and_caption.py) | 模型模态自动推导 + 422 三键柔护栏 + 双优先级本地 ASR 队列（前台插队后台字幕）+ >25s 谷点切片 + 热/冷零破缓存历史投影 | 纯标准库<br>`python3 src/modality_guard_and_caption.py` |
| [`src/protocol_adapters.py`](src/protocol_adapters.py) | 同一段录音/视频封装为 Gemini `inlineData` / ACP `audio` & `resource` / OpenAI `input_audio`，含 45 MiB & 32 MiB 防爆预算与哨兵展开 | 纯标准库<br>`python3 src/protocol_adapters.py` |
| [`src/say_fifo_stream.py`](src/say_fifo_stream.py) | 输出端零回执流式 `〔说〕` 拦截（排代码块/引用块）+ 链式 `FifoPlaybackGate` 防乱序 + `tts_epoch` 代数锁与手动插话半截留档 | 纯标准库<br>`python3 src/say_fifo_stream.py` |
| [`src/pcm-capture-worklet.js`](src/pcm-capture-worklet.js) | 浏览器端同源静态 `AudioWorkletProcessor`（过严格 CSP `script-src 'self'`），带零拷贝 Transferable ArrayBuffer、全零静默帧 `peak` 检测与物理三锁关麦接入指南 | 现代浏览器原生静态文件（可直接放 `/worklets/`） |

---

## 七、血泪踩坑与上线前 14 条总自检清单

1. **iOS Safari 17+ 锁麦大坑**：开始录音/通话的点击事件里，**必须同步先把 `navigator.audioSession.type` 设为 `'play-and-record'` 再调 `getUserMedia`**，绝对不要在点击前或 `setTimeout` 后先切 `'playback'`，否则 iOS 会把网页麦克风直接静音锁死。
2. **iPhone 外放音质毁灭坑**：不要在手机网页端强开 `echoCancellation: true`——iOS 会立刻把整机音频路由切进低音质听筒通话模式，再贵的 TTS 也会变哑巴声；改用“关闭硬件回消 + 前端播音强门控半双工 + 400ms 尾音保护 + 显眼「插话/闭嘴」键”。
3. **48kHz 变声与爆音坑**：iPhone `AudioContext` 采样率通常是 `48000Hz` 或 `44100Hz`，绝对不能写死 16kHz；WS 首帧必须上报真实 `sampleRate`，服务端用跨块有状态的因果 overlap-save 抗混叠降采样，避免 3× 慢放变声或块间咔哒爆音。
4. **CSP 拦死 AudioWorklet 坑**：如果站点配了严格 `Content-Security-Policy: script-src 'self'`，用 `Blob URL` 动态加载 AudioWorklet 会直接静默失效！必须作为同源静态 `.js` 提供，并加 **1.25 秒无帧自动回落 `ScriptProcessorNode`** 兜底。
5. **超长空白音烧 Token & 呼吸吊死断句坑（实测大坑！）**：**绝不要**在后端另攒无上限裸 `pcm_buffer`，也**绝不要**在前端写 `1.1s` 静音抢跑 `commit` 定时器；统一由后端 `TurnTracker`（`1.2s` 预卷、`2.0s` 停顿切句、连续帧防微响与 `3.5s` 非人声续命上限）+ 发包前独立 Silero VAD 实例跑 `trim_pcm16_silence`（切首尾长空等、句中 `>2.5s` 经 10ms crossfade 压 `0.8s`、`<0.25s` 空白硬拦截），且提取 WAV 时必须用标准库 `wave` 而非盲切 44 字节头！普通录语音条同样过 `/voice/trim-clip` 治好忘关麦空放。
6. **点了「关麦」后台还在继续录大坑（实测大坑！）**：切忌只改界面状态或发异步 HTTP！必须做**物理三锁死**：点击瞬间第一行同步 `micTrack.enabled = false` + 前端回调零帧上行 + 沿同一条 WS 发 `mute_state` 不断连原地锁麦 + 后端 `/voice/input` 入口硬校验 `mic_target != "phone"` 拒收并清缓冲；再点开麦直接同条 WS 秒恢复。
7. **iPhone `<audio>` / `<video>` 播不了大坑**：服务端吐出归档语音条和上传的视频附件时，**必须支持 `HEAD` 请求与 `Accept-Ranges: bytes` / `HTTP 206 Partial Content` 分段流式响应**，否则 iPhone Safari 进度条拖不动甚至直接拒播。
8. **OpenAI `input_audio` 格式坑**：OpenAI 协议的 `input_audio` 严格只接受 `mp3` 和 `wav`，直接把 iPhone `audio/mp4 (m4a)` 或 Chrome `audio/webm` 塞进去必报 400；所有音频统一过一遍 `ffmpeg` 转 64k MP3 一劳永逸。
9. **视频 URI 扩展名丢失坑**：走 ACP `resource` 块发视频时，清洗中文文件名切记**把 `.mp4` 保留在 URI 最末尾**（`<stem>-<hash>.mp4`），否则部分上游按后缀识别媒体类型时会直接失败。
10. **别把 64 MiB 当原始文件上限坑**：Base64 编码会让体积膨胀 **+33%**！64 MiB 单帧上限对应的原始安全水线是 **45 MiB**，加上防呆限制（音频 ≤120s、短视频 ≤30s / 18 MB），永远不要等撞协议报错才处理。
11. **千万别自动删历史音频炸 Prompt Cache**：原音才 ~32 tok/s，热窗内原样留着吃 90%+ 缓存折扣最省钱；只在用户手动点“排除”（并确认缓存变动）或无状态通道撞 32 MiB 总预算时再动历史媒体。
12. **热窗别塞 `local_caption` 坑**：后台生成的本地字幕只用来给人类回看和本地 FTS5 搜索，**发给原生听觉模型时严禁拼进 Prompt**；只有切去纯文本模型或排除了旧录音时才抬升成替身。
13. **长语音字幕幻觉与饿死前台坑**：本地 0.6B 小 ASR 直接吃 60~120 秒长音频容易尾部复读截断，务必按 **≤25 秒低能量谷点分段切**；且后台字幕必须用**低优先级单并发队列**，防止后台积压卡死前台实时说话。
14. **隐私、临时文件与进程清理铁律**：`ffmpeg` 临时目录设 `0700`、文件 `0600`，做好 TTL + 磁盘上限自动淘汰与停机并行杀进程；运行日志只记时长、字节数、状态码和耗时，**绝不打印语音字幕内容、回复原文或任何密钥**。
