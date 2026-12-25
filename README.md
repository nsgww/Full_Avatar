# MeetingAvatar

用一张人像照片播报会议纪要的离线数字人。项目独立运行，不引用 `MuseTalk`、`LiveTalking`、`LivePortrait` 的代码路径。

## 流程

1. 一张照片 + 一段头部说话驱动视频 → 迁移头部动作，闲置嘴型和开眼锁定为照片原样，眨眼按驱动开合比例回贴；驱动跳变会先被平滑，再做成可往返循环的基底视频
2. 会议纪要清洗、分段 TTS，段间插入短停顿
3. 按完整音频校正嘴型；静音帧恢复闭嘴基底，循环使用头部动作
4. 音画对齐后输出 mp4；关键步骤失败会自动重试
5. GPU 负责动作迁移、口型和人脸解析，CPU 多线程并行做贴回、融合、编解码和分段 TTS
6. 使用界面可上传素材、查看进度、播放和下载成片

## 环境

本机已有三套推理环境，本项目按阶段调用对应解释器，不混装依赖：

- 动作迁移 / 循环构建：`/disk/Miniconda/envs/liveportrait`
- TTS：`/disk/Miniconda/envs/livetalking`
- 口型校正：`/disk/Miniconda/envs/musetalk`
- 使用界面后端：项目内 `.venv`

权重通过 `weights/` 下的本地链接读取。

## 使用界面

```bash
cd /disk/project/MeetingAvatar
python3 -m venv .venv
.venv/bin/pip install -r requirements-server.txt
cd web && npm install && npm run build && cd ..
.venv/bin/python -m meeting_avatar serve --host 0.0.0.0 --port 8000
```

浏览器打开 `http://127.0.0.1:8000`。形象准备和纪要播报是两个独立任务。

开发前端时可另开：

```bash
cd /disk/project/MeetingAvatar/web
npm run dev
```

## 命令行

```bash
cd /disk/project/MeetingAvatar

# 准备形象（每个数字人做一次）
python3 -m meeting_avatar prepare \
  --avatar demo \
  --portrait assets/demo/portrait.jpg \
  --driving assets/demo/driving.mp4

# 播报纪要
python3 -m meeting_avatar speak \
  --avatar demo \
  --text-file assets/demo/minutes.txt \
  --out outputs/demo.mp4

# 或一次跑完示例
python3 -m meeting_avatar demo
```

已有录音时可跳过 TTS：

```bash
python3 -m meeting_avatar speak --avatar demo --audio your.wav --out outputs/demo.mp4
```

## 输入要求

- 照片：正脸或轻微侧脸，嘴闭合或微张，无遮挡
- 驱动视频：真人头部说话动作，建议 25fps、小幅转头和眨眼；可提供 8–20 秒，系统会保留更长素材并做往返循环
- 纪要：支持普通文本或简单 Markdown；系统会清洗标题、列表和表格后再分段播报
