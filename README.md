# Video Subber

本仓库当前公开入口是 `v3/`。

## 当前版本

- 版本：V3.09
- 状态：本地开发版，待验收
- 代码目录：`v3/`
- 后端：FastAPI
- 前端：HTML/CSS/JavaScript
- 功能：视频转录、字幕翻译、字幕生成、字幕封装

## 本地运行

```bash
cd v3
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8766
```

打开：

```text
http://127.0.0.1:8766
```

## 测试

```bash
cd v3
.venv/bin/python -m pytest test/ -q
```

本机热修以隔离环境的离线回归为准。实际模型加载类测试需要本机已有模型。

## 说明

旧版本快照、问题库、审查报告、开发流水线记录只保留在本机开发环境，不作为 GitHub 当前公开目录展示。
