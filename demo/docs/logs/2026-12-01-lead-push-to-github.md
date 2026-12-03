# 2026-12-01 · lead · 推送代码到 GitHub（人明确授权）

- **session**：lead（总控）
- **分支**：`repos/vision` 的 `integration` / `main`
- **对应任务**：交付准备（版本上云）
- **是否动过硬件**：否

## 做了什么

人明确要求"及时更新远程仓库"，把 `repos/vision` 的工作推送到
<https://github.com/luciantrace5-boop/alohamini-lab-assistant>。

推送前先解决了网络问题（见下），然后：

1. `git push -u origin integration` → 新建远端分支 `integration` @ `da9acfd`
2. `git push origin integration:main` → `main` 从 `71a9d2a` **快进**到 `da9acfd`
   （`origin/main` 是 `integration` 的祖先，且无 main 独有提交 → 纯快进，不重写历史、不丢提交）

远端现状：

| 分支 | commit |
|---|---|
| `main` | `da9acfd` |
| `integration` | `da9acfd` |
| `codex/offline-oscilloscope-vision` | `93cb957`（未动） |
| `feature/vision-improve` | `bf7bd31`（未动） |

## 推送内容的 8 个提交（origin/main 之上）

- `da9acfd` **fix(lekiwi): enable base torque in configure()** ← 今天真机验证的关键修复（D12）
- `621a599` merge sess/arm：`--left_arm_only` 第三态（T06 预研）
- `081f4c0` host: add `--left_arm_only`
- `f49ff1b` wip: freeze uncommitted work at handover
- `93cb957` Stop lift during host shutdown
- `20fbaf6` Bound lift height targets and update them in the host loop
- `87c983f` Fix photo orientation handling and lift failure reporting
- `aeb534f` Add offline oscilloscope photo detection and evaluation

## 网络问题与修复（会再踩）

- `git` 全局代理原为 `http://127.0.0.1:10808` —— **该端口没在监听**，导致
  `Failed to connect to github.com port 443 via 127.0.0.1`。
- 实测：**直连 github.com:443 会被 reset**；走 `http://127.0.0.1:7897` 成功。
- 已把全局代理改为 `7897`：
  ```
  git config --global http.proxy  http://127.0.0.1:7897
  git config --global https.proxy http://127.0.0.1:7897
  ```
- 换代理软件/换端口后要重设；否则 push 会静默失败在这一层。

## 仍然没有远端的东西

`C:\Users\SJT20\Documents\AlohaMini`（控制仓库：STATE/TASKS/DECISIONS/HANDOVER/logs/evidence）
**没有自己的 remote**。人明确要求"用一个仓库，不要分开"，所以改为：

**控制仓库的内容同步进现有 GitHub 仓库的 `demo/` 子目录**（不新开仓库）：

```
repos/vision/demo/
├── README.md            ← 索引 + 当前状态摘要
├── STATE.md TASKS.md DECISIONS.md HANDOVER.md
├── docs/                ← 7 天日程、现场手册、run-book、handoff、logs
├── src/demo_closedloop/ ← 演示代码（测距/跟踪/停车/搜索/闭环）
└── tools/               ← 同步脚本自身
```

同步方式（可重复，幂等）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File tools/sync-demo-to-vision.ps1
git -C repos/vision add demo
git -C repos/vision commit -m "docs: sync demo/"
git -C repos/vision push origin integration:integration
git -C repos/vision push origin integration:main
```

首次推送后远端：`main` = `integration` = **`efc7787`**（含 36 个 demo 文件）。

**分工**：控制仓库仍是**编辑时的事实来源**（本地），`demo/` 是**发布副本**；
每次实质推进后跑一次同步脚本即可，避免两份文档漂移。

**踩到的坑**：新写的 `.ps1` 用无 BOM 的 UTF-8 + 中文注释 → PowerShell 5.1 按 GBK 解析直接语法错误。
按 11-29 的教训改成**英文注释**即可（`DECISIONS` 里记过这条）。

## 下一步（一条）

每次实质推进后跑同步脚本 + push；控制仓库本身不建远端。
