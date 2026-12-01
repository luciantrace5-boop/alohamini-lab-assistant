# demo —— 示波器演示项目（状态 / 决策 / 标定 / 代码）

本目录由控制仓库同步而来，**唯一事实来源在控制仓库**，这里是发布副本。

| 路径 | 内容 |
|---|---|
| `STATE.md` | 现在到哪一步（唯一事实来源） |
| `TASKS.md` | 任务板：谁在做、判据、证据 |
| `DECISIONS.md` | 决策记录，含**被实测推翻的假设**（最省时间的一份） |
| `HANDOVER.md` | 完整技术交接：目标、验收判据、接口契约、实测数据 |
| `docs/onsite/` | 现场操作手册、7 天日程、run-book |
| `docs/logs/` | 每个 session 每次推进的日志（含数字与证据路径） |
| `src/demo_closedloop/` | 已验证的测距/跟踪/停车/搜索/闭环接近代码（纯 numpy + Pillow） |

## 当前状态（摘要）

- 底盘方向与停车已**实机标定**：`x+=前进`、`y+=左`、`theta+=逆时针`；
  20 cm 指令实测 18.7–19.0 cm（三次离散 0.3 cm）。
- **底盘扭矩修复**见 `DECISIONS.md` D12 —— 不修则速度指令不生效（轮子不转）。
- 闭环接近 `src/demo_closedloop/live_approach.py`：selftest 15/15、回放 0.60 m 触发，待真机。

## 同步方式

在控制仓库根目录运行：

```powershell
tools\sync-demo-to-vision.ps1
git -C repos/vision add demo
git -C repos/vision commit -m "docs: sync demo/"
git -C repos/vision push origin integration:integration
git -C repos/vision push origin integration:main
```
