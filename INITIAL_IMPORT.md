# 团队仓库：首次导入说明

这个仓库以 **2026-10-17 树莓派上正在使用的项目文件**为起点。来源为
`/home/netsama/lerobot_alohamini_lite`。部署目录没有 `.git`，所以这是一次
新的源码快照提交，不包含此前的提交历史，也没有混入个人开发副本的改动。
原有 LICENSE 和版权声明保留；首次提交不代表团队原创了全部代码。

## 本次做了什么

- 通过只读 SSH 导出源码，保留目录结构；未修改树莓派文件，未启动机器人。
- 两份部署文档中的 API 密钥示例替换为 `YOUR_API_KEY`。
- `scripts/setup_campus_wifi_ifudan.sh` 改为从 `CAMPUS_WIFI_IDENTITY` 和
  `CAMPUS_WIFI_PASSWORD` 环境变量读取校园网账号、密码；使用前在本机设置。
- 补充 `.gitignore`，避免将本地凭据、缓存、备份及现场图片加入版本管理。
- 导入准备及检查由 Codex 协助完成。

## 没有上传什么

- Python 虚拟环境、编译缓存、安装生成的 `*.egg-info`、旧备份和现场图片。
- 本地 `.env` 配置，以及一次性设置登录密码的脚本。
- `.github/workflows/` 中的 14 个上游自动工作流：原件保存在本地导出快照，
  尚未适配团队的测试、发布和权限要求。本次未修改 GitHub Actions 仓库设置。
- 只有 Git LFS 指针、没有实际内容的测试素材，列表见
  [缺失的上游测试素材](docs/import/missing-lfs-assets.txt)。它们原本在树莓派上也
  不是完整数据，不能通过本仓库直接恢复，相关测试需要另行获取匹配的素材。

因此，**克隆仓库获得的是源码，不是装好依赖、凭据和设备配置的运行环境**。
首次导入只核对文件完整性、排除项及凭据风险，没有验证完整测试套件或实机效果。
原有 README 描述的接触动作不等于团队已确认的非接触指出方案。

## 六人如何开始协作

每人在自己的电脑或个人目录克隆一份，避免共同编辑树莓派的部署目录：

```bash
git clone https://github.com/luciantrace5-boop/alohamini-lab-assistant.git
cd alohamini-lab-assistant
git switch -c vision/your-name-small-task
```

每个分支只处理一个具体任务。提交前查看 `git diff`，再选择要提交的文件：

```bash
git add path/to/changed_file.py
git commit -m "Describe the change"
git push -u origin HEAD
```

然后在 GitHub 发起 Pull Request（合并申请），说明改了什么、怎么验证、哪些效果
还未验证，由队友检查后合并。分支只能隔离改动，不能自动消除所有代码冲突。
视觉组与导航组需要共同约定目标信息、到达通知和失败处理接口。

硬件验证和部署是独立步骤：由现场人员按明确的提交版本验证，记录结果后再部署。
不要因为源码提交成功就认为机械臂或底盘已通过安全验证。
