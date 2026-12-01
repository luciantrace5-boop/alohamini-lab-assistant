# Pi 重新连上（Windows 侧操作）

> 现状：2026-11-29 19:15 实测 `10.224.36.62:22` **TCP 不可达**。
> 这不是密码问题——**TCP 层就没通**，所以先解决"能不能到达"，再解决"能不能登录"。

## 第一步：判断你在哪个网络

| 你在哪 | 大概率可用的地址 |
|---|---|
| 实验室（和 Pi 同一个交换机/WiFi） | `10.224.36.62`（旧记录，DHCP 可能变） |
| 校园网但不在实验室 | `ssh phyai`（`~/.ssh/config` 里走跳板 `10.92.2.135` → `10.92.2.93`） |
| 校外/家里 | 两条大概率都不通，需要 VPN 或等回到实验室 |

先跑这一句，看通不通：

```powershell
Test-NetConnection 10.224.36.62 -Port 22 -InformationLevel Quiet
```

`True` = 通，可以直接跳到第三步。`False` = 继续。

## 第二步：找 Pi 现在的 IP（三种办法，任选）

**办法 A：用主机名试（最省事）**

```powershell
ping phyai
ssh netsama@phyai "hostname; ip a | grep 'inet '"
```

**办法 B：看 ARP 表**（需要先知道实验室网段，通常是 `10.224.36.x`）

```powershell
arp -a | Select-String "10.224.36"
```

逐个试 `ssh netsama@10.224.36.<n>`——不用怕，连错只会超时。

**办法 C：最可靠——给 Pi 插个显示器键盘**
Pi 上跑：

```bash
hostname -I
ip a | grep 'inet '
```

把 IP 记下来，**顺便建议改成静态 IP 或路由器里绑 MAC**，否则每天都要找一遍。

## 第三步：登录（口令在你终端里输，不要发给我）

你的私钥 `~/.ssh/aloha_stu4_v2` **带口令**，必须先装进 ssh-agent：

```powershell
Start-Service ssh-agent          # 若报权限错误，用"管理员身份"打开 PowerShell 再跑
ssh-add $env:USERPROFILE\.ssh\aloha_stu4_v2
ssh-add -l                       # 应看到 aloha-stu4-v2
ssh netsama@<上一步找到的IP>       # 首次会问 yes/no，输 yes
```

## 第四步：把结果告诉我

只需要两行输出：

```powershell
ssh -o BatchMode=yes netsama@<IP> "hostname; uptime; systemctl is-active lekiwi-host; ls /dev/v4l/by-id/"
```

有这两行我就能接着做只读复核（服务状态、相机编号、vision.env 是否还在）。

## 如果 agent 起不来

可能是 DSH 的受限模式不允许程序访问命名管道。两种情况都告诉我：

- `ssh-add -l` 报 `Error connecting to agent: No such file or directory`
  → agent 没起来（权限问题，用管理员 PowerShell）
- 能 `ssh-add -l` 但 `ssh` 报 agent 错误
  → 把那个 session 的权限从"工作区内修改"切到"完全访问"

## 预防：以后不要再找 IP

连上之后建议做两件事之一：

1. 路由器里给 Pi 绑定 MAC → 固定 IP；
2. 或者确认实验室网络里 `phyai` 这个主机名可被解析（`ping phyai` 能通就不用记 IP）。

在 `~/.ssh/config` 里加一条直连条目（需要时再加，不影响现有的 `phyai` 跳板配置）：

```
Host pi-lab
  HostName 10.224.36.62
  User netsama
  IdentityFile ~/.ssh/aloha_stu4_v2
  IdentitiesOnly yes
```
