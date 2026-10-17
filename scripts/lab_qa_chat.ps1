# 本机 PowerShell：SSH 进树莓派开多轮 AI 对话（交互终端）
# 用法：
#   .\scripts\lab_qa_chat.ps1
#   .\scripts\lab_qa_chat.ps1 -Web          # 派上起网页，打印 URL
#   .\scripts\lab_qa_chat.ps1 -NoExecute    # 只规划不动臂

param(
    [switch]$Web,
    [switch]$NoExecute,
    [switch]$NoScan,
    [string]$HostName = "phyai",
    [int]$Port = 8765
)

$exec = if ($NoExecute) { "" } else { "--execute" }
$scan = if ($NoScan) { "" } else { "--scan" }

if ($Web) {
    Write-Host "在树莓派后台启动网页对话（端口 $Port）..."
    ssh $HostName "cd ~/lerobot_alohamini_lite && set -a && . ~/.config/alohamini/vision.env && set +a && pkill -f lab_qa_chat_web.py 2>/dev/null; nohup env PYTHONPATH=.:src LAB_QA_AUTO_POINT=1 .venv/bin/python -u scripts/lab_qa_chat_web.py $exec $scan --port $Port > /tmp/lab_qa_chat_web.log 2>&1 & sleep 1; hostname -I | awk '{print `$1}'"
    $ip = (ssh $HostName "hostname -I | awk '{print `$1}'").Trim()
    Write-Host ""
    Write-Host "浏览器打开: http://${ip}:${Port}/"
    Write-Host "日志: ssh $HostName 'tail -f /tmp/lab_qa_chat_web.log'"
    return
}

try { chcp 65001 | Out-Null } catch {}
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

Write-Host "进入树莓派交互对话（Ctrl+C 退出）。会显示【AI决策】与 skills。"
Write-Host "例：帮我打开前面的光源开关（平按就说：平的开关按中间）"
Write-Host "中文输入若再断，请改用: .\\scripts\\lab_qa_chat.ps1 -Web"
ssh -t $HostName @"
cd ~/lerobot_alohamini_lite
set -a
. ~/.config/alohamini/vision.env
set +a
export PYTHONPATH=.:src
export LAB_QA_AUTO_POINT=1
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export LANG=C.UTF-8
export LC_ALL=C.UTF-8
exec .venv/bin/python -u scripts/lab_qa_chat.py $exec $scan
"@
