#!/usr/bin/env bash
# 树莓派改连复旦校园网无线 iFudanNG.1x（802.1X TTLS）。
# 需要 sudo。有线 eth0 默认保持，避免断 SSH 后找不回。
set -euo pipefail

SSID="${CAMPUS_WIFI_SSID:-iFudanNG.1x}"
IDENTITY="${CAMPUS_WIFI_IDENTITY:?Set CAMPUS_WIFI_IDENTITY locally}"
PASSWORD="${CAMPUS_WIFI_PASSWORD:?Set CAMPUS_WIFI_PASSWORD locally}"
IFACE="${CAMPUS_WIFI_IFACE:-wlan0}"
CONN_NAME="${CAMPUS_WIFI_CONN:-iFudanNG.1x}"

echo "=== 启用 Wi-Fi 射频 ==="
sudo nmcli radio wifi on
sleep 1
nmcli radio

echo "=== 配置连接 $CONN_NAME（SSID=$SSID，用户=$IDENTITY）==="
if nmcli -t -f NAME connection show | grep -Fxq "$CONN_NAME"; then
  sudo nmcli connection modify "$CONN_NAME" \
    connection.interface-name "$IFACE" \
    802-11-wireless.ssid "$SSID" \
    802-11-wireless-security.key-mgmt wpa-eap \
    802-1x.eap ttls \
    802-1x.phase2-auth mschapv2 \
    802-1x.identity "$IDENTITY" \
    802-1x.password "$PASSWORD" \
    connection.autoconnect yes
else
  sudo nmcli connection add type wifi ifname "$IFACE" con-name "$CONN_NAME" ssid "$SSID" \
    wifi-sec.key-mgmt wpa-eap \
    802-1x.eap ttls \
    802-1x.phase2-auth mschapv2 \
    802-1x.identity "$IDENTITY" \
    802-1x.password "$PASSWORD" \
    connection.autoconnect yes
fi

echo "=== 扫描并连接 ==="
nmcli device wifi rescan 2>/dev/null || true
sleep 2
sudo nmcli connection up "$CONN_NAME" ifname "$IFACE"

echo "=== 当前地址 ==="
hostname -I || true
ip -4 addr show "$IFACE" || true
ip -4 addr show eth0 || true
echo "有线 eth0 未断开。确认无线可用后再自行 nmcli device disconnect eth0。"
echo "DONE"
