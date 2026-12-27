"""config.json 的 address 写 auto 时，找出这台电脑当前的局域网 IPv4 地址。

上传服务（server.py）和大屏（desk.py）都用这里的结果，保证二维码和监听地址一致。
地址在程序启动时确定；换了网络要重启电脑（或重启这两个任务）。
"""
import ipaddress, logging, subprocess, time

LAN = [ipaddress.ip_network(n) for n in ("192.168.0.0/16", "10.0.0.0/8", "172.16.0.0/12")]

# 只看真实网卡（排除 VPN、虚拟机），要有默认网关；多个时按 Windows 自己的优先级排序。
QUERY = """
$real = @(Get-NetAdapter -Physical | Where-Object Status -eq 'Up' | ForEach-Object ifIndex)
Get-NetRoute -AddressFamily IPv4 -DestinationPrefix 0.0.0.0/0 -ErrorAction SilentlyContinue |
  Where-Object { $real -contains $_.ifIndex } |
  Sort-Object { $_.RouteMetric + $_.InterfaceMetric } |
  ForEach-Object { Get-NetIPAddress -AddressFamily IPv4 -InterfaceIndex $_.ifIndex -ErrorAction SilentlyContinue } |
  Where-Object { $_.AddressState -eq 'Preferred' } | ForEach-Object { $_.IPAddress }
"""


def private_lan(ip):
    try:
        return any(ipaddress.ip_address(ip) in net for net in LAN)
    except ValueError:
        return False


def candidates():
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", QUERY],
                             capture_output=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [ip for ip in dict.fromkeys(out.decode("ascii", "ignore").split()) if private_lan(ip)]


def resolve(address, find=candidates, sleep=time.sleep):
    """address 不是 auto 就原样返回；是 auto 就一直等到连上局域网（开机时 Wi-Fi 可能还没连好）。"""
    if address != "auto":
        return address
    waiting = False
    while True:
        found = find()
        if found:
            if len(found) > 1:
                logging.warning("several LAN addresses %s, using %s", found, found[0])
            logging.warning("LAN address %s", found[0])
            return found[0]
        if not waiting:
            logging.warning("no LAN address yet, waiting for the network")
            waiting = True
        sleep(5)


if __name__ == "__main__":
    print(candidates())
