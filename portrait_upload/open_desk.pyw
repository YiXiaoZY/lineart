from pathlib import Path
import subprocess,webbrowser,urllib.request,time,os
root=Path(__file__).resolve().parent
def launch():
    url="http://127.0.0.1:8877/"+(root/".desk-key").read_text(encoding="ascii").strip()+"/"
    client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for i in range(20):
        try:
            with client.open(url,timeout=1) as r:
                if b'guest-station' in r.read():
                    edge=Path(os.environ.get("ProgramFiles(x86)",r"C:\Program Files (x86)"))/"Microsoft/Edge/Application/msedge.exe"
                    if edge.exists():subprocess.Popen([str(edge),"--app="+url,"--start-maximized","--no-first-run"])
                    else:webbrowser.open(url)
                    return
        except OSError:pass
        time.sleep(.6)
    import ctypes
    ctypes.windll.user32.MessageBoxW(0,"画室服务暂未就绪，请联系工作人员。","AI 画像馆",48)
launch()
