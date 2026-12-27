"""Reuse the installed lineart scanner, generation client, confirmation hook and driver."""
import importlib.util, logging, threading, time, subprocess
from pathlib import Path

BASE=Path.home()/'lineart'

def load_cli():
    spec=importlib.util.spec_from_file_location("portrait_lineart_cli",BASE/"scripts/kiosk.py")
    cli=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli

def other_runner():
    cmd="""$ErrorActionPreference='Stop'
    $existing=Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^pythonw?\\.exe$' -and $_.CommandLine -match 'kiosk\\.py[" ]+.*run'}
    if($existing){exit 3}
    exit 0"""
    return subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",cmd],
        timeout=8,creationflags=subprocess.CREATE_NO_WINDOW,capture_output=True).returncode!=0

def controller(cli,cfg,client,draw):
    class Confirmed(cli.ks.Kiosk):
        selection=None
        def next_ready(self):
            if not self.selection:return None
            k,check=self.selection
            rec=self.state.get(k)
            if not rec or rec['status']!='ready':return None
            if Path(rec['out']).resolve()!=self.out_dir(k).resolve():return None
            return k,rec
        def confirm(self,key,rec,out):
            if not self.selection or key!=self.selection[0] or rec['status']!='ready':
                return 'later'
            return 'draw' if self.selection[1]() else 'later'
        def requested(self,key,gate):
            self.selection=(key,gate)
            try:return self.draw_next()
            finally:self.selection=None
    k=Confirmed(cfg,client,draw,log=lambda msg:None)
    k.confirm_fn=k.confirm
    return k

class Engine:
    def __init__(self,settings):
        if other_runner():raise RuntimeError("Original console is active")
        cli=load_cli()
        cfg=cli.ks.load_config(BASE/"configs/kiosk.yaml")
        if Path(cfg["uploads_dir"]).resolve()!=Path(settings["folder"]).resolve() or (Path(cfg["results_dir"])/"state.json").resolve()!=Path(settings["print_state"]).resolve():
            raise ValueError("Controller paths changed")
        client=cli.Client(cfg["server"], cfg.get("token") or "", timeout=30)
        self.k=controller(cli,cfg,client,cli.make_drawer(cli.dx.load_config(BASE/"configs/dexarm.yaml"),""))
        self.interval=float(cfg["scan_interval_s"])
        self.thread=threading.Thread(target=self.scan,daemon=True)
        self.healthy=True

    def start(self):
        self.k.baseline()
        self.k.recover()
        self.thread.start()

    def scan(self):
        while True:
            try:self.k.tick()
            except Exception:logging.exception("Scanner failed")
            time.sleep(self.interval)

    def lookup(self,key):
        rec=self.k.state.get(key)
        return dict(rec) if rec else None

    def available(self):
        return self.healthy and self.thread.is_alive() and not self.k.drawing

    def execute(self,key,gate):
        if other_runner():
            self.healthy=False
            raise RuntimeError("Extra console detected. Stopping print confirmations.")
        self.k.requested(key,gate)
