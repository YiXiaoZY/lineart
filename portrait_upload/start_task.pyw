import subprocess,sys
from pathlib import Path
r=subprocess.run(["schtasks.exe","/Run","/TN","PortraitUpload"],creationflags=subprocess.CREATE_NO_WINDOW,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
if r.returncode:
    Path(__file__).with_name("start-error.log").write_text("Failed to start PortraitUpload: "+str(r.returncode),encoding="utf8")
sys.exit(r.returncode)
