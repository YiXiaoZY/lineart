"""Windowless Windows entry point for the venue task."""
import sys, logging, os
from logging.handlers import RotatingFileHandler
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
logs=ROOT/"logs"
logs.mkdir(exist_ok=True)
log=RotatingFileHandler(logs/"service.log",maxBytes=512*1024,backupCount=3,encoding="utf-8")
logging.basicConfig(handlers=[log],level=logging.WARNING,format="%(asctime)s %(levelname)s %(message)s")
try:
    import server
    sys.argv=[__file__,"--headless"]
    logging.warning("Starting upload service (background)")
    server.main()
except BaseException:
    logging.exception("Upload service stopped")
    raise SystemExit(1)
