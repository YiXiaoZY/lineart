import sys, os, json, ipaddress, secrets, webbrowser, shutil, sqlite3, hashlib, re, csv, math
from contextlib import closing
from pathlib import Path
from datetime import datetime
from io import BytesIO
from http.client import HTTPConnection, HTTPException
from html import escape
from threading import BoundedSemaphore, Lock
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".packages"))
from flask import Flask, request, send_file, abort, g
from PIL import Image, ImageOps, UnidentifiedImageError
import qrcode
from waitress import create_server

LIMIT = 100 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 24000000
slots = BoundedSemaphore(2)
publish_lock = Lock()

def storage(cfg):
    folder = (ROOT / cfg["folder"]).resolve()
    archive = (ROOT / cfg.get("archive", "用户存档")).resolve()
    per_visitor = cfg.get("delivery") == "customer_folder"
    if per_visitor and not folder.is_dir():
        raise ValueError("指定的主机监听目录不存在，请核对路径")
    stage = None if per_visitor else (folder.parent / ".upload-stage").resolve()
    paths = [folder, archive, stage]
    for path in filter(None, paths):
        if paths.count(path)>1 or any(other in path.parents for other in paths):
            raise ValueError("收件箱、用户存档和临时目录必须彼此独立")
        path.mkdir(parents=True, exist_ok=True)
    if stage and os.stat(stage).st_dev != os.stat(folder).st_dev:
        raise ValueError("临时目录与收件箱必须位于同一磁盘分区")
    db = archive / "上传记录.sqlite3"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS photos(
            photo TEXT PRIMARY KEY, visitor TEXT NOT NULL, uploaded TEXT NOT NULL,
            filename TEXT UNIQUE NOT NULL, request_id TEXT NOT NULL,
            digest TEXT NOT NULL, state TEXT NOT NULL, UNIQUE(visitor, request_id))""")
        conn.execute("CREATE INDEX IF NOT EXISTS visitor_receipts ON photos(visitor,state,uploaded DESC)")
    return folder, archive, stage, db

def allowance(conn,visitor,minutes):
    result={"minutes":minutes,"remaining":0}
    if not minutes:
        return result
    row=conn.execute("""SELECT photo,uploaded FROM photos
        WHERE visitor=? AND state='已交付' ORDER BY uploaded DESC LIMIT 1""",(visitor,)).fetchone()
    if row:
        last=datetime.fromisoformat(row[1])
        if last.date()==datetime.now().date():
            result.update(last=row[0],time=last.strftime("%H:%M:%S"))
        remaining=math.ceil(last.timestamp()+minutes*60-datetime.now().timestamp())
        if remaining>0:
            result.update(remaining=remaining,receipt=row[0],time=last.strftime("%H:%M:%S"))
    return result

def deliver(paths, visitor, submission, digest, out, minutes):
    folder, archive, stage, db = paths
    with closing(sqlite3.connect(db,timeout=10)) as conn:
        conn.execute("BEGIN IMMEDIATE")
        previous = conn.execute("SELECT photo,digest,state FROM photos WHERE visitor=? AND request_id=?",
                                (visitor,submission)).fetchone()
        if previous:
            if previous[1] != digest:
                return "照片已更换，请重新选择", 409
            if previous[2] != "已交付":
                return "请工作人员核对照片 " + previous[0] + "，请勿重复提交", 409
            return previous[0]
        # Serialize the quota check and publication even across simultaneous tabs.
        quota=allowance(conn,visitor,minutes)
        if quota["remaining"]:
            return quota,429,{"Retry-After":str(quota["remaining"])}
        if min(shutil.disk_usage(p).free for p in (folder,archive)) < 512 * 1024**2:
            return "存储空间不足，请联系工作人员", 507
        now = datetime.now().astimezone()
        photo = "P" + secrets.token_hex(6).upper()
        filename = now.strftime("%Y%m%d_%H%M%S_%f")[:-3] + "_" + photo + ".jpg"
        personal = archive / visitor
        personal.mkdir(exist_ok=True)
        saved = personal / filename
        target = folder if stage else folder / visitor
        pending = stage / (uuid4().hex + ".part") if stage else target / (filename + ".part")
        conn.execute("INSERT INTO photos VALUES (?,?,?,?,?,?,?)",
                     (photo,visitor,now.isoformat(timespec="milliseconds"),filename,submission,digest,"待核对"))
        copy_tmp = saved.with_suffix(".part")
        if not stage:
            target.mkdir(exist_ok=True)
        try:
            out.save(pending,format="JPEG",quality=94)
            with pending.open("rb") as src, copy_tmp.open("xb") as dst:
                shutil.copyfileobj(src,dst)
            copy_tmp.rename(saved)
            # Persist before publishing: the watcher can immediately move the JPG.
            conn.commit()
            pending.rename(target / filename)
            conn.execute("UPDATE photos SET state='已交付', uploaded=? WHERE photo=?",
                         (datetime.now().astimezone().isoformat(timespec="milliseconds"),photo))
            conn.commit()
            return photo
        finally:
            pending.unlink(missing_ok=True)
            copy_tmp.unlink(missing_ok=True)

def export_records(paths):
    _, archive, _, db = paths
    report = archive / datetime.now().strftime("上传记录_%Y%m%d_%H%M%S_%f.csv")
    with closing(sqlite3.connect(db)) as conn, report.open("x",encoding="utf-8-sig",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["访客编号","照片编号","主机接收时间","交付状态","文件名","用户存档相对路径"])
        for row in conn.execute("SELECT visitor,photo,uploaded,state,filename FROM photos ORDER BY rowid DESC"):
            writer.writerow([*row,str(Path(row[0])/row[4])])
    return report

def print_progress(state_file,visitor,photo,filename):
    if not state_file:
        return {"status":"unavailable"}
    try:
        state=json.loads(Path(state_file).read_text(encoding="utf-8-sig"))
        if not isinstance(state,dict):
            return {"status":"unavailable"}
        key=visitor+"/"+filename
        if key not in state:
            key=photo+"/"+filename  # legacy, before grouping by visitor
        if key not in state:
            return {"status":"received"}
        row=state[key]
        status=row.get("status")
        if status not in ("new","generating","ready","drawing","drawn","skipped","rejected","gen_failed","draw_failed"):
            return {"status":"unavailable"}
        result={"status":status}
        if status=="ready":
            # Match the kiosk's next_ready ordering. Other jobs may still be generating.
            place=(row.get("found",""),key)
            result["ahead"]=sum(1 for k,r in state.items() if isinstance(r,dict) and
                (r.get("status")=="drawing" or (r.get("status")=="ready" and (r.get("found",""),k)<place)))
        return result
    except (OSError,ValueError,AttributeError,TypeError):
        return {"status":"unavailable"}

def application(paths, key, minutes=3, state_file=None):
    if type(minutes) is not int or not 0 <= minutes <= 1440:
        raise ValueError("cooldown_minutes 应为 0 到 1440 的整数")
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = LIMIT

    def log_failure(side,reason,status):
        def field(name,pattern):
            value=request.headers.get("X-"+name,"")
            return value if re.fullmatch(pattern,value) else "-"
        attempt=field("Submission","[a-f0-9]{32}")
        app.logger.warning("upload_failure side=%s reason=%s status=%s attempt=%s original_bytes=%s pixels=%s format=%s request_bytes=%s",
            side,reason,status,attempt[:12],field("Original-Bytes","[0-9]{1,15}"),
            field("Pixels","[0-9]{1,7}x[0-9]{1,7}"),field("Format","[a-z0-9+.-]{1,32}"),request.content_length)

    @app.post("/" + key + "/failure")
    def failure():
        reason=request.headers.get("X-Failure","")
        if (request.headers.get("X-Photo")!="1" or request.content_length or
            not re.fullmatch("[a-f0-9]{32}",request.headers.get("X-Visitor","")) or
            reason not in {"too_large","unsupported","decode","convert","timeout","network","abort","http_413","bad_receipt"}):
            abort(400)
        log_failure("phone",reason,0)
        return "",204

    @app.after_request
    def private(response):
        if request.endpoint=="photo" and request.path.endswith("/photo") and response.status_code>=400:
            reasons={400:"invalid_request",409:"conflict",413:"too_large",429:"cooldown" if "Retry-After" in response.headers else "busy",
                     507:"storage_full",503:"delivery_unconfirmed"}
            log_failure("host",getattr(g,"reason",reasons.get(response.status_code,"http_error")),response.status_code)
        response.headers.update({"Cache-Control":"no-store", "Referrer-Policy":"no-referrer",
                                 "X-Content-Type-Options":"nosniff","X-Frame-Options":"DENY"})
        return response

    @app.get("/" + key + "/")
    def index():
        return send_file(ROOT / "phone.html")

    @app.get("/" + key + "/brand.png")
    def logo():
        return send_file(ROOT / "logo.png")

    @app.post("/" + key + "/pair")
    def pair():
        visitor=request.headers.get('X-Visitor','')
        action=request.headers.get('X-Action','')
        code=request.headers.get('X-Pair','')
        if (not re.fullmatch('[0-9a-f]{32}',visitor) or action not in ('join','beat','leave','print')
            or not re.fullmatch('[A-Za-z0-9_-]{32}',code)):
            abort(400)
        extra={}
        if action=='print':
            pid=request.headers.get('X-Receipt','')
            pin=request.headers.get('X-Print-Code','')
            version=request.headers.get('X-Print-Version','')
            if (not re.fullmatch('P[A-F0-9]{12}',pid) or not re.fullmatch('[0-9]{4}',pin)
                    or not re.fullmatch('[a-f0-9]{64}',version) or request.headers.get('X-Paper')!='1'):
                abort(400)
            extra=dict(id=pid,pin=pin,version=version,paper=True)
        name='U'+hashlib.sha256(visitor.encode()).hexdigest()[:16].upper()
        conn=HTTPConnection('127.0.0.1',8877,timeout=3)
        try:
            secret=(ROOT/'.bridge-key').read_text(encoding='ascii').strip()
            conn.request('POST','/link',json.dumps(dict(visitor=name,action=action,token=code,**extra)),
                         {'Content-Type':'application/json','X-Desk-Bridge':secret})
            resp=conn.getresponse()
            data=json.loads(resp.read(1024))
            return data,resp.status
        except (OSError,ValueError,HTTPException):
            return {'error':'offline'},503
        finally:conn.close()

    @app.post("/" + key + "/allowance")
    @app.post("/" + key + "/progress")
    @app.post("/" + key + "/receipt")
    @app.post("/" + key + "/photo")
    def photo():
        if request.headers.get("X-Photo") != "1":
            return "请使用扫码页面提交", 400
        token = request.headers.get("X-Visitor","")
        submission = request.headers.get("X-Submission","")
        check=request.path.endswith("/allowance")
        progress=request.path.endswith("/progress")
        if not re.fullmatch("[0-9a-f]{32}", token) or (not (check or progress) and not re.fullmatch("[0-9a-f]{32}",submission)):
            return "请刷新上传页面后再试", 400
        visitor = "U" + hashlib.sha256(token.encode()).hexdigest()[:16].upper()
        if check or progress or request.path.endswith("/receipt"):
            try:
                with closing(sqlite3.connect(paths[3].as_uri()+"?mode=ro",uri=True)) as conn:
                    if check:
                        return allowance(conn,visitor,minutes)
                    if progress:
                        pid=request.headers.get("X-Receipt","")
                        item=conn.execute("SELECT filename FROM photos WHERE visitor=? AND photo=? AND state='已交付'",
                                          (visitor,pid)).fetchone()
                        if not item:
                            return "",404
                        return print_progress(state_file,visitor,pid,item[0])
                    row = conn.execute("SELECT photo,state FROM photos WHERE visitor=? AND request_id=?",
                                       (visitor,submission)).fetchone()
            except sqlite3.Error:
                return "暂时无法核对收件",503
            if not row:
                return "",204
            if row[1] != "已交付":
                return "请工作人员核对照片 " + row[0] + "，请勿重复提交",409
            return row[0]
        if not slots.acquire(False):
            return "主机忙，请稍后重试", 429
        try:
            data = request.get_data()
            try:
                with Image.open(BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as source:
                    if source.width * source.height > 24000000 or getattr(source,"is_animated",False):
                        g.reason="pixels" if source.width*source.height>24000000 else "animated"
                        return "请换用较小的静态照片", 400
                    source.draft("RGB",(2048,2048))
                    source.thumbnail((2560,2560))
                    im = ImageOps.exif_transpose(source).convert("RGBA")
                    out = Image.new("RGB", im.size, "white")
                    out.paste(im, mask=im.getchannel("A"))
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, UnidentifiedImageError):
                g.reason="decode"
                return "无法读取照片，请换一张 JPG 或 PNG", 400
            # One Windows task, multiple Waitress threads. Cover both database commits.
            with publish_lock:
                return deliver(paths,visitor,submission,hashlib.sha256(data).hexdigest(),out,minutes)
        except (OSError,sqlite3.Error):
            app.logger.exception("保存失败")
            return "交付未确认，请联系工作人员核对", 503
        finally:
            slots.release()
    return app

def entrance_key():
    path = ROOT / ".entrance-key"
    try:
        with path.open("x",encoding="ascii") as f:
            f.write(secrets.token_urlsafe(16))
    except FileExistsError:
        pass
    key = path.read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{22}",key):
        raise ValueError("入口配置损坏，请恢复 .entrance-key 文件")
    return key

def main():
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig"))
    paths = storage(cfg)
    if sys.argv[1:] == ["--export"]:
        print(export_records(paths))
        return
    folder = paths[0]
    addr = cfg["address"]
    if addr == "auto":
        import lan_address
        addr = lan_address.resolve(addr)
    if not private_lan(addr) and addr != "127.0.0.1":
        raise SystemExit("仅允许使用局域网 IPv4 地址")
    key = entrance_key()
    port = int(cfg["port"])
    app = application(paths,key,cfg.get("cooldown_minutes",3),cfg.get("print_state"))
    server = create_server(app,host=addr,port=port,threads=4,max_request_body_size=LIMIT+1024,connection_limit=32)
    url = f"http://{addr}:{port}/{key}/"
    card = ROOT / "扫码入口.html"
    qrcode.make(url,box_size=10,border=4).save(ROOT / "入口.png")
    card.write_text(f"""<!doctype html><meta charset=utf-8><title>绘画工作室 · 扫码入口</title>
    <style>body{{background:#f7f4ed;text-align:center;font:18px system-ui;color:#173d37;margin:7vh auto}}img{{width:min(380px,85vw)}}small{{display:block;margin-top:24px;color:#536862}}</style>
    <h1>扫码上传照片</h1><p>请先连接场馆 Wi-Fi，再用手机扫码</p><img src="入口.png">
    <p><a href="{url}">本机打开上传页</a></p><small>收件夹　{escape(str(folder))}</small>
    <small>固定入口 · 请保持主机地址和端口不变</small>""",encoding="utf-8")
    print(url,folder,"关闭窗口即可停止服务",sep="\n",flush=True)
    if "--headless" not in sys.argv:
        webbrowser.open(card.as_uri())
    server.run()

def private_lan(ip):
    return any(ipaddress.ip_address(ip) in ipaddress.ip_network(net)
               for net in ("192.168.0.0/16","10.0.0.0/8","172.16.0.0/12"))

if __name__ == "__main__":
    main()


