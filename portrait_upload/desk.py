"""Host-only guest screen. The original lineart package owns generation and device I/O."""
from pathlib import Path
import sys,os,time,secrets,hashlib,sqlite3,re,threading,logging,io,json
from contextlib import closing
from datetime import datetime
from logging.handlers import RotatingFileHandler
ROOT=Path(__file__).resolve().parent
sys.path.append(str(ROOT/'.packages'))
from flask import Flask,request,send_file,abort
import qrcode
from waitress import create_server

ADDR="127.0.0.1"
PORT=8877
def nonce():
    return secrets.token_urlsafe(24)

def secret(name):
    p=ROOT/name
    try:
        with p.open('x',encoding='ascii') as f:f.write(nonce())
    except FileExistsError:pass
    key=p.read_text(encoding='ascii').strip()
    if not re.fullmatch(r'[A-Za-z0-9_-]{32}',key):raise RuntimeError("Check host key")
    return key

def checked(base,path):
    path=path.resolve()
    if path.is_relative_to(base) and path.is_file():return path

def rev(path):
    if path:
        info=path.stat()
        return str(info.st_mtime_ns)+'-'+str(info.st_size)
    return '-'

class Station:
    def __init__(self,cfg,entry,engine):
        self.folder=Path(cfg['folder']).resolve()
        self.db=Path(cfg['archive']).resolve()/'上传记录.sqlite3'
        self.results=Path(cfg['print_state']).resolve().parent
        self.engine=engine
        self.entry=entry
        self.lock=threading.RLock()
        self.active=None
        self.owner=None
        self.owner_at=0
        self.clear()

    def clear(self,reason='reset'):
        if getattr(self,'guest',None):
            logging.warning('session ended reason=%s age=%ds',reason,time.monotonic()-self.started)
        self.mobile=None
        self.misses=0
        self.stage=None
        self.until=0
        self.day=None
        self.guest=self.ticket=self.session=None
        self.challenge=None
        self.expires=0
        self.last=0
        self.started=0
        self.qr=None

    def expire(self):
        now=time.monotonic()
        rows=[]
        if self.guest:
            rows=self.rows()
            if now-self.owner_at>=120:
                self.clear('screen_offline')
            elif rows:
                # After delivery the host owns the experience, even if the phone is closed.
                info,key,_,_=self.record(rows[0])
                status=info['status']
                if self.active and (self.active==key or self.active.startswith(self.guest+'/')):
                    status='drawing'
                stage=(info['id'],status)
                if stage!=self.stage:
                    finished=status=='drawn' and self.stage==(info['id'],'drawing')
                    self.stage=stage
                    self.until=0 if status in ('received','new','generating','drawing') else now+(30 if finished else 180)
                    logging.warning('display stage=%s',status)
                if self.until and now>=self.until:
                    self.clear('display_timeout')
            elif now-self.last>=90 or now-self.started>=600:
                self.clear('upload_timeout')
        if not self.guest and now>=self.expires:
            self.challenge=nonce()
            self.expires=now+90
            self.qr=None
        return rows

    def mobile_code(self,d,items,now):
        # A code is issued only for a preview actually loaded on the host.
        item=next((i for i in items if i['allowed'] and i['id']==d.get('displayed')
                   and i['version']==d.get('previewVersion')),None)
        if not item or d.get('session')!=self.session:
            self.mobile=None
            return None
        if (not self.mobile or self.mobile[:2]!=(item['id'],item['version'])
                or now>=self.mobile[3]):
            self.mobile=(item['id'],item['version'],f'{secrets.randbelow(10000):04d}',now+90)
            self.misses=0
        return dict(id=item['id'],version=item['version'],pin=self.mobile[2])

    def connect(self,visitor,action,token,details=None):
        with self.lock:
            self.expire()
            if action=='join':
                if (self.guest or not self.owner or time.monotonic()-self.owner_at>6
                    or not secrets.compare_digest(token,self.challenge)):
                    return {"error":"expired"},409
                self.day=datetime.now().date().isoformat()
                self.guest=visitor
                self.ticket=nonce()
                self.session=nonce()
                self.challenge=self.qr=None
                self.started=self.last=time.monotonic()
                return {"ticket":self.ticket},200
            if visitor!=self.guest or not self.ticket or not secrets.compare_digest(token,self.ticket):
                return {"error":"expired"},409
            now=time.monotonic()
            valid=self.mobile and now<self.mobile[3] and now-self.owner_at<5
            if action=='print':
                d=details or {}
                if (not valid or d.get('id')!=self.mobile[0] or d.get('paper') is not True
                        or d.get('version')!=self.mobile[1] or now-self.last>15):
                    return {'error':'stale'},409
                if not secrets.compare_digest(self.mobile[2],d['pin']):
                    self.misses+=1
                    if self.misses>=3:self.mobile=None
                    return {'error':'pin'},403
                if not self.submit(d['id'],self.mobile[1],mobile=True):
                    return {'error':'busy'},409
                return {'accepted':True},200
            if action=='leave':self.clear('phone_exit')
            else:self.last=time.monotonic()
            if action=='beat' and valid:
                return {'ok':True,'printable':self.mobile[0],'version':self.mobile[1]},200
            return {"ok":True},200

    def rows(self):
        with closing(sqlite3.connect(self.db.as_uri()+'?mode=ro',uri=True,timeout=2)) as conn:
            return conn.execute("""SELECT photo,filename,uploaded FROM photos WHERE visitor=?
                       AND state='已交付' AND uploaded>=? ORDER BY rowid DESC LIMIT 24""",
                       (self.guest,self.day)).fetchall()

    def record(self,row):
        pid,name,when=row
        if not re.fullmatch(r'P[A-F0-9]{12}',pid) or not re.fullmatch(r'\d{8}_\d{6}_\d{3}_'+pid+r'\.jpg',name):
            raise ValueError("Unexpected upload name")
        key=self.guest+'/'+name
        old=pid+'/'+name
        data=self.engine.lookup(key)
        if not data and self.engine.lookup(old):
            key=old
            data=self.engine.lookup(key)
        data=data or {}
        status=data.get('status','received')
        photo=checked(self.folder,self.folder/key)
        base=self.results/Path(key).with_suffix('')
        art=checked(self.results,base/'result.png') if status in ('ready','drawing','drawn','draw_failed','rejected') else None
        svg=checked(self.results,base/'plotter.svg') if status=='ready' else None
        signature=hashlib.sha256('|'.join([self.session,key,status,rev(photo),rev(art),rev(svg),str(data.get('updated'))]).encode()).hexdigest()
        ok=bool(photo and art and svg and status=='ready' and not self.active and self.engine.available())
        return dict(id=pid,uploaded=when[11:19],status=status,photo=bool(photo),art=bool(art),version=signature,
                    allowed=ok),key,photo,art

    def submit(self,pid,version,mobile=False):
        with self.lock:
            self.expire()
            if self.active or not self.guest:return False
            for row in self.rows():
                if row[0]!=pid:continue
                info,key,_,_=self.record(row)
                if not info['allowed'] or version!=info['version']:return False
                self.mobile=None
                self.active=key
                logging.warning('print request source=%s photo=%s','phone' if mobile else 'desk',pid)
                def gate():
                    with self.lock:
                        self.expire()
                        return bool(self.guest and (not mobile or time.monotonic()-self.owner_at<5) and self.active==key and self.record(row)[0]['version']==version
                                    and self.engine.available())
                def run():
                    try:self.engine.execute(key,gate)
                    except Exception:logging.exception("Drawing request failed")
                    finally:
                        with self.lock:self.active=None
                threading.Thread(target=run,daemon=False).start()
                return True
            return False

def application(station,key,internal,port=PORT):
    app=Flask(__name__,static_folder=None)
    app.config['MAX_CONTENT_LENGTH']=2048
    path='/'+key
    origin=f'http://{ADDR}:{port}'

    @app.before_request
    def guard():
        if request.remote_addr!=ADDR or request.host!=f'{ADDR}:{port}':abort(403)
        if request.path=='/link':
            if request.headers.get('X-Desk-Bridge')!=internal or request.headers.get('Origin'):abort(403)
            return
        if request.headers.get('Sec-Fetch-Site') not in (None,'none','same-origin'):abort(403)
        if request.method=='POST' and (request.headers.get('Origin')!=origin or request.headers.get('X-Desk')!='1'):abort(403)
    @app.after_request
    def secure(r):
        r.headers.update({"Cache-Control":"no-store","X-Frame-Options":"DENY","X-Content-Type-Options":"nosniff",
            "Referrer-Policy":"no-referrer","Content-Security-Policy":"default-src 'self'; img-src 'self' blob:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"})
        return r

    @app.post('/link')
    def link():
        d=request.get_json()
        if not isinstance(d,dict) or not re.fullmatch(r'U[0-9A-F]{16}',str(d.get('visitor'))) or not re.fullmatch(r'[A-Za-z0-9_-]{32}',str(d.get('token'))) or d.get('action') not in ('join','beat','leave','print'):abort(400)
        if d['action']=='print' and (not isinstance(d.get('pin'),str) or not re.fullmatch('[0-9]{4}',d['pin'])):abort(400)
        return station.connect(d['visitor'],d['action'],d['token'],d)

    @app.get(path+'/')
    def index():return send_file(ROOT/'desk.html')
    @app.get(path+'/brand.png')
    def logo():return send_file(ROOT/'logo.png')

    @app.post(path+'/<action>')
    def dispatch(action):
        d=request.get_json()
        if not isinstance(d,dict) or not re.fullmatch('[a-f0-9]{32}',str(d.get('screen',''))):abort(400)
        with station.lock:
            rows=station.expire()
            now=time.monotonic()
            if d['screen']!=station.owner:
                if station.owner and (now-station.owner_at<8 or station.guest):abort(423)
                logging.warning('screen attached mobile_ui=%s',d.get('ui')==3)
                if action!='view':abort(403)
                station.clear()
                station.owner=d['screen']
                station.expire()
            if action=='view':
                station.owner_at=now
                if not station.guest:
                    return dict(code=station.challenge,ttl=max(0,int(station.expires-now)),busy=bool(station.active))
                left=max(0,int(station.until-now+0.99)) if station.until else None
                items=[station.record(r)[0] for r in rows]
                return dict(session=station.session,busy=bool(station.active),remaining=left,
                            items=items,mobile=station.mobile_code(d,items,now))
            if not station.session or d.get('session')!=station.session:abort(403)
            if action=='exit':
                station.clear('screen_exit')
                return {'ok':True}
            if action=='extend' and station.until and station.stage[1]=='ready':
                station.until=now+180
                return {'ok':True}
            if action=='print':
                if d.get('paper') is not True or not station.submit(d.get('id'),d.get('version')):abort(409)
                return {'accepted':True}
            if action in ('photo','art'):
                for row in station.rows():
                    if row[0]==d.get('id'):
                        info,_,photo,art=station.record(row)
                        f=photo if action=='photo' else art
                        if f and info['version']==d.get('version'):
                            return send_file(f,mimetype='image/jpeg' if action=='photo' else 'image/png',conditional=False,etag=False)
            abort(404)

    @app.get(path+'/code/<challenge>')
    def qr(challenge):
        with station.lock:
            station.expire()
            if station.guest or challenge!=station.challenge:abort(404)
            if not station.qr:
                buf=io.BytesIO()
                qrcode.make(station.entry+'#pair='+challenge,box_size=10,border=4).save(buf,format='PNG')
                station.qr=buf.getvalue()
            return send_file(io.BytesIO(station.qr),mimetype="image/png",conditional=False)
    return app

def main():
    import lineart_adapter,lan_address
    cfg=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))
    entry="http://{}:{}/{}/".format(lan_address.resolve(cfg['address']),cfg['port'],(ROOT/'.entrance-key').read_text().strip())
    engine=lineart_adapter.Engine(cfg)
    station=Station(cfg,entry,engine)
    app=application(station,secret('.desk-key'),secret('.bridge-key'))
    server=create_server(app,host=ADDR,port=PORT,threads=6,connection_limit=32,max_request_body_size=4096)
    engine.start()
    server.run()

if __name__=='__main__':
    os.chdir(ROOT)
    (ROOT/'logs').mkdir(exist_ok=True)
    logging.basicConfig(format='%(asctime)s %(levelname)s %(message)s',handlers=[RotatingFileHandler(ROOT/'logs'/'desk.log',maxBytes=700000,backupCount=3,encoding='utf8')])
    try:main()
    except Exception:
        logging.exception("Host unavailable")
        raise SystemExit(1)
