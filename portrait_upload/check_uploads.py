"""Read-only operator check. Never publish images to the watched folder."""
from pathlib import Path
from datetime import datetime
from urllib.request import build_opener, ProxyHandler
from contextlib import closing
import sqlite3, json, shutil, hashlib
import server
from PIL import Image

def inspect_files(folder,archive,row,per_visitor):
    photo,user,name,at,state=row
    dest=folder/user/name if per_visitor else folder/name
    legacy=folder/photo/name
    layout="用户目录" if per_visitor else "单层目录"
    if per_visitor and not dest.exists() and legacy.is_file():
        dest=legacy
        layout="旧照片目录"
    saved=archive/user/name
    if not dest.is_file():return "未找到交接件，请核对下游"
    if not saved.is_file():return "存档缺失"
    try:
        with dest.open('rb') as left, saved.open('rb') as right:
            if hashlib.file_digest(left,'sha256').digest()!=hashlib.file_digest(right,'sha256').digest():
                return "两份内容不一致"
        with Image.open(dest) as img:
            img.load()
            return f"{state} · {layout} · {img.width}×{img.height} · 两份一致"
    except (OSError, ValueError, Image.DecompressionBombError):
        return "读取失败，请核查文件"

def main():
    root=server.ROOT
    cfg=json.loads((root/'config.json').read_text(encoding='utf-8-sig'))
    folder=root/cfg['folder']
    archive=root/cfg['archive']
    print("一笔画像  |  主机收件检查    ",datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    try:
        key=(root/'.entrance-key').read_text(encoding='ascii').strip()
        if cfg['address']=='auto':
            import re
            url=re.search(r'href="(http://[0-9.]+:[0-9]+/[a-zA-Z0-9_-]+/)"',(root/'扫码入口.html').read_text(encoding="utf8"))[1]
        else:
            url=f"http://{cfg['address']}:{cfg['port']}/{key}/"
        with build_opener(ProxyHandler({})).open(url,timeout=3) as page:
            ok=page.status==200 and b'drawing.visitor' in page.read()
        print("本机上传页面", "可访问" if ok else "异常")
    except (OSError,TypeError,ValueError):
        print("本机上传页面无法访问，请检查服务和主机地址")
    print("交接目录",folder)
    for label,path in [('交接',folder),('存档',archive)]:
        if not path.is_dir():
            print(label,"目录不存在")
            continue
        free=shutil.disk_usage(path).free
        print(f"{label}盘可用 {free/1024**3:.1f} GB", "空间不足" if free<512*1024**2 else "")
    db=archive/'上传记录.sqlite3'
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)) as conn:
        today=datetime.now().date().isoformat()
        count,users=conn.execute("SELECT count(*),count(distinct visitor) FROM photos WHERE uploaded LIKE ? AND state='已交付'",(today+'%',)).fetchone()
        pending=conn.execute("SELECT count(*) FROM photos WHERE state!='已交付'").fetchone()[0]
        print(f"今日交付 {count} 张 · 访客 {users} 个 · 累计待核对 {pending} 条")
        print("最近 10 次提交（不代表绘画完成）")
        for row in conn.execute("SELECT photo,visitor,filename,uploaded,state FROM photos ORDER BY rowid DESC LIMIT 10"):
            print(row[3][:19].replace('T',' '),row[1],row[0],inspect_files(folder,archive,row,cfg.get('delivery')=='customer_folder'))
        if pending:
            print("待核对编号，切勿直接重复投递")
            for record in conn.execute("SELECT photo FROM photos WHERE state!='已交付' ORDER BY rowid DESC LIMIT 20"):
                print(record[0])
if __name__=='__main__':main()
