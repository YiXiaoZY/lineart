import server, tempfile, sqlite3, io, json
from pathlib import Path
from PIL import Image
from contextlib import closing
from unittest.mock import patch

def verify():
    with tempfile.TemporaryDirectory(dir=server.ROOT) as tmp:
        base=Path(tmp)
        inbox=base/"uploads"
        inbox.mkdir()
        cfg={"folder":str(inbox),"archive":str(base/"archive"),"delivery":"customer_folder"}
        paths=server.storage(cfg)
        app=server.application(paths,"check",0)
        buf=io.BytesIO()
        Image.new("RGB",(100,80),"orange").save(buf,"PNG")
        def submit(v,r):
            response=app.test_client().post("/check/photo",data=buf.getvalue(),headers={
                "X-Photo":"1","X-Visitor":v*32,"X-Submission":r*32})
            assert response.status_code==200,response.status_code
            return response.get_data(as_text=True)
        first=submit("1","1")
        assert first==submit("1","1")
        app=server.application(server.storage(cfg),"check",0)
        buf=io.BytesIO()
        Image.new("RGB",(100,80),"blue").save(buf,"PNG")
        second=submit("1","2")
        assert second==submit("1","2")
        third=submit("2","1")
        assert len({first,second,third})==3
        with closing(sqlite3.connect(paths[3])) as db:
            rows=db.execute("select photo,visitor,filename,state from photos").fetchall()
        assert len(rows)==3 and len(set(x[1] for x in rows))==2
        visitors={photo:visitor for photo,visitor,_,_ in rows}
        assert visitors[first]==visitors[second]!=visitors[third]
        assert {p.name for p in inbox.iterdir()}==set(visitors.values())
        assert sorted(len(list(p.iterdir())) for p in inbox.iterdir())==[1,2]
        for photo,visitor,name,state in rows:
            path=inbox/visitor/name
            assert photo in name and state=="已交付"
            assert path.read_bytes()==(paths[1]/visitor/name).read_bytes()
            with Image.open(path) as im:
                im.load()
                assert im.format=="JPEG" and im.size==(100,80)
        server.qrcode.make("test").save(base/"qr.png")
        print("PASS: 2 visitor folders (2+1 photos), restart, retry, JPEG, archive, SQLite, QR")
        app=server.application(paths,"check",3)
        client=app.test_client()
        def headers(v,r):
            return {"X-Photo":"1","X-Visitor":v*32,"X-Submission":r*32}
        def post(v,r,body):
            return app.test_client().post("/check/photo",data=body,headers=headers(v,r))
        def quota(v):
            return client.post("/check/allowance",headers=headers(v,"0")).json
        assert quota("1")["receipt"]==second
        assert submit("1","2")==second
        assert post("1","3",buf.getvalue()).status_code==429
        assert post("3","1",b"broken").status_code==400 and not quota("3")["remaining"]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(2) as pool:
            statuses=list(pool.map(lambda r:post("3",r,buf.getvalue()).status_code,["1","2"]))
        assert sorted(statuses)==[200,429] and 170<=quota("3")["remaining"]<=180
        assert len(list(inbox.glob("*/*.jpg")))==4
        from datetime import datetime,timedelta
        with closing(sqlite3.connect(paths[3])) as db:
            db.execute("UPDATE photos SET uploaded=?",((datetime.now().astimezone()-timedelta(minutes=4)).isoformat(),))
            db.commit()
        assert not quota("3")["remaining"] and post("3","3",buf.getvalue()).status_code==200
        print("PASS: 3 minutes, concurrent submissions, retry, invalid input, expiry")
        state=base/"state.json"
        client=server.application(paths,"check",3,state).test_client()
        name=next(n for p,_,n,_ in rows if p==second)
        key=visitors[second]+"/"+name
        def query(v="1"):
            return client.post("/check/progress",headers={"X-Photo":"1","X-Visitor":v*32,"X-Receipt":second})
        assert query("2").status_code==404
        assert query().json=={"status":"unavailable"}
        state.write_text("{}")
        assert query().json=={"status":"received"}
        for status in ["new","generating","drawing","drawn","gen_failed","draw_failed","rejected","skipped"]:
            state.write_text(json.dumps({key:{"status":status,"error":"private","path":"private"}}))
            assert query().json=={"status":status}
        state.write_text(json.dumps({key:{"status":"ready","found":"12:00"},
            "a":{"status":"ready","found":"11:00"},"b":{"status":"drawing"},
            "c":{"status":"generating"},"d":{"status":"ready","found":"13:00"}}))
        assert query().json=={"status":"ready","ahead":2}
        state.write_text("{")
        assert query().json=={"status":"unavailable"}
        print("PASS: private progress, missing state, queue order, completion, failure")
if __name__=="__main__":verify()
