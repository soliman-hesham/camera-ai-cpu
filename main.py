import numpy as np, os, json, time, sqlite3, threading, requests, cv2
import secrets, base64
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from detector import PersonDetector

CFG = json.load(open(os.environ.get("CONFIG", "config.json")))
DATA = CFG["data_dir"]; os.makedirs(f"{DATA}/snaps", exist_ok=True)
DB = f"{DATA}/events.db"
def db():
    c = sqlite3.connect(DB, timeout=10); c.row_factory = sqlite3.Row; return c
with db() as c:
    c.execute("create table if not exists events(id integer primary key, ts real, camera text, kind text, persons integer, conf real, snap text, demo integer, boxes text)")
    try: c.execute("alter table events add column boxes text")  # migration for databases created before bbox storage
    except sqlite3.OperationalError: pass
STATE = {}; LOCK = threading.Lock(); STATS = {"infer_ms": [], "frames": 0}

def alert(ev):
    a = CFG["alerts"]; msg = f"[{ev['kind']}] {ev['camera']} persons={ev['persons']} conf={ev['conf']:.2f}"
    if a.get("log"): print("ALERT", msg, flush=True)
    try:
        if a.get("webhook_url"): requests.post(a["webhook_url"], json=ev, timeout=5)
        if a.get("telegram_bot_token") and a.get("telegram_chat_id"):
            requests.post(f"https://api.telegram.org/bot{a['telegram_bot_token']}/sendMessage",
                          json={"chat_id": a["telegram_chat_id"], "text": msg}, timeout=5)
    except Exception as e: print("alert failed", e, flush=True)

def side(p, l):
    (x1, y1), (x2, y2) = l
    return (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)

def crossed(a, b, l):
    """True if segment a->b crosses line segment l."""
    s1, s2 = side(a, l), side(b, l)
    if s1 == 0 or s1 * s2 > 0: return False
    (x1, y1), (x2, y2) = l
    dx, dy = x2 - x1, y2 - y1
    t = ((b[0] - x1) * dx + (b[1] - y1) * dy) / float(dx * dx + dy * dy)
    return 0 <= t <= 1

def worker(cam, det):
    src = cam["url"]; loop_file = False
    if src.startswith("file:"):  # local video file played as a looped fake camera (demo/testing)
        src = src[5:]; loop_file = True
    st = STATE[cam["id"]] = {"name": cam["name"], "status": "connecting", "fps": 0, "last_event": None, "demo": "127.0.0.1" in cam["url"] or "demo" in cam["name"].lower() or loop_file,
                             "people_now": 0, "line_in": 0, "line_out": 0, "has_zone": bool(cam.get("zone")), "has_line": bool(cam.get("line")), "live": None}
    bg = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=32, detectShadows=False)
    last_det = 0; last_ev = {}; n = 0; t0 = time.time(); tracks = {}; nid = 0
    def emit(kind, boxes, f, now, cooldown):
        if now - last_ev.get(kind, 0) < cooldown: return
        last_ev[kind] = now
        snap = f"{int(now)}_{cam['id']}_{kind}.jpg"; cv2.imwrite(f"{DATA}/snaps/{snap}", f)
        dets = [{"class": "person", "conf": round(float(s), 3),
                 "bbox": [round(x / W, 4), round(y / H, 4), round(w / W, 4), round(h / H, 4)]} for (x, y, w, h, s) in boxes]
        ev = {"ts": now, "camera": cam["id"], "kind": kind, "persons": len(boxes), "conf": max([b[4] for b in boxes] or [0]), "snap": snap, "demo": int(st["demo"]),
              "boxes": {"frame": [W, H], "detections": dets}}
        with db() as c: c.execute("insert into events(ts,camera,kind,persons,conf,snap,demo,boxes) values(?,?,?,?,?,?,?,?)",
                                  tuple(ev[k] for k in ("ts","camera","kind","persons","conf","snap","demo")) + (json.dumps(ev["boxes"]),))
        st["last_event"] = now; alert(ev)
    while True:
        cap = cv2.VideoCapture(src) if loop_file else cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            st["status"] = "offline, retrying"; time.sleep(3); continue
        st["status"] = "online"
        while True:
            ok, f = cap.read()
            if not ok:
                if loop_file: cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue
                st["status"] = "stream lost, reconnecting"; break
            n += 1; H, W = f.shape[:2]
            if time.time() - t0 > 5: st["fps"] = round(n / (time.time() - t0), 1); n = 0; t0 = time.time()
            small = cv2.resize(f, (320, int(320 * H / W)))
            mask = cv2.medianBlur(bg.apply(small), 5)
            motion = (mask > 0).mean() * 100; st["motion_pct"] = round(motion, 2)
            now = time.time()
            if motion >= CFG["motion_min_area_pct"] and now - last_det >= CFG["detect_every_n_seconds"]:
                last_det = now; t = time.time()
                boxes = det.detect(f); ms = (time.time() - t) * 1000
                STATS["infer_ms"] = (STATS["infer_ms"] + [ms])[-200:]; STATS["frames"] += 1
                zone = [(int(x * W), int(y * H)) for x, y in cam.get("zone", [])]
                line = [(x * W, y * H) for x, y in cam["line"]] if cam.get("line") else None
                # simple centroid tracker (bottom-center of box)
                pts = [((x + w / 2, y + h), b) for b in boxes for (x, y, w, h, _) in [b]]
                used = set(); new_tracks = {}
                for pt, b in pts:
                    best = None; bd = 0.12 * W
                    for tid, tr in tracks.items():
                        d = ((tr["c"][0] - pt[0]) ** 2 + (tr["c"][1] - pt[1]) ** 2) ** 0.5
                        if tid not in used and d < bd: best, bd = tid, d
                    if best is None: nid += 1; best = nid; new_tracks[best] = {"c": pt}
                    else:
                        used.add(best); new_tracks[best] = {"c": pt}
                        if line and crossed(tracks[best]["c"], pt, line):
                            d = "in" if side(pt, line) > 0 else "out"; st["line_" + d] += 1
                            pending.append("line_" + d)
                tracks = new_tracks
                in_zone = [b for pt, b in pts if zone and cv2.pointPolygonTest(np.array(zone, np.int32), pt, False) >= 0]
                st["people_now"] = len(boxes)
                for (x, y, w, h, s) in boxes:
                    inz = any(b is bb for bb in in_zone)
                    col = (0, 0, 255) if inz else (0, 255, 0)
                    cv2.rectangle(f, (x, y), (x + w, y + h), col, 2); cv2.putText(f, f"person {s:.2f}", (x, max(y - 5, 12)), 0, 0.5, col, 1)
                if zone: cv2.polylines(f, [np.array(zone, np.int32)], True, (0, 165, 255), 2)
                if line: cv2.line(f, (int(line[0][0]), int(line[0][1])), (int(line[1][0]), int(line[1][1])), (255, 200, 0), 2)
                cv2.putText(f, f"{'TEST VIDEO ' if st['demo'] else ''}in:{st['line_in']} out:{st['line_out']} now:{len(boxes)}", (8, 20), 0, 0.6, (255, 255, 255), 2)
                st["live"] = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
                for k in pending: emit(k, boxes, f, now + 0.001 * len(k), 0)
                pending.clear()
                if in_zone: emit("zone", in_zone, f, now, CFG["event_cooldown_seconds"])
                if boxes: emit("person", boxes, f, now, CFG["event_cooldown_seconds"])
            time.sleep(max(0, 1 / CFG["target_fps"] - 0.001) if st["demo"] else 0)
        cap.release(); time.sleep(2)

pending = []

app = FastAPI(title="Camera AI prototype")
AUTH = CFG.get("auth", {"user": "admin", "password": "demo1234"})
@app.middleware("http")
async def basic_auth(request: Request, call_next):
    if request.url.path == "/api/health" or os.environ.get("DASH_AUTH") == "off": return await call_next(request)
    h = request.headers.get("authorization", "")
    ok = False
    if h.lower().startswith("basic "):
        try:
            u, _, p = base64.b64decode(h[6:]).decode().partition(":")
            ok = secrets.compare_digest(u, AUTH["user"]) and secrets.compare_digest(p, AUTH["password"])
        except Exception: pass
    if not ok: return Response("Login required", 401, headers={"WWW-Authenticate": 'Basic realm="cameras"'})
    return await call_next(request)
@app.get("/api/health")
def health(): return {"ok": True}
@app.post("/api/alert-test")
def alert_test():
    ev = {"ts": time.time(), "camera": "test", "kind": "test", "persons": 0, "conf": 1.0, "snap": "", "demo": 1}
    with db() as c: c.execute("insert into events(ts,camera,kind,persons,conf,snap,demo) values(?,?,?,?,?,?,?)", tuple(ev[k] for k in ("ts","camera","kind","persons","conf","snap","demo")))
    alert(ev); return {"sent": True, "channels": [k for k, v in CFG["alerts"].items() if v]}
@app.get("/api/summary")
def summary(hours: int = 24):
    since = time.time() - hours * 3600
    with db() as c: rows = [dict(r) for r in c.execute("select * from events where ts>? and kind='person' order by ts", (since,))]
    per = {}
    for r in rows: per.setdefault(r["camera"], []).append(r)
    facts = {cam: {"events": len(v), "max_persons": max(x["persons"] for x in v), "first": time.strftime("%H:%M", time.localtime(v[0]["ts"])), "last": time.strftime("%H:%M", time.localtime(v[-1]["ts"]))} for cam, v in per.items()}
    text = f"Last {hours}h: {len(rows)} person events. " + "; ".join(f"{c}: {f['events']} events between {f['first']} and {f['last']}, up to {f['max_persons']} people" for c, f in facts.items()) if rows else f"Last {hours}h: no person events."
    out = {"facts": facts, "summary": text, "source": "rule-based (no LLM configured)", "label": "Demo data from a test video" if any(r["demo"] for r in rows) else ""}
    llm = CFG.get("llm", {})
    if llm.get("base_url") and rows:
        try:
            r = requests.post(llm["base_url"].rstrip("/") + "/chat/completions", headers={"Authorization": "Bearer " + llm.get("api_key", "")}, timeout=30,
                json={"model": llm.get("model", "auto"), "messages": [{"role": "system", "content": "Summarize camera events in 2-3 sentences using ONLY the given facts. No guesses."}, {"role": "user", "content": json.dumps(facts)}]})
            out["summary"] = r.json()["choices"][0]["message"]["content"]; out["source"] = "LLM (OpenAI-compatible endpoint from config), facts computed from the event database"
        except Exception as e: out["llm_error"] = str(e)[:100]
    return out
@app.on_event("startup")
def start():
    det = PersonDetector(CFG["model_path"], CFG["person_conf"])
    cams = CFG["cameras"]
    if os.environ.get("SHARD"):  # e.g. SHARD=0/4: this process handles every 4th camera starting at 0
        i, n = map(int, os.environ["SHARD"].split("/")); cams = cams[i::n]
    for cam in cams: threading.Thread(target=worker, args=(cam, det), daemon=True).start()
@app.get("/api/status")
def status():
    i = STATS["infer_ms"]
    return {"cameras": {k: {x: y for x, y in v.items() if x != "live"} for k, v in STATE.items()}, "inference_ms_avg": round(sum(i) / len(i), 1) if i else None, "inference_runs": STATS["frames"], "model": "YOLOX-nano 416 CPU"}
@app.get("/api/events")
def events(limit: int = 50, camera: str = "", kind: str = ""):
    w = [x for x, v in (("camera=?", camera), ("kind=?", kind)) if v]
    args = [v for v in (camera, kind) if v] + [limit]
    with db() as c:
        q = "select * from events " + ("where " + " and ".join(w) + " " if w else "") + "order by ts desc limit ?"
        out = []
        for r in c.execute(q, args):
            d = dict(r)
            try: d["boxes"] = json.loads(d["boxes"]) if d.get("boxes") else None
            except Exception: d["boxes"] = None
            out.append(d)
        return out
@app.get("/snap/{name}")
def snap(name: str): return FileResponse(f"{DATA}/snaps/{os.path.basename(name)}")
@app.get("/", response_class=HTMLResponse)
def index(): return open(os.path.join(os.path.dirname(__file__), "dashboard.html")).read()

@app.get("/live/{cam}.jpg")
def live(cam: str):
    b = STATE.get(cam, {}).get("live")
    return Response(b or b"", media_type="image/jpeg")
@app.get("/api/stats")
def stats(hours: int = 24):
    since = time.time() - hours * 3600
    with db() as c:
        rows = c.execute("select cast((ts-?)/3600 as int) b, kind, count(*) n from events where ts>? group by b, kind", (since, since)).fetchall()
    out = {}
    for r in rows: out.setdefault(r["kind"], {})[r["b"]] = r["n"]
    return {"hours": hours, "by_kind_per_hour_bucket": out}

def cleanup_loop():
    days = CFG.get("retention_days", 7)
    while True:
        cutoff = time.time() - days * 86400
        try:
            with db() as c:
                old = [r["snap"] for r in c.execute("select snap from events where ts<? and snap!=''", (cutoff,))]
                c.execute("delete from events where ts<?", (cutoff,))
            for f in old:
                try: os.remove(f"{DATA}/snaps/{f}")
                except OSError: pass
        except Exception as e: print("cleanup failed", e, flush=True)
        time.sleep(3600)
threading.Thread(target=cleanup_loop, daemon=True).start()

@app.get("/api/ask")
def ask(q: str):
    """Rule-based question answering over the event database (Arabic/English keywords). Not an LLM."""
    t = q.lower(); now = time.time()
    if any(w in t for w in ("امبارح", "yesterday")): lo, hi, lab = now - 172800, now - 86400, "yesterday (24-48 h ago)"
    elif any(w in t for w in ("ساعة", "hour")): lo, hi, lab = now - 3600, now, "last hour"
    elif any(w in t for w in ("اسبوع", "أسبوع", "week")): lo, hi, lab = now - 7 * 86400, now, "last 7 days"
    else: lo, hi, lab = now - 86400, now, "last 24 hours"
    import re
    if any(w in t for w in ("منطقة", "zone", "ممنوع")): kind = "zone"
    elif any(w in t for w in ("دخل", "داخل")) or re.search(r"\b(in|entered|enter)\b", t): kind = "line_in"
    elif any(w in t for w in ("خرج", "خارج")) or re.search(r"\b(out|left|exit)\b", t): kind = "line_out"
    elif any(w in t for w in ("اختبار", "test")): kind = "test"
    else: kind = "person"
    with db() as c:
        r = c.execute("select count(*) n, max(ts) last, max(persons) mx from events where kind=? and ts between ? and ?", (kind, lo, hi)).fetchone()
    names = {"line_in": "line crossings IN", "line_out": "line crossings OUT", "zone": "zone events", "person": "person detection events", "test": "test alerts"}
    last = time.strftime("%H:%M", time.localtime(r["last"])) if r["last"] else "-"
    return {"answer": f"{r['n']} {names[kind]} - {lab}. Last at {last}. Max people in one event: {r['mx'] or 0}.", "kind": kind, "period": lab, "source": "rule-based keyword matching over the events table (not an LLM)", "demo_data": True}
