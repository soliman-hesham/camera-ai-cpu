# CPU-only camera AI: motion gate, YOLOX-nano person detection, event log and dashboard

A small, self-contained video pipeline that runs on a CPU with no GPU and no cloud service: it reads
an RTSP or HTTP camera stream (or a video file), uses OpenCV motion detection to skip empty frames,
runs YOLOX-nano through ONNX Runtime to find people, writes every event with a JPEG snapshot to
SQLite, and serves a dashboard with the annotated live view, a zone, a line-crossing counter, an hourly
chart and a rule-based Q&A box.

![The dashboard, running on the bundled test video](docs/screenshots/01-dashboard.png)

**Python 3.11+ · OpenCV + ONNX Runtime + FastAPI · MIT (the bundled YOLOX-nano model is Apache-2.0)**

## Why it is built this way

Most "camera AI" demos assume a GPU or a paid cloud API. A shop, a clinic or a small factory usually
has neither, and it does have an old PC. This pipeline is built to stay usable on one CPU core: motion
detection filters the frames, and only a moving frame is sent to the detector.

Measured on the machine this was built on (one vCPU, no GPU, `threads=1` in `detector.py`):
**27.9 ms average per YOLOX-nano frame at 416×416 over 80 runs**, with the reader holding **2.8 fps**
and detection capped at one every 0.5 s (`detect_every_n_seconds`). Your numbers will differ; the
dashboard prints the live average so you can see them on your own hardware.

## What it does

1. **Read** a stream (`rtsp://…`, `http://…`, or `file:` for a local video) in a thread per camera.
2. **Motion gate**: MOG2 background subtraction on a 320-px copy; below `motion_min_area_pct` the
   frame is skipped.
3. **Detect**: YOLOX-nano ONNX, person class only, NMS, boxes mapped back to the frame.
4. **Track and count**: a simple centroid tracker; a zone polygon counts people inside it, a line
   counts crossings in and out.
5. **Log**: every event goes to SQLite with kind, person count, max confidence, a JPEG snapshot and
   the bounding boxes.
6. **Serve**: FastAPI serves the dashboard, the annotated live JPEG, snapshots, and the JSON API.

The dashboard shows status, read fps, motion %, people now, line in/out, the model and the live
inference average, a 24-hour summary, an hourly bar chart, an event grid with thumbnails and a filter
per event kind, and an "ask" box that answers from the event table.

![The event grid and hourly chart](docs/screenshots/02-events.png)

## Quick start

```bash
pip install -r requirements.txt
python -m uvicorn main:app --host 0.0.0.0 --port 7860
# open http://localhost:7860
```

The shipped `config.json` points at `vtest.avi`, the OpenCV sample pedestrian video, so the demo runs
with no camera and every event it logs is labelled **demo** in the database and in the UI. To use a
real camera, change `cameras[0].url` to your RTSP URL and drop the `demo` from the camera name.

Docker:

```bash
docker build -t camera-ai .
docker run -p 7860:7860 camera-ai
```

The image installs pinned dependencies and starts uvicorn on port 7860. The Dockerfile turns the
dashboard login off (`DASH_AUTH=off`) because it is meant for a throwaway demo; remove that line to
keep HTTP basic auth from `config.json`.

## Configuration (`config.json`)

| Key | What it does |
| --- | --- |
| `model_path` | Path to the YOLOX-nano ONNX file |
| `person_conf` | Confidence threshold for a person (0.4) |
| `motion_min_area_pct` | % of the frame that must change before detection runs |
| `detect_every_n_seconds` | Minimum gap between detections (0.5) |
| `event_cooldown_seconds` | Minimum gap between two events of the same kind (10) |
| `target_fps` | Reader pace for file sources |
| `cameras[]` | `id`, `name`, `url`, optional `zone` polygon and `line`, both in 0..1 coordinates |
| `auth` | HTTP basic credentials for the dashboard |
| `llm` | Optional OpenAI-compatible endpoint used only to rewrite the summary sentence |
| `alerts` | `log`, `webhook_url`, `telegram_bot_token`, `telegram_chat_id` |
| `retention_days` | Snapshots and events older than this are deleted hourly |

`SHARD=0/4` in the environment makes one process handle every fourth camera, so you can spread many
cameras over a few CPU cores.

## API

`/api/status`, `/api/events?limit=&kind=`, `/api/stats`, `/api/summary?hours=`, `/api/ask?q=`,
`/api/health`, `POST /api/alert-test`, `/live/<cam>.jpg`, `/snap/<file>`.

## What it does not do

- **No accuracy benchmark.** There is no labelled test set here, so there are no precision/recall
  numbers, and none should be assumed.
- **No face recognition, no identity, no attributes.** It counts people.
- **No production hardening.** One process, SQLite, no queue, no HA; the tracker is a centroid
  tracker that will confuse people who cross each other.
- **No real cameras tested.** The demo runs on a file; RTSP reconnection is a simple retry loop.
- **Alerts need your own credentials.** The webhook and Telegram paths are wired but you supply the
  URL or bot token; nothing is configured.
- **The Q&A is keyword matching**, not a language model, unless you point `llm.base_url` at an
  OpenAI-compatible endpoint.

## Running it on a real camera: what to expect

Point `cameras[].url` at your stream and leave the rest alone. Expect 2–3 fps of analysis on one
core with this model; if that is too slow, raise `detect_every_n_seconds` or lower `size` in
`detector.py`. Test on footage you own. Recording people carries legal duties in most countries
(notice, retention limits, access control); this repo gives you the retention setting and nothing
else.

## Files

| File | What it holds |
| --- | --- |
| `main.py` | FastAPI app, the per-camera worker thread, motion gate, tracking, zone/line counting, SQLite log, alerts, API |
| `detector.py` | YOLOX-nano decoding and NMS on ONNX Runtime |
| `dashboard.html` | The single-page dashboard (no build step) |
| `config.json` | Cameras, thresholds, alerts, retention |
| `Dockerfile` | Pinned image, port 7860 |

## Licence

MIT for this code; `yolox_nano.onnx` is YOLOX-nano (Megvii) under Apache-2.0, and `vtest.avi` is the
OpenCV sample pedestrian clip. See `LICENSE`.

---

## بالعربي

خط تحليل كاميرات **بدون كارت شاشة**: يقرأ RTSP أو ملف فيديو، يستخدم فرق الحركة في OpenCV لتخطي
الفريمات الفاضية، ويشغّل YOLOX-nano على المعالج (ONNX Runtime) لكشف الأشخاص، ويسجل كل حدث في SQLite
مع صورة، ويعرض لوحة تحكم فيها الصورة الحية مع المربعات، ومنطقة ومنطقة عدّ خط، ورسم بالساعة، وصندوق
سؤال بالعربي والإنجليزي.

**الأرقام المقاسة على جهاز الاختبار** (نواة واحدة، بدون GPU): حوالي **27.9 مللي ثانية** للفريم
(416×416) في المتوسط على 80 تشغيل، والقراءة عند 2.8 فريم/ثانية مع كشف كل نصف ثانية. الأرقام بتظهر
مباشرة على اللوحة عندك.

**التشغيل:** `pip install -r requirements.txt` ثم `python -m uvicorn main:app --port 7860` وافتح
`http://localhost:7860`. الملف المضبوط في `config.json` هو فيديو اختبار مرفق مع المشروع، وكل حدث منه
متعلّم **demo** في الواجهة وقاعدة البيانات. لكاميرا حقيقية: غيّر `cameras[0].url` إلى رابط RTSP.

**اللي مش بيعمله:** مفيش قياس دقة (مفيش dataset)، ولا تعرف على الوجوه، ولا نسخة إنتاجية (SQLite
وعملية واحدة)، والتنبيهات (Webhook/Telegram) محتاجة بياناتك أنت، والسؤال والجواب مطابقة كلمات مش
موديل لغوي. استخدمه على كاميراتك وفقط، والتصوير له التزامات قانونية في معظم الدول.
