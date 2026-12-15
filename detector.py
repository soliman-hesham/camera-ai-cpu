import cv2, numpy as np, onnxruntime as ort

class PersonDetector:
    """YOLOX-nano (COCO, Apache-2.0) on CPU via onnxruntime. Detects 'person' (class 0)."""
    def __init__(self, path, conf=0.4, nms=0.45, size=416, threads=1):
        so = ort.SessionOptions(); so.intra_op_num_threads = threads
        self.s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name
        self.conf, self.nms, self.size = conf, nms, size
        g = []
        for st in (8, 16, 32):
            n = size // st
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            g.append((np.stack((xv, yv), 2).reshape(-1, 2), np.full((n * n, 1), st)))
        self.grid = np.concatenate([a for a, _ in g]); self.strides = np.concatenate([b for _, b in g])

    def detect(self, frame):
        h, w = frame.shape[:2]; r = min(self.size / h, self.size / w)
        img = cv2.resize(frame, (int(w * r), int(h * r)))
        canvas = np.full((self.size, self.size, 3), 114, np.uint8); canvas[:img.shape[0], :img.shape[1]] = img
        x = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.s.run(None, {self.inp: x})[0][0]
        xy = (out[:, :2] + self.grid) * self.strides; wh = np.exp(out[:, 2:4]) * self.strides
        score = out[:, 4] * out[:, 5]  # objectness * person class
        m = score > self.conf
        if not m.any(): return []
        xy, wh, sc = xy[m], wh[m], score[m]
        boxes = np.concatenate([xy - wh / 2, wh], 1) / r
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), sc.tolist(), self.conf, self.nms)
        res = []
        for i in np.array(idx).flatten():
            x0, y0, bw, bh = boxes[i]
            res.append((int(max(x0, 0)), int(max(y0, 0)), int(min(bw, w)), int(min(bh, h)), float(sc[i])))
        return res
