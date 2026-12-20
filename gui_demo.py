"""
Giao dien nhan dien rac thai (YOLOv8n - TACO, 5 lop) - chay bang onnxruntime, KHONG can PyTorch.

Cai dat (khuyen dung Python 3.12):
    py -3.12 -m pip install onnxruntime pillow numpy
Chay giao dien:
    py -3.12 gui_demo.py
Chay nhanh khong giao dien (luu anh ket qua):
    py -3.12 gui_demo.py anh_rac.jpg
Can co file best.onnx nam cung thu muc voi file nay.
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "best.onnx")
NAMES = ["plastic", "paper", "glass", "metal", "other"]
GROUP = {"plastic": "Rác tái chế", "paper": "Rác tái chế", "glass": "Rác tái chế",
         "metal": "Rác tái chế", "other": "Rác còn lại"}
COLORS = {"plastic": "#2563eb", "paper": "#16a34a", "glass": "#f59e0b",
          "metal": "#06b6d4", "other": "#dc2626"}
IMGSZ = 640
IOU_NMS = 0.45
DEFAULT_CONF = 0.15     # F1 cao nhat cua mo hinh o conf ~0,11 (xem Chuong 5)

_session = None
def get_session():
    global _session
    if _session is None:
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError("Khong tim thay best.onnx canh file gui_demo.py")
        _session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    return _session

def letterbox(img, size=IMGSZ):
    w, h = img.size
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    resized = resize_bilinear(np.asarray(img, dtype=np.float32), nw, nh)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    return canvas, r, dx, dy

def resize_bilinear(a, nw, nh):
    """Noi suy song tuyen tinh giong cv2.INTER_LINEAR (khong lam muot khi thu nho), de ket qua khop Ultralytics."""
    h, w = a.shape[:2]
    xs = np.clip((np.arange(nw) + 0.5) * w / nw - 0.5, 0, w - 1)
    ys = np.clip((np.arange(nh) + 0.5) * h / nh - 0.5, 0, h - 1)
    x0 = np.floor(xs).astype(int); x1 = np.minimum(x0 + 1, w - 1); wx = (xs - x0)[None, :, None]
    y0 = np.floor(ys).astype(int); y1 = np.minimum(y0 + 1, h - 1); wy = (ys - y0)[:, None, None]
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return np.clip(np.rint(top * (1 - wy) + bot * wy), 0, 255).astype(np.uint8)

def iou_one(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (a + b - inter + 1e-9)

def nms(boxes, scores, thr):
    order = scores.argsort()[::-1]; keep = []
    while order.size:
        i = order[0]; keep.append(i)
        if order.size == 1: break
        order = order[1:][iou_one(boxes[i], boxes[order[1:]]) <= thr]
    return keep

def detect(img, conf=DEFAULT_CONF):
    """img: PIL RGB. Tra ve list (ten_lop, conf, x1, y1, x2, y2) theo toa do anh goc."""
    sess = get_session()
    W, H = img.size
    lb, r, dx, dy = letterbox(img)
    x = lb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]      # (4+nc, 8400)
    out = out.T                                                       # (8400, 4+nc)
    scores_all = out[:, 4:]
    cls = scores_all.argmax(1); sc = scores_all.max(1)
    m = sc >= conf
    out, cls, sc = out[m], cls[m], sc[m]
    if len(sc) == 0: return []
    cx, cy, w, h = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    # NMS theo tung lop (dich cac lop ra xa nhau bang offset)
    keep = nms(boxes + cls[:, None] * 4096, sc, IOU_NMS)
    res = []
    for i in keep:
        x1, y1, x2, y2 = boxes[i]
        x1 = np.clip((x1 - dx) / r, 0, W); x2 = np.clip((x2 - dx) / r, 0, W)
        y1 = np.clip((y1 - dy) / r, 0, H); y2 = np.clip((y2 - dy) / r, 0, H)
        res.append((NAMES[cls[i]], float(sc[i]), float(x1), float(y1), float(x2), float(y2)))
    res.sort(key=lambda t: -t[1])
    return res

def load_image(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")

def draw(img, dets):
    out = img.copy(); d = ImageDraw.Draw(out)
    fs = max(14, img.size[0] // 55)
    try: font = ImageFont.truetype("arial.ttf", fs)
    except Exception:
        try: font = ImageFont.truetype("DejaVuSans.ttf", fs)
        except Exception: font = ImageFont.load_default()
    lw = max(2, img.size[0] // 400)
    for name, c, x1, y1, x2, y2 in dets:
        col = COLORS[name]
        d.rectangle([x1, y1, x2, y2], outline=col, width=lw)
        label = f"{name} {c:.2f}"
        tw = d.textbbox((0, 0), label, font=font)
        th = tw[3] - tw[1] + 6; tww = tw[2] - tw[0] + 8
        d.rectangle([x1, max(0, y1 - th), x1 + tww, max(th, y1)], fill=col)
        d.text((x1 + 4, max(0, y1 - th) + 2), label, fill="white", font=font)
    return out

def summarize(dets):
    g = {"Rác tái chế": 0, "Rác còn lại": 0}
    for name, *_ in dets: g[GROUP[name]] += 1
    return g

# ---------------------------------------------------------------- GUI
def run_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import ImageTk

    root = tk.Tk()
    root.title("Phân loại rác thải tại nguồn bằng YOLO (TACO - 5 lớp)")
    root.geometry("1150x700")
    state = {"img": None, "path": None}

    top = ttk.Frame(root, padding=8); top.pack(fill="x")
    ttk.Button(top, text="Chọn ảnh...", command=lambda: choose()).pack(side="left")
    ttk.Label(top, text="   Ngưỡng tin cậy:").pack(side="left")
    conf_var = tk.DoubleVar(value=DEFAULT_CONF)
    conf_lbl = ttk.Label(top, text=f"{DEFAULT_CONF:.2f}", width=5); 
    scale = ttk.Scale(top, from_=0.05, to=0.90, variable=conf_var, length=220,
                      command=lambda v: conf_lbl.config(text=f"{float(v):.2f}"))
    scale.pack(side="left", padx=6); conf_lbl.pack(side="left")
    ttk.Button(top, text="Nhận diện lại", command=lambda: run()).pack(side="left", padx=10)
    ttk.Button(top, text="Lưu ảnh kết quả", command=lambda: save()).pack(side="left")

    main = ttk.Frame(root, padding=(8, 0, 8, 8)); main.pack(fill="both", expand=True)
    canvas = tk.Canvas(main, bg="#222", highlightthickness=0)
    canvas.pack(side="left", fill="both", expand=True)
    side = ttk.Frame(main, width=330); side.pack(side="right", fill="y", padx=(8, 0))
    summ = ttk.Label(side, text="Chưa có ảnh.", justify="left", font=("Segoe UI", 11, "bold"))
    summ.pack(anchor="w", pady=(0, 6))
    cols = ("lop", "nhom", "conf")
    tv = ttk.Treeview(side, columns=cols, show="headings", height=22)
    for c, t, w in zip(cols, ("Lớp", "Nhóm rác", "Độ tin cậy"), (80, 120, 90)):
        tv.heading(c, text=t); tv.column(c, width=w, anchor="center")
    tv.pack(fill="both", expand=True)
    result = {"img": None, "dets": []}

    def show(pil):
        cw, ch = max(canvas.winfo_width(), 200), max(canvas.winfo_height(), 200)
        r = min(cw / pil.size[0], ch / pil.size[1])
        disp = pil.resize((max(1, int(pil.size[0] * r)), max(1, int(pil.size[1] * r))), Image.LANCZOS)
        tkimg = ImageTk.PhotoImage(disp)
        canvas.delete("all"); canvas.image = tkimg
        canvas.create_image(cw // 2, ch // 2, image=tkimg)

    def run():
        if state["img"] is None: return
        try:
            dets = detect(state["img"], float(conf_var.get()))
        except Exception as e:
            messagebox.showerror("Lỗi", str(e)); return
        result["dets"] = dets; result["img"] = draw(state["img"], dets)
        show(result["img"])
        for i in tv.get_children(): tv.delete(i)
        for name, c, *_ in dets: tv.insert("", "end", values=(name, GROUP[name], f"{c*100:.1f}%"))
        g = summarize(dets)
        summ.config(text=f"Phát hiện {len(dets)} vật thể\n• Rác tái chế: {g['Rác tái chế']}\n• Rác còn lại: {g['Rác còn lại']}")

    def choose():
        p = filedialog.askopenfilename(filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if not p: return
        state["path"] = p; state["img"] = load_image(p)
        run()

    def save():
        if result["img"] is None: return
        p = filedialog.asksaveasfilename(defaultextension=".jpg", filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")])
        if p: result["img"].save(p)

    scale.bind("<ButtonRelease-1>", lambda e: run())
    canvas.bind("<Configure>", lambda e: result["img"] is not None and show(result["img"]))
    root.mainloop()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        im = load_image(sys.argv[1])
        conf = float(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_CONF
        dets = detect(im, conf)
        for d in dets: print(f"{d[0]:8s} {d[1]:.3f}  [{d[2]:.0f}, {d[3]:.0f}, {d[4]:.0f}, {d[5]:.0f}]  -> {GROUP[d[0]]}")
        out = os.path.splitext(sys.argv[1])[0] + "_ketqua.jpg"
        draw(im, dets).save(out); print("Da luu:", out, "| Tong:", summarize(dets))
    else:
        run_gui()
