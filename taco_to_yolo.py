"""
Chuyen TACO (COCO) -> YOLO, gop 60 lop thanh 5 nhom rac.
Chay trong thu muc TACO-master:   py taco_to_yolo.py
Ket qua: thu muc  yolo_dataset/  (images, labels, data.yaml)
"""
import json, os, random, shutil
from PIL import Image, ImageOps

ANN = "data/annotations.json"
IMG_DIR = "data"
OUT = "yolo_dataset"
SEED = 42
SPLIT = (0.8, 0.1, 0.1)  # train / val / test
MAX_SIDE = 1280            # thu nho anh cho nhe (nhan dung toa do chuan hoa nen khong bi lech)

CLASSES = ["plastic", "paper", "glass", "metal", "other"]

# category_id cua TACO -> ten nhom
GROUP = {}
def put(name, ids):
    for i in ids: GROUP[i] = name

put("plastic", [4, 5, 7, 21, 24, 27, 29, 36, 37, 38, 39, 40, 41, 42,
                43, 44, 45, 47, 48, 49, 54, 55, 56])
put("paper",   [13, 14, 15, 16, 17, 18, 19, 20, 30, 31, 32, 33, 34, 35])
put("glass",   [6, 9, 23, 26])
put("metal",   [0, 1, 2, 3, 8, 10, 11, 12, 28, 50, 52])
put("other",   [22, 25, 46, 51, 53, 57, 58, 59])  # xop, thuc an, thuoc la, khong ro...

with open(ANN, encoding="utf-8") as f:
    coco = json.load(f)

boxes = {}
for a in coco["annotations"]:
    g = GROUP.get(a["category_id"])
    if g is None:
        continue
    boxes.setdefault(a["image_id"], []).append((CLASSES.index(g), a["bbox"]))

images = [im for im in coco["images"]
          if im["id"] in boxes and os.path.isfile(os.path.join(IMG_DIR, im["file_name"]))]
print(f"Anh co nhan va co file: {len(images)}/{len(coco['images'])}")

random.seed(SEED)
random.shuffle(images)
n = len(images)
n_tr, n_va = int(n * SPLIT[0]), int(n * SPLIT[1])
parts = {"train": images[:n_tr], "val": images[n_tr:n_tr + n_va], "test": images[n_tr + n_va:]}

count = [0] * len(CLASSES)
for split, items in parts.items():
    os.makedirs(f"{OUT}/images/{split}", exist_ok=True)
    os.makedirs(f"{OUT}/labels/{split}", exist_ok=True)
    for im in items:
        src = os.path.join(IMG_DIR, im["file_name"])
        stem = im["file_name"].replace("/", "_").replace("\\", "_").rsplit(".", 1)[0]
        # Anh TACO co the bi xoay theo EXIF -> xoay lai cho khop toa do nhan
        img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        W, H = img.size
        if (W, H) != (im["width"], im["height"]):
            print("Canh bao kich thuoc lech:", im["file_name"], (W, H), (im["width"], im["height"]))
        out = img.copy()
        out.thumbnail((MAX_SIDE, MAX_SIDE))
        out.save(f"{OUT}/images/{split}/{stem}.jpg", quality=90)
        lines = []
        for c, (x, y, w, h) in boxes[im["id"]]:
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W, x + w), min(H, y + h)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            lines.append(f"{c} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
            count[c] += 1
        with open(f"{OUT}/labels/{split}/{stem}.txt", "w") as f:
            f.write("\n".join(lines))
    print(split, len(items), "anh")

with open(f"{OUT}/data.yaml", "w", encoding="utf-8") as f:
    f.write(f"path: {os.path.abspath(OUT).replace(chr(92), '/')}\n")
    f.write("train: images/train\nval: images/val\ntest: images/test\n")
    f.write(f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")

print("So bounding box moi lop:", dict(zip(CLASSES, count)))
print("Xong! File cau hinh:", f"{OUT}/data.yaml")
