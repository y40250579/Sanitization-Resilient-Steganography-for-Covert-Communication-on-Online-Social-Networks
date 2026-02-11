import random
from pathlib import Path
from PIL import Image

# ====== 配置区 ======
COCO_IMG_DIR = r"D:\val2017"   # MS-COCO 图像目录
OUT_DIR = r"./coco30_512"     # 输出目录
N = 30
SIZE = (512, 512)
SEED = 20251215               # 固定随机种子，保证实验可复现
# ===================

def is_image(p: Path) -> bool:
    return p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

def main():
    src_dir = Path(COCO_IMG_DIR)
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = [p for p in src_dir.iterdir() if p.is_file() and is_image(p)]
    if len(imgs) < N:
        raise RuntimeError(f"图片不足：{len(imgs)} < {N}")

    random.seed(SEED)
    chosen = random.sample(imgs, N)

    for i, p in enumerate(chosen, 1):
        with Image.open(p) as im:
            im = im.convert("RGB")
            im = im.resize(SIZE, Image.BICUBIC)  # 直接拉伸到 512×512
            im.save(out_dir / p.name, quality=95)

        print(f"[{i:02d}/{N}] {p.name}")

    print(f"\nDone! 输出目录：{out_dir.resolve()}")

if __name__ == "__main__":
    main()
