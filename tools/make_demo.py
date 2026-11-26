#!/usr/bin/env python3
"""生成项目演示图：程序绘制的插画人像 + 工具实际输出。

    python3 tools/make_demo.py docs/demo.png

不依赖任何真人照片，全部由代码绘制。
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idphoto import core  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

FONT_PATHS = [
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
]


def font(size: int) -> ImageFont.FreeTypeFont:
    for p in FONT_PATHS:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_portrait(size=(900, 1200)) -> Image.Image:
    """画一个"证件照风格"的插画人像：浅灰蓝背景 + 头 + 肩。"""
    W, H = size
    img = Image.new("RGB", size, (222, 230, 238))
    d = ImageDraw.Draw(img)

    cx = W // 2
    skin = (240, 206, 180)
    skin_dark = (226, 188, 160)
    hair = (60, 48, 44)
    shirt = (245, 247, 250)
    shirt_line = (208, 214, 222)

    # 肩膀 / 衬衫
    d.rounded_rectangle((cx - 300, 760, cx + 300, 1250), 120, fill=shirt)
    # 领子
    d.polygon([(cx - 90, 745), (cx, 830), (cx + 90, 745), (cx + 60, 720), (cx, 775), (cx - 60, 720)],
              fill=(232, 236, 242))
    # 脖子
    d.rounded_rectangle((cx - 70, 620, cx + 70, 800), 40, fill=skin_dark)
    # 脸
    d.ellipse((cx - 175, 200, cx + 175, 690), fill=skin)
    # 耳朵
    d.ellipse((cx - 200, 400, cx - 160, 480), fill=skin_dark)
    d.ellipse((cx + 160, 400, cx + 200, 480), fill=skin_dark)
    # 头发
    d.pieslice((cx - 185, 175, cx + 185, 560), 180, 360, fill=hair)
    d.rectangle((cx - 185, 355, cx - 150, 470), fill=hair)
    d.rectangle((cx + 150, 355, cx + 185, 470), fill=hair)
    # 眉毛
    d.rounded_rectangle((cx - 120, 400, cx - 40, 415), 7, fill=hair)
    d.rounded_rectangle((cx + 40, 400, cx + 120, 415), 7, fill=hair)
    # 眼睛
    d.ellipse((cx - 110, 430, cx - 55, 475), fill=(250, 250, 250))
    d.ellipse((cx - 100, 440, cx - 65, 470), fill=(70, 60, 55))
    d.ellipse((cx + 55, 430, cx + 110, 475), fill=(250, 250, 250))
    d.ellipse((cx + 65, 440, cx + 100, 470), fill=(70, 60, 55))
    # 鼻子
    d.line([(cx, 470), (cx - 12, 520), (cx + 8, 522)], fill=skin_dark, width=6)
    # 嘴
    d.arc((cx - 55, 545, cx + 55, 610), 10, 170, fill=(180, 110, 100), width=9)
    # 腮红
    d.ellipse((cx - 150, 500, cx - 95, 540), fill=(238, 190, 175))
    d.ellipse((cx + 95, 500, cx + 150, 540), fill=(238, 190, 175))

    return img


def label(img: Image.Image, text: str, sub: str = "") -> Image.Image:
    """在图下方加标题条。"""
    pad = 34
    bar = 84 if sub else 60
    out = Image.new("RGB", (img.width, img.height + bar + pad), (255, 255, 255))
    out.paste(img, (0, pad // 2))
    d = ImageDraw.Draw(out)
    f1, f2 = font(26), font(18)
    y = img.height + pad // 2 + 6
    d.text((10, y), text, font=f1, fill=(29, 29, 31))
    if sub:
        d.text((12, y + 32), sub, font=f2, fill=(110, 110, 115))
    return out


def main(out_path: str = "docs/demo.png") -> int:
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)

    src = draw_portrait()
    src_path = docs / "sample-portrait.png"
    src.save(src_path)
    print(f"插画原图 → {src_path}")

    cfg = core.load_specs()
    subject, face = core.cutout(src_path)

    one_inch = core.compose(subject, face, cfg["specs"]["一寸"], cfg["backgrounds"]["red"])
    two_inch = core.compose(subject, face, cfg["specs"]["二寸"], cfg["backgrounds"]["deep_blue"])
    sheet, count = core.make_sheet(one_inch, cfg["paper"]["6寸"])

    H = 560
    def thumb(img, w=None):
        if w is None:
            w = round(img.width * H / img.height)
        return img.resize((w, H), Image.LANCZOS)

    panels = [
        label(thumb(src, 420), "① 原图", "程序绘制的插画人像"),
        label(thumb(one_inch), "② 一寸 · 红底", "25×35mm · 295×413px"),
        label(thumb(two_inch), "③ 二寸 · 深蓝底", "35×49mm · 413×579px"),
        label(thumb(sheet, 760), "④ 6寸相纸排版", f"一寸照 × {count} 张 · 可直接打印"),
    ]

    gap = 26
    total_w = sum(p.width for p in panels) + gap * (len(panels) + 1)
    max_h = max(p.height for p in panels)

    title_h = 96
    canvas = Image.new("RGB", (total_w, max_h + title_h + gap), (246, 247, 249))
    d = ImageDraw.Draw(canvas)
    d.text((gap + 4, 26), "id-photo · 证件照工坊", font=font(38), fill=(29, 29, 31))
    d.text((gap + 6, 72), "本地抠图 · 换底色 · 按规格裁切 · 排版打印 —— 照片不上传",
           font=font(20), fill=(110, 110, 115))

    x = gap
    for p in panels:
        canvas.paste(p, (x, title_h))
        x += p.width + gap

    canvas.save(out_path)
    print(f"演示图 → {out_path}  ({canvas.width}×{canvas.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
