"""命令行：批量处理证件照。

    ./run.sh photo.jpg --spec 一寸 --bg red --out out/
    ./run.sh photos/ --spec 二寸 --bg blue --out out/     # 整个目录批量
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import core

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".tiff", ".bmp"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="id-photo", description="证件照：抠图 / 换底色 / 排版")
    ap.add_argument("input", help="图片文件或目录")
    ap.add_argument("--spec", default="一寸", help="规格名（见 specs/specs.json）")
    ap.add_argument("--bg", default="red", help="底色：white/red/blue/gray")
    ap.add_argument("--paper", default="6寸", help="相纸：6寸/5寸/A4")
    ap.add_argument("--out", default="out", help="输出目录")
    ap.add_argument("--head-ratio", type=float, default=None,
                    help="头部高度占成片比例（覆盖规格默认值，如 0.72）")
    ap.add_argument("--top-margin", type=float, default=None,
                    help="头顶留白比例（如 0.08）")
    ap.add_argument("--edge-trim", type=int, default=1,
                    help="边缘收缩像素数 0–3，默认 1；白边明显可调 2")
    args = ap.parse_args(argv)

    cfg = core.load_specs()
    spec = cfg["specs"].get(args.spec)
    if not spec:
        print(f"未知规格：{args.spec}，可选：{', '.join(cfg['specs'])}", file=sys.stderr)
        return 2
    bg = cfg["backgrounds"].get(args.bg)
    if not bg:
        print(f"未知底色：{args.bg}，可选：{', '.join(cfg['backgrounds'])}", file=sys.stderr)
        return 2
    paper = cfg["paper"].get(args.paper, cfg["paper"]["6寸"])

    src = Path(args.input)
    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    elif src.is_file():
        files = [src]
    else:
        print(f"路径不存在：{src}", file=sys.stderr)
        return 2

    if not files:
        print("没有找到图片", file=sys.stderr)
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    for f in files:
        try:
            subject, face = core.cutout(f, trim_px=args.edge_trim)
            photo = core.compose(subject, face, spec, bg,
                                 head_ratio=args.head_ratio,
                                 top_margin=args.top_margin)
            sheet, count = core.make_sheet(photo, paper)
            base = f.stem
            core.save_jpg(photo, out_dir / f"{base}-{args.spec}-{args.bg}.jpg")
            core.save_png(sheet, out_dir / f"{base}-{args.paper}-{count}张.png")
            flag = "人脸" if face else "外框"
            print(f"✓ {f.name} → {args.spec} {photo.size[0]}×{photo.size[1]}px（{flag}定位），排版 {count} 张")
            ok += 1
        except Exception as e:
            print(f"✗ {f.name}：{type(e).__name__}: {e}", file=sys.stderr)

    print(f"\n完成 {ok}/{len(files)}，输出目录：{out_dir.resolve()}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
