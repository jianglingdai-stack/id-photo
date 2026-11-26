"""证件照核心：抠图、换底色、按规格裁切、排版打印。

抠图用 macOS 内置 Vision 框架（tools/cutout，Swift 编译产物），不联网、不装模型。
"""

from __future__ import annotations

import io
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent.parent
CUTOUT_BIN = ROOT / "tools" / "cutout"
SPEC_FILE = ROOT / "specs" / "specs.json"

DPI = 300


def load_specs() -> dict:
    return json.loads(SPEC_FILE.read_text(encoding="utf-8"))


def mm_to_px(mm: float, dpi: int = DPI) -> int:
    return max(1, round(mm / 25.4 * dpi))


# ── 抠图 ────────────────────────────────────────────────────


def prepare_source(src: str | Path, rotate: int = 0, workdir: str | Path | None = None) -> Path:
    """载入图片，按 EXIF 摆正，再按 rotate（0/90/180/270 顺时针）旋转。

    PIL 打不开的格式（如 HEIC）原样返回，交给 Vision 处理（但那样就没有旋转支持）。
    """
    src = Path(src)
    tmp = Path(workdir or tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)

    try:
        img = Image.open(src)
        img.load()
    except Exception:
        # PIL 读不了（HEIC / RAW 等）→ 用系统自带的 sips 转成 PNG 再来
        converted = tmp / "source-converted.png"
        proc = subprocess.run(
            ["/usr/bin/sips", "-s", "format", "png", str(src), "--out", str(converted)],
            capture_output=True, text=True, timeout=60,
        )
        if proc.returncode != 0 or not converted.exists():
            return src      # 实在读不了，交给 Vision 原样处理（但不会有旋转）
        try:
            img = Image.open(converted)
            img.load()
        except Exception:
            return src

    img = ImageOps.exif_transpose(img)   # 手机竖拍常见：EXIF 里有 6/8
    if rotate % 360:
        img = img.rotate(-rotate, expand=True)   # PIL 逆时针为正，这里换算成顺时针

    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")

    out = tmp / "source-normalized.png"
    img.save(out)
    return out


def detect_orientation(src: str | Path, workdir: str | Path | None = None) -> dict:
    """自动判断需要顺时针旋转多少度才是正的。

    做法：让 Vision 依次以 0/90/180/270 四个方向找人脸，能检出的方向就是正的。
    返回 dict：rotate（顺时针角度）、face_found、method（face/text/none）、debug（各方向检出情况）。
    """
    if not CUTOUT_BIN.exists():
        return {"rotate": 0, "face_found": False, "method": "none", "debug": []}
    tmp = Path(workdir or tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)
    prepared = prepare_source(src, 0, tmp)      # 先按 EXIF 摆正
    try:
        proc = subprocess.run([str(CUTOUT_BIN), "--orient", str(prepared)],
                              capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            return {"rotate": 0, "face_found": False, "method": "none", "debug": []}
        meta = json.loads(proc.stdout.strip() or "{}")
        return {
            "rotate": int(meta.get("rotate", 0)),
            "face_found": bool(meta.get("face_found", False)),
            "method": meta.get("method", "none"),
            "debug": meta.get("debug", []),
        }
    except Exception:
        return {"rotate": 0, "face_found": False, "method": "none", "debug": []}


def cutout(src: str | Path, workdir: str | Path | None = None,
           rotate: int = 0, auto_orient: bool = True,
           edge_clean: bool = True, trim_px: int = 1) -> tuple[Image.Image, list[float]]:
    """调用 Vision 抠图，返回 (RGBA 图, 人脸框[x,y,w,h] 或 [])。"""
    if not CUTOUT_BIN.exists():
        raise RuntimeError(
            f"抠图工具不存在：{CUTOUT_BIN}\n先编译：swiftc -O tools/cutout.swift -o tools/cutout"
        )
    src = Path(src)
    tmp = Path(workdir or tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)
    auto_deg = 0
    if auto_orient:
        auto_deg = detect_orientation(src, tmp)["rotate"]
    prepared = prepare_source(src, (auto_deg + rotate) % 360, tmp)
    out_png = tmp / "subject.png"

    proc = subprocess.run(
        [str(CUTOUT_BIN), str(prepared), str(out_png)],
        capture_output=True, text=True, timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"抠图失败：{proc.stderr.strip() or proc.stdout.strip()}")

    meta = json.loads(proc.stdout.strip() or "{}")
    subject = Image.open(out_png).convert("RGBA")

    if edge_clean:
        subject = decontaminate(subject)
        subject = trim_alpha(subject, trim_px)

    return subject, meta.get("face", [])


# ── 边缘处理：去白边 ─────────────────────────────────────────


def estimate_source_bg(subject: Image.Image) -> tuple[float, float, float]:
    """从全透明像素估计原图背景色（抠图后这些像素仍保留原始 RGB）。"""
    import numpy as np
    arr = np.asarray(subject.convert("RGBA")).astype(np.float32)
    alpha = arr[..., 3]
    mask = alpha < 8
    if mask.sum() < 100:            # 全透明像素太少，退回用边框中位数
        border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
        rgb = border[border[:, 3] < 8][:, :3]
        if len(rgb) == 0:
            return (255.0, 255.0, 255.0)
        return tuple(float(v) for v in np.median(rgb, axis=0))
    rgb = arr[mask][:, :3]
    return tuple(float(v) for v in np.median(rgb, axis=0))


def decontaminate(subject: Image.Image, bg0: tuple[float, float, float] | None = None) -> Image.Image:
    """去除半透明边缘上残留的原背景色（白边/灰边的根因）。

    原理：边缘像素的颜色 C 是前景 F 与原背景 B 的混合：C = a·F + (1-a)·B。
    已知 B（原背景色）和 a，就能反解出 F 并写回 RGB。
    """
    import numpy as np
    if bg0 is None:
        bg0 = estimate_source_bg(subject)
    arr = np.asarray(subject.convert("RGBA")).astype(np.float32)
    rgb, a = arr[..., :3], arr[..., 3:4] / 255.0

    b = np.array(bg0, dtype=np.float32).reshape(1, 1, 3)
    a_safe = np.clip(a, 0.02, 1.0)
    fg = (rgb - (1.0 - a_safe) * b) / a_safe
    fg = np.clip(fg, 0, 255)

    # 只对半透明像素生效；完全不透明和完全透明的保持原样
    blend = (a > 0.02) & (a < 0.98)
    out = np.where(blend, fg, rgb)
    arr[..., :3] = out
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def trim_alpha(subject: Image.Image, px: int = 1) -> Image.Image:
    """把 alpha 向内收缩 px 像素，切掉一圈残留的浅色边。"""
    if px <= 0:
        return subject
    from PIL import ImageFilter
    r, g, b, a = subject.split()
    size = px * 2 + 1
    a = a.filter(ImageFilter.MinFilter(size))
    return Image.merge("RGBA", (r, g, b, a))


# ── 放大 ────────────────────────────────────────────────────


def upscale(img: Image.Image, factor: float = 2.0, sharpen: bool = True) -> Image.Image:
    """Lanczos 重采样 + 轻度锐化。

    注意：这是**插值放大**，不是 AI 超分——它不会凭空补出细节，
    但能让边缘更干净、打印时不糊。真要超分需要 Real-ESRGAN 这类模型。
    """
    if factor <= 1.0:
        return img
    size = (round(img.width * factor), round(img.height * factor))
    big = img.resize(size, Image.LANCZOS)
    if sharpen:
        from PIL import ImageFilter
        big = big.filter(ImageFilter.UnsharpMask(radius=1.6, percent=90, threshold=3))
    return big


def build_background(size: tuple[int, int], bg) -> Image.Image:
    """构建背景：[[r,g,b]] 纯色，或 {"from":[...], "to":[...]} 垂直渐变。"""
    W, H = size
    if isinstance(bg, dict) and "from" in bg and "to" in bg:
        top, bottom = bg["from"], bg["to"]
        grad = Image.new("RGB", (1, H))
        px = grad.load()
        for y in range(H):
            t = y / max(1, H - 1)
            px[0, y] = tuple(round(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
        return grad.resize((W, H), Image.BILINEAR)
    color = tuple(bg) if not isinstance(bg, dict) else tuple(bg.get("from", [255, 255, 255]))
    return Image.new("RGB", (W, H), color)


# ── 合成单张证件照 ───────────────────────────────────────────


def compose(
    subject: Image.Image,
    face: list[float],
    spec: dict,
    bg,
    dpi: int = DPI,
    head_ratio: float | None = None,
    top_margin: float | None = None,
    head_factor: float = 1.5,
    zoom: float = 1.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> Image.Image:
    """把人像摆到指定底色、指定尺寸的画布上。"""
    W = mm_to_px(spec["w"], dpi)
    H = mm_to_px(spec["h"], dpi)

    # 先保存用户位移，下面会重用 offset_x/offset_y 作为贴图坐标
    user_dx, user_dy = offset_x, offset_y

    canvas = build_background((W, H), bg)

    # 按「头部」而不是「人脸框」定位：
    #   VNDetectFaceRectangles 的框只覆盖眉毛到下巴，头顶还要往上一段。
    #   head_factor = 头部高度 / 人脸框高度，经验值约 1.5。
    hr = head_ratio if head_ratio is not None else spec.get("head_ratio", 0.80)
    tm = top_margin if top_margin is not None else spec.get("top_margin", 0.08)

    if face and len(face) == 4:
        fx, fy, fw, fh = face
        head_h = hr * H                     # 目标头部高度（像素）
        head_top = tm * H                   # 头顶到画布上沿
        face_h = head_h / head_factor       # 脸框应有的高度
        face_top_y = head_top + (head_h - face_h)   # 脸框顶部 = 头顶 + 头顶到眉骨那段

        scale = face_h / fh
        target_cx = W / 2
        offset_x = target_cx - (fx + fw / 2) * scale
        offset_y = face_top_y - fy * scale
    else:
        # 没有人脸：按人像外框兜底
        bbox = subject.getbbox()
        if not bbox:
            raise RuntimeError("抠图结果为空，找不到人像")
        bx0, by0, bx1, by1 = bbox
        bh = by1 - by0
        scale = (0.92 * H) / bh
        offset_x = W / 2 - ((bx0 + bx1) / 2) * scale
        offset_y = 0.04 * H - by0 * scale

    scale *= zoom
    user_dx_px = user_dx * W
    user_dy_px = user_dy * H

    new_size = (max(1, round(subject.width * scale)), max(1, round(subject.height * scale)))
    scaled = subject.resize(new_size, Image.LANCZOS)

    canvas.paste(scaled, (round(offset_x + user_dx_px), round(offset_y + user_dy_px)), scaled)
    return canvas


def make_cutout(src: str | Path, factor: float = 1.0, rotate: int = 0,
                auto_orient: bool = True,
                edge_trim: int = 1) -> tuple[Image.Image, list[float], str]:
    """透明背景抠图：不做裁切、不换底色，可选放大。返回 (RGBA, 人脸框, 方法)。"""
    subject, face = cutout(src, rotate=rotate, auto_orient=auto_orient, trim_px=edge_trim)
    if factor > 1.0:
        subject = upscale(subject, factor)
    return subject, face, "cutout"


# ── 排版（一张相纸排多张）────────────────────────────────────


def make_sheet(
    photo: Image.Image,
    paper: dict,
    gap_mm: float = 3.0,
    margin_mm: float = 4.0,
    dpi: int = DPI,
    cut_lines: bool = True,
) -> tuple[Image.Image, int]:
    """把证件照排到相纸上，返回 (相纸图, 张数)。"""
    PW = mm_to_px(paper["w"], dpi)
    PH = mm_to_px(paper["h"], dpi)
    gap = mm_to_px(gap_mm, dpi)
    margin = mm_to_px(margin_mm, dpi)

    sheet = Image.new("RGB", (PW, PH), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    cols = max(1, (PW - 2 * margin + gap) // (photo.width + gap))
    rows = max(1, (PH - 2 * margin + gap) // (photo.height + gap))

    # 居中
    total_w = cols * photo.width + (cols - 1) * gap
    total_h = rows * photo.height + (rows - 1) * gap
    start_x = (PW - total_w) // 2
    start_y = (PH - total_h) // 2

    n = 0
    for r in range(rows):
        for c in range(cols):
            x = start_x + c * (photo.width + gap)
            y = start_y + r * (photo.height + gap)
            sheet.paste(photo, (x, y))
            if cut_lines:
                draw.rectangle(
                    [x, y, x + photo.width - 1, y + photo.height - 1],
                    outline=(205, 205, 205), width=1,
                )
            n += 1
    return sheet, n


def save_jpg(img: Image.Image, path: str | Path, dpi: int = DPI) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=95, dpi=(dpi, dpi), subsampling=0)
    return path


def save_png(img: Image.Image, path: str | Path, dpi: int = DPI) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "PNG", dpi=(dpi, dpi))
    return path


def to_bytes(img: Image.Image, fmt: str = "JPEG", dpi: int = DPI) -> bytes:
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        img.save(buf, "PNG", dpi=(dpi, dpi))
    else:
        img.save(buf, "JPEG", quality=95, dpi=(dpi, dpi), subsampling=0)
    return buf.getvalue()
