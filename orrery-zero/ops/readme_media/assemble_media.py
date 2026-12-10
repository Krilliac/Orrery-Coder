"""Assemble the README screenshots in docs/media/ from capture_viewers.mjs output.

usage: python orrery-zero/ops/readme_media/assemble_media.py <shots_dir> docs/media [all|cathedral|command]

Writes compressed JPEGs: single shots (max 1600 px wide), the four-lens composite and the two
evolution strips (same camera, increasing token counts). Needs Pillow.
"""
from __future__ import annotations

import glob
import os
import sys

from PIL import Image, ImageDraw, ImageFont


def _font(size: int):
    for name in ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def save(im: Image.Image, out: str, name: str, width: int | None = 1600, quality: int = 82) -> None:
    if width and im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.convert("RGB").save(os.path.join(out, name), quality=quality, optimize=True, progressive=True)


def center_crop(im: Image.Image, w: int, h: int = 1000) -> Image.Image:
    x = (im.width - w) // 2
    return im.crop((x, 0, x + w, h))


def strip(frames: list[tuple[str, Image.Image]], w: int, font) -> Image.Image:
    g = Image.new("RGB", (w * len(frames), 1000 + 56), (7, 10, 18))
    d = ImageDraw.Draw(g)
    for i, (label, im) in enumerate(frames):
        g.paste(center_crop(im, w), (i * w, 56))
        d.text((i * w + 20, 10), label, font=font, fill=(230, 236, 245))
    return g


def main() -> None:
    shots, out = sys.argv[1], sys.argv[2]
    which = sys.argv[3] if len(sys.argv) > 3 else "all"
    os.makedirs(out, exist_ok=True)
    font = _font(30)
    p = lambda n: os.path.join(shots, n + ".png")
    if which in ("all", "cathedral"):
        for n in ("cathedral_hero", "cathedral_ui_overview", "cathedral_ui_inspect_L13", "cathedral_top",
                  "cathedral_inside_spine", "cathedral_storeys_L10_L14"):
            save(Image.open(p(n)), out, n + ".jpg")
        lenses = [(f"lens: {l}", Image.open(p(f"cathedral_lens_{l}"))) for l in ("plasticity", "energy", "cos", "depth")]
        save(strip(lenses, 760, font), out, "cathedral_lenses.jpg", 2000)
        for lens in ("plasticity", "energy"):
            fs = sorted(glob.glob(os.path.join(shots, f"evo_{lens}_*.png")),
                        key=lambda f: float(os.path.basename(f).rsplit("_", 1)[1][:-5]))
            frames = [(os.path.basename(f).rsplit("_", 1)[1][:-4].replace("B", " B tokens"), Image.open(f)) for f in fs]
            save(strip(frames, 620, font), out, f"evolution_{lens}.jpg", 2400)
    if which in ("all", "command"):
        save(Image.open(p("command_center_top")), out, "command_center_top.jpg")
        crops = {"command_center_model_panel": "cc_modelPanel_", "command_center_loss_chart": "cc_panel_chart_panel_chart_panel_loss_",
                 "command_center_hf_cloud_card": "cc_hfCloudCard_", "command_center_throughput": "cc_panel_chart_panel_chart_panel_tps_"}
        for dst, prefix in crops.items():
            hits = sorted(glob.glob(os.path.join(shots, prefix + "*.png")))
            if hits:
                save(Image.open(hits[0]), out, dst + ".jpg")
    for f in sorted(os.listdir(out)):
        if f.endswith(".jpg"):
            print(f, os.path.getsize(os.path.join(out, f)) // 1024, "KB")


if __name__ == "__main__":
    main()
