#!/usr/bin/env python3
"""Generate icon.png and icon.ico for LLM Training Studio (neural network + rising training curve)."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

S = 1024


def draw_icon() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    p = int(S * 0.06)
    d.rounded_rectangle([p, p, S - p, S - p], radius=int(S * 0.19), fill=(20, 16, 40, 255))
    layers = [[300, 512, 724], [220, 400, 580, 760], [380, 640]]
    xs = [230, 470, 710]
    nodes = [[(x, y) for y in col] for x, col in zip(xs, layers)]
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)
    for a, b in zip(nodes, nodes[1:]):
        for p1 in a:
            for p2 in b:
                g.line([p1, p2], fill=(150, 110, 255, 150), width=9)
    for col, c in zip(nodes, [(120, 200, 255), (190, 130, 255), (255, 120, 210)]):
        for x, y in col:
            g.ellipse([x - 44, y - 44, x + 44, y + 44], fill=c + (255,))
    # rising training curve
    curve = [(160, 860), (330, 820), (480, 760), (620, 640), (760, 470), (860, 300)]
    g.line(curve, fill=(90, 240, 140, 255), width=26, joint="curve")
    g.polygon([(900, 230), (800, 280), (880, 350)], fill=(90, 240, 140, 255))
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(16)))
    img.alpha_composite(glow)
    return img


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    big = draw_icon()
    big.resize((256, 256), Image.LANCZOS).save(here / "icon.png")
    big.save(here / "icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    print("wrote icon.png, icon.ico")
