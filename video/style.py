"""The video's look: frame size, colours, fonts, timing helpers and a supersampled drawing canvas.

Every frame is drawn at SS times the output size and then halved, which gives smooth
(anti-aliased) lines, curves and circles that Pillow cannot draw directly. All coordinates
passed to Canvas are in output pixels (1920 x 1080).
"""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1920, 1080
FPS = 30
SS = 2  # supersampling factor
MARGIN = 80

# Colours (RGB). Controllers keep the report figures' hues, brightened for a dark background.
BG_TOP, BG_BOTTOM = (8, 13, 24), (15, 23, 41)
PANEL, PANEL_EDGE = (19, 29, 49), (37, 51, 79)
TEXT, TEXT_2, TEXT_3 = (235, 240, 248), (150, 164, 189), (95, 109, 134)
GRID = (36, 49, 74)
GOOD, BAD = (74, 214, 146), (255, 104, 104)
FIXED = (163, 173, 190)
RANDOM = (242, 196, 72)
GATED = (90, 162, 255)
B_COLOUR = (255, 138, 80)
HP400 = (62, 208, 168)
AWAC_COLOUR = (180, 146, 255)
LR_COLOURS = {1e-3: (37, 99, 235), 1e-4: (96, 165, 250), 3e-5: (191, 219, 254)}  # one hue, light = low lr

_WINDOWS_FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
_MATPLOTLIB_FONTS = Path(get_data_path()) / "fonts/ttf"
_FONT_FILES = {  # first file that exists wins: Segoe UI on Windows, Inter or Arial elsewhere, DejaVu always
    "regular": [_WINDOWS_FONTS / "segoeui.ttf", Path("/usr/share/fonts/opentype/inter/Inter-Regular.otf"),
                Path("/System/Library/Fonts/Supplemental/Arial.ttf"), _MATPLOTLIB_FONTS / "DejaVuSans.ttf"],
    "semibold": [_WINDOWS_FONTS / "seguisb.ttf", Path("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"),
                 Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"), _MATPLOTLIB_FONTS / "DejaVuSans-Bold.ttf"],
    "bold": [_WINDOWS_FONTS / "segoeuib.ttf", Path("/usr/share/fonts/opentype/inter/Inter-Bold.otf"),
             Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"), _MATPLOTLIB_FONTS / "DejaVuSans-Bold.ttf"],
}


@lru_cache(maxsize=None)
def font(size: float, weight: str = "regular") -> ImageFont.FreeTypeFont:
    """A font `size` output pixels tall (loaded at the supersampled size)."""
    path = next(candidate for candidate in _FONT_FILES[weight] if candidate.exists())
    return ImageFont.truetype(str(path), round(size * SS))


def frames(seconds: float) -> int:
    return max(1, round(seconds * FPS))


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def ease_out(t: float) -> float:
    """Cubic ease-out: fast start, gentle stop."""
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ease_in_out(t: float) -> float:
    t = clamp(t)
    return 4 * t**3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def appear(t: float, start: float, duration: float = 0.5) -> float:
    """0 before `start`, easing to 1 over `duration` seconds."""
    return ease_out((t - start) / duration)


def mix(colour: tuple, other: tuple, amount: float) -> tuple:
    """`amount` of the way from `colour` to `other`."""
    return tuple(round(a + (b - a) * clamp(amount)) for a, b in zip(colour, other))


def background_at(y: float) -> tuple:
    return mix(BG_TOP, BG_BOTTOM, y / HEIGHT)


@lru_cache(maxsize=1)
def _background() -> Image.Image:
    """Vertical gradient with a soft glow near the top centre."""
    height, width = HEIGHT * SS, WIDTH * SS
    rows = np.linspace(0, 1, height)[:, None, None]
    gradient = np.array(BG_TOP) * (1 - rows) + np.array(BG_BOTTOM) * rows
    ys, xs = np.mgrid[0:height, 0:width]
    glow = np.exp(-(((xs - width / 2) / (width * 0.45)) ** 2 + ((ys - height * 0.05) / (height * 0.55)) ** 2))
    image = gradient + glow[..., None] * np.array([10, 16, 30])
    image += np.random.default_rng(0).uniform(-1.5, 1.5, image.shape)  # dithering: no visible bands in the gradient
    return Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), "RGB")


class Canvas:
    """One frame. Draw with output-pixel coordinates, then call pixels() for the encoder."""

    def __init__(self) -> None:
        self.image = _background().copy()
        self.draw = ImageDraw.Draw(self.image)

    def pixels(self) -> bytes:
        return self.image.reduce(SS).tobytes()

    def rect(self, box, fill=None, outline=None, width: float = 1, radius: float = 0) -> None:
        scaled = [round(value * SS) for value in box]
        if scaled[2] <= scaled[0] or scaled[3] <= scaled[1]:
            return
        self.draw.rounded_rectangle(scaled, radius=round(radius * SS), fill=fill, outline=outline,
                                    width=max(1, round(width * SS)) if outline else 0)

    def line(self, points, fill, width: float = 2) -> None:
        scaled = [(x * SS, y * SS) for x, y in points]
        if len(scaled) >= 2:
            self.draw.line(scaled, fill=fill, width=max(1, round(width * SS)), joint="curve")

    def dashed(self, start, end, fill, width: float = 2, dash: float = 10, gap: float = 8) -> None:
        (x0, y0), (x1, y1) = start, end
        length = max(1e-9, ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5)
        position = 0.0
        while position < length:
            a, b = position / length, min(position + dash, length) / length
            self.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)],
                      fill, width)
            position += dash + gap

    def circle(self, centre, radius: float, fill=None, outline=None, width: float = 1) -> None:
        x, y = centre
        box = [(x - radius) * SS, (y - radius) * SS, (x + radius) * SS, (y + radius) * SS]
        self.draw.ellipse(box, fill=fill, outline=outline, width=max(1, round(width * SS)) if outline else 0)

    def polygon(self, points, fill) -> None:
        self.draw.polygon([(x * SS, y * SS) for x, y in points], fill=fill)

    def text(self, xy, message: str, size: float, weight: str = "regular", fill=TEXT, anchor: str = "la") -> None:
        self.draw.text((xy[0] * SS, xy[1] * SS), message, font=font(size, weight), fill=fill, anchor=anchor)

    def text_width(self, message: str, size: float, weight: str = "regular") -> float:
        return self.draw.textlength(message, font=font(size, weight)) / SS

    def glow_dot(self, centre, radius: float, colour: tuple) -> None:
        """A dot with a soft halo, for the moving head of a curve."""
        for scale, amount in ((3.2, 0.85), (2.2, 0.65), (1.5, 0.35)):
            self.circle(centre, radius * scale, fill=mix(colour, background_at(centre[1]), amount))
        self.circle(centre, radius, fill=colour)
        self.circle(centre, radius * 0.45, fill=mix(colour, (255, 255, 255), 0.6))


def fade_text(canvas: Canvas, xy, message: str, size: float, amount: float, weight: str = "regular",
              fill=TEXT, anchor: str = "la", rise: float = 14) -> None:
    """Text that fades in and rises `rise` pixels as `amount` goes 0 -> 1."""
    if amount <= 0:
        return
    colour = mix(background_at(xy[1]), fill, amount)
    canvas.text((xy[0], xy[1] + rise * (1 - amount)), message, size, weight, colour, anchor)


def format_lr(lr: float) -> str:
    """1e-3, 1e-4, 3e-5 as people write them."""
    mantissa, exponent = f"{lr:.0e}".split("e")
    return f"{mantissa}e-{int(exponent[1:])}" if exponent.startswith("-") else f"{mantissa}e{int(exponent)}"
