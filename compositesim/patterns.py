"""テストパターンと画像の入出力。画像は (height, width, 3) の R'G'B' (0〜1、float64)。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# カラーバーの並び (左から)。値は 100% 振幅での R'G'B'
BARS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("white", (1, 1, 1)),
    ("yellow", (1, 1, 0)),
    ("cyan", (0, 1, 1)),
    ("green", (0, 1, 0)),
    ("magenta", (1, 0, 1)),
    ("red", (1, 0, 0)),
    ("blue", (0, 0, 1)),
    ("black", (0, 0, 0)),
)


def color_bars(width: int, height: int, amplitude: float = 0.75) -> np.ndarray:
    """8 本の縦カラーバー (振幅 amplitude、彩度 100%)。NTSC-J なので黒 = 0。"""
    img = np.zeros((height, width, 3))
    edges = np.linspace(0, width, len(BARS) + 1).round().astype(int)
    for i, (_, rgb) in enumerate(BARS):
        img[:, edges[i] : edges[i + 1], :] = amplitude * np.asarray(rgb, dtype=np.float64)
    return img


def luma_ramp(width: int, height: int) -> np.ndarray:
    ramp = np.linspace(0.0, 1.0, width)
    return np.broadcast_to(ramp[None, :, None], (height, width, 3)).copy()


def multiburst(
    width: int,
    height: int,
    picture_width_s: float,
    freqs_hz: tuple[float, ...] = (0.5e6, 1.0e6, 2.0e6, 3.0e6, 3.58e6, 4.2e6),
    amplitude: float = 0.4,
) -> np.ndarray:
    """灰色の上に輝度の正弦波パケットを並べる (クロスカラーの確認用)。

    周波数は「画像の幅 = picture_width_s 秒」として換算する。
    画素数が足りない (ナイキストを超える) 周波数はエイリアスするので、width は十分大きくとること。
    """
    t = (np.arange(width) + 0.5) / width * picture_width_s
    line = np.full(width, 0.5)
    edges = np.linspace(0, width, len(freqs_hz) + 1).round().astype(int)
    for i, f in enumerate(freqs_hz):
        s = slice(edges[i] + width // 100, edges[i + 1] - width // 100)
        line[s] = 0.5 + amplitude * np.sin(2 * np.pi * f * t[s])
    return np.broadcast_to(line[None, :, None], (height, width, 3)).copy()


def smooth_test_image(width: int, height: int) -> np.ndarray:
    """低周波だけからなる滑らかなカラー画像 (往復誤差の確認用)。"""
    x = np.linspace(0.0, 1.0, width)[None, :]
    y = np.linspace(0.0, 1.0, height)[:, None]
    r = 0.5 + 0.35 * np.sin(2 * np.pi * (0.6 * x + 0.3 * y))
    g = 0.5 + 0.35 * np.sin(2 * np.pi * (0.4 * x - 0.5 * y) + 1.0)
    b = 0.5 + 0.35 * np.cos(2 * np.pi * (0.8 * x + 0.2 * y))
    return np.stack([r, g, b], axis=-1)


def load_image(path: str | Path, width: int, height: int) -> np.ndarray:
    """画像を読み込み (width, height) にリサイズする。sRGB の値をそのまま R'G'B' として扱う。"""
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
        return np.asarray(im, dtype=np.float64) / 255.0


def save_image(img: np.ndarray, path: str | Path, scale: int = 1) -> None:
    from PIL import Image

    a = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    im = Image.fromarray(a)
    if scale != 1:
        im = im.resize((im.width * scale, im.height * scale), Image.Resampling.NEAREST)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
