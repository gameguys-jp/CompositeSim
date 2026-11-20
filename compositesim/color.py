"""R'G'B' (ガンマ補正済み) ⇔ Y'UV の変換 (SMPTE 170M の係数)。

U = 0.492111 (B' - Y')、V = 0.877283 (R' - Y')。
副搬送波は C = U sin(ωt) + V cos(ωt) とし、ベクトルスコープは U を右 (0°)、V を上 (90°) にとる。
バーストは -U 軸 (180°) に置く。
"""

from __future__ import annotations

import numpy as np

KR, KG, KB = 0.299, 0.587, 0.114
U_SCALE = 0.492111
V_SCALE = 0.877283


def rgb_to_yuv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = KR * r + KG * g + KB * b
    return y, U_SCALE * (b - y), V_SCALE * (r - y)


def yuv_to_rgb(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    b = y + u / U_SCALE
    r = y + v / V_SCALE
    g = (y - KR * r - KB * b) / KG
    return np.stack([r, g, b], axis=-1)
