"""生成 → 伝送路 → 受像機を、フィールドをまたいで続けて流す (Phase 5 のグリッチの再現用)。

信号源:
- `l0_frames`: 理想エンコーダ (L0) のフレームを順に出す (副搬送波の位相はフレーム番号で決まる)。画像はフレームごとに変えられる。
- `ref1_frames`: Ref-1 (回路) の 1 フレームを計算し (キャッシュ)、繰り返す。240p は 1 フィールド = 59605 周期で
  副搬送波の位相がフィールドごとに同じなので、静止画なら繰り返しで正しい。
- `switch_source`: 途中で信号源を切り替える (位相のそろっていない別の機器に切り替えたときの乱れ)。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np

from .channel import Channel, ChannelConfig
from .encoder_ideal import EncoderConfig, IdealEncoder
from .receiver import ReceivedField, Receiver, ReceiverConfig
from .timing import VideoTiming


def l0_frames(timing: VideoTiming, image: np.ndarray | Callable[[int], np.ndarray], n_frames: int, start: int = 0,
              config: EncoderConfig | None = None) -> Iterator[np.ndarray]:  # fmt: skip
    """L0 のフレーム (ボルト、75 Ω 終端) を n_frames 枚。image はフレーム番号 → 画像の関数でもよい。"""
    enc = IdealEncoder(timing, config)
    for f in range(start, start + n_frames):
        img = image(f) if callable(image) else image
        yield enc.encode(img, frame_index=f)


def ref1_frame(model, image: np.ndarray, warmup: float = 0.25, cache: bool = True, log=None) -> np.ndarray:
    """Ref-1 (`Ref1Model`、出力段まで表で計算) の 1 フレーム (ボルト、75 Ω 終端)。

    回路は最初の入力の直流の定常状態から始まるので、前の `warmup` フレーム分を余分に計算して捨てる
    (結合容量などの過渡を落とす)。結果は `out/cache` に保存する (キーは回路・格子・画像・コード)。
    """
    from .circuit.ref1_sim import CACHE_DIR, _hash

    codes = model.gen.quantize(image)
    vt = model.gen.video_timing(1.0 / (8 * model.T))
    n = vt.samples_per_frame
    nw = int(round(warmup * n))
    key = _hash("ref1-frame-v1", model.T, model.ref.p, model.gen.cfg, codes.tobytes(), nw)
    path = CACHE_DIR / f"ref1frame_{key}.npy"
    if cache and path.exists():
        return np.load(path)
    (log or (lambda *_: None))("Ref-1 の 1 フレームを計算中…")
    r = model.simulate(vt.frame_offset(0) - nw, n + nw, codes, method="table")
    x = r.y[nw:].copy()
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, x)
    return x


def ref1_frames(model, image: np.ndarray, n_frames: int, log=None) -> Iterator[np.ndarray]:
    """Ref-1 の 1 フレームを n_frames 回繰り返す (240p は副搬送波の位相がフィールドごとに同じなので、静止画なら正しい)。"""
    if model.gen.timing.lines_per_frame % 2:
        raise ValueError("繰り返しで正しいのは 240p (半ラインなし) だけです")
    x = ref1_frame(model, image, log=log)
    for _ in range(n_frames):
        yield x


def ref3_frame(model, image: np.ndarray, warmup: float = 0.25, cache: bool = True, log=None) -> np.ndarray:
    """Ref-3 (`Ref3Model`、出力段まで表で計算) の 1 フレーム (ボルト、75 Ω 終端)。`ref1_frame` と同じく前の `warmup` フレーム分を
    余分に計算して捨てる。始めるのはフロントポーチ (DAC が黒。結合コンデンサの初期状態がクランプの落ち着いた値に近い)。
    結果は `out/cache` に保存する。
    """
    from .circuit.ref1_sim import CACHE_DIR, _hash
    from .circuit.ref3_sim import FRONT

    codes = model.gen.quantize(image)
    vt = model.gen.video_timing(1.0 / (8 * model.T))
    n = vt.samples_per_frame
    spl = vt.samples_per_line
    nw = int(round(warmup * n / spl)) * spl + FRONT
    key = _hash("ref3-frame-v1", model.T, model.ref.p, model.gen.cfg, codes.tobytes(), nw)
    path = CACHE_DIR / f"ref3frame_{key}.npy"
    if cache and path.exists():
        return np.load(path)
    log = log or (lambda *_: None)
    log("Ref-3 の 1 フレームを計算中…")
    r = model.simulate(vt.frame_offset(0) - nw, n + nw, codes, method="table")
    if r.extra["out_of_range"]:
        log(f"警告: 出力段の表の範囲外の点 {r.extra['out_of_range']}")
    x = r.y[nw:].copy()
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, x)
    return x


def ref3_frames(model, image: np.ndarray, n_frames: int, log=None) -> Iterator[np.ndarray]:
    """Ref-3 の 1 フレームを n_frames 回繰り返す (240p だけ。`ref1_frames` と同じ)。"""
    if model.gen.timing.lines_per_frame % 2:
        raise ValueError("繰り返しで正しいのは 240p (半ラインなし) だけです")
    x = ref3_frame(model, image, log=log)
    for _ in range(n_frames):
        yield x


def ref2_frame(model, pix: np.ndarray, warmup: float = 0.25, cache: bool = True, log=None) -> np.ndarray:
    """Ref-2 (`Ref2Model`、表で計算) の 1 フレーム (ボルト、75 Ω 終端)。pix はパレットの番号 (H, width_px)。

    `ref1_frame` と同じく、前の `warmup` フレーム分を余分に計算して捨てる。結果は `out/cache` に保存する。
    """
    from .circuit.ref2_sim import CACHE_DIR, _hash

    pix = np.asarray(pix, dtype=np.int64)
    vt = model.gen.video_timing(1.0 / (8 * model.T))
    n = vt.samples_per_frame
    nw = int(round(warmup * n))
    key = _hash("ref2-frame-v1", model.T, model.ref.p, model.gen.cfg, pix.tobytes(), nw)
    path = CACHE_DIR / f"ref2frame_{key}.npy"
    if cache and path.exists():
        return np.load(path)
    log = log or (lambda *_: None)
    log("Ref-2 の 1 フレームを計算中…")
    r = model.simulate(vt.frame_offset(0) - nw, n + nw, pix, method="table")
    if r.extra["out_of_range"]:
        log(f"警告: 出力段の表の範囲外の点 {r.extra['out_of_range']}")
    x = r.y[nw:].copy()
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, x)
    return x


def ref2_run(model, pix: np.ndarray, frames: int, cache: bool = True, log=None) -> np.ndarray:
    """Ref-2 (`Ref2Model`、表で計算) を、フレーム 0 の先頭の直流の定常状態から frames フレーム ((frames, n) [V])。

    本番のランタイム (`export.export_ref2`) の最初のフレームと同じ始め方 (検証用)。結果は `out/cache` に保存する。
    """
    from .circuit.ref2_sim import CACHE_DIR, _hash

    pix = np.asarray(pix, dtype=np.int64)
    vt = model.gen.video_timing(1.0 / (8 * model.T))
    n = vt.samples_per_frame
    key = _hash("ref2-run-v1", model.T, model.ref.p, model.gen.cfg, pix.tobytes(), frames)
    path = CACHE_DIR / f"ref2run_{key}.npy"
    if cache and path.exists():
        return np.load(path)
    (log or (lambda *_: None))(f"Ref-2 の {frames} フレームを計算中…")
    x = model.simulate(vt.frame_offset(0), frames * n, pix, method="table").y.reshape(frames, n)
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, x)
    return x


def ref3_run(model, codes: np.ndarray, frames: int, start: int = 0, cache: bool = True, log=None) -> np.ndarray:
    """Ref-3 (`Ref3Model`、表で計算) を、絶対サンプル start の直流の定常状態から frames フレーム ((frames, n) [V])。

    本番のランタイム (`export.export_ref3`) の最初のフレームと同じ始め方 (検証用)。結果は `out/cache` に保存する
    (キーは回路のブロックの SPICE の文と、画素・格子・デジタル部の設定)。
    """
    from .circuit.ref3_sim import CACHE_DIR, _hash

    codes = np.asarray(codes, dtype=np.int64)
    n = model.gen.video_timing(1.0 / (8 * model.T)).samples_per_frame
    r = model.ref
    key = _hash("ref3-run-v1", repr(r.p), r.l1().to_spice(), r.out().to_spice(), r.mod_u().to_spice(), r.mod_v().to_spice(),
                r.t_bf_delay, r.t_bf_width, model.T, model.gen.cfg, codes.tobytes(), frames, start)  # fmt: skip
    path = CACHE_DIR / f"ref3run_{key}.npy"
    if cache and path.exists():
        return np.load(path)
    (log or (lambda *_: None))(f"Ref-3 の {frames} フレームを計算中…")
    x = model.simulate(start, frames * n, codes, method="table").y.reshape(frames, n)
    if cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(path, x)
    return x


def ref2_frames(model, pix: np.ndarray, n_frames: int, log=None) -> Iterator[np.ndarray]:
    """Ref-2 の 1 フレームを n_frames 回繰り返す (240p だけ。`ref1_frames` と同じ)。"""
    if model.gen.timing.lines_per_frame % 2:
        raise ValueError("繰り返しで正しいのは 240p (半ラインなし) だけです")
    x = ref2_frame(model, pix, log=log)
    for _ in range(n_frames):
        yield x


def switch_source(a: Iterable[np.ndarray], b: Iterable[np.ndarray], skip: int) -> Iterator[np.ndarray]:
    """a を出し切ったあと、b の最初の `skip` サンプルを捨てて続ける (切り替えの瞬間に H・V・副搬送波の位相が飛ぶ)。"""
    yield from a
    first = True
    for x in b:
        if first:
            x = x[skip:]
            first = False
        yield x


@dataclass
class ChainResult:
    fields: list[ReceivedField]
    receiver: Receiver
    channel: Channel
    inputs: list[np.ndarray] = field(default_factory=list)  # 受像機の入力 (keep_inputs=True のとき)


def run_chain(frames: Iterable[np.ndarray], fs: float, channel: ChannelConfig | None = None,
              receiver: ReceiverConfig | None = None, keep_inputs: bool = False) -> ChainResult:  # fmt: skip
    """フレームの列を伝送路と受像機に順に流し、表示されたフィールドを返す (最後の途中のフィールドを含む)。"""
    ch = Channel(fs, channel)
    rx = Receiver(fs, receiver)
    fields: list[ReceivedField] = []
    inputs = []
    for x in frames:
        y = ch.process(x)
        if keep_inputs:
            inputs.append(y)
        fields += rx.feed(y)
    fields += rx.flush()
    return ChainResult(fields, rx, ch, inputs)


def frame_image(fields: list[ReceivedField], height: int) -> np.ndarray:
    """連続する 2 フィールドを重ねた (2·height, width, 3) の画像 (インタレースの 1 フレーム)。"""
    w = fields[0].yuv.shape[2]
    img = np.zeros((2 * height, w, 3))
    for fl in fields:
        rgb = fl.rgb
        for i, r2 in enumerate(fl.rows):
            if 0 <= r2 < 2 * height:
                img[r2] = rgb[i]
    return img
