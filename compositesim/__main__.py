"""コマンドライン: python -m compositesim roundtrip ..."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .decoder_ideal import DecoderConfig, IdealDecoder
from .encoder_ideal import IdealEncoder
from .measure import bar_targets, measure_bars, plot_vectorscope, plot_waveform, sync_pulses_measured
from .patterns import color_bars, load_image, luma_ramp, multiburst, save_image, smooth_test_image
from .timing import TIMINGS


def _make_input(args: argparse.Namespace, height: int, picture_width_s: float) -> np.ndarray:
    w = args.width
    if args.image:
        return load_image(args.image, w, height)
    p = args.pattern
    if p == "bars75":
        return color_bars(w, height, 0.75)
    if p == "bars100":
        return color_bars(w, height, 1.0)
    if p == "ramp":
        return luma_ramp(w, height)
    if p == "multiburst":
        return multiburst(w, height, picture_width_s)
    if p == "smooth":
        return smooth_test_image(w, height)
    raise SystemExit(f"未知のパターン: {p}")


def cmd_roundtrip(args: argparse.Namespace) -> None:
    timing = TIMINGS[args.timing](samples_per_cycle=args.n)
    enc = IdealEncoder(timing)
    dec = IdealDecoder(timing, DecoderConfig(yc_separation=args.yc))
    img = _make_input(args, timing.height, enc.picture_width)

    t0 = time.perf_counter()
    sig = enc.encode(img, frame_index=args.frame)
    t1 = time.perf_counter()
    demod = dec.demodulate(sig, frame_index=args.frame)
    out = dec.to_image(demod, img.shape[1])
    t2 = time.perf_counter()

    print(f"{timing.name}: fs = {timing.fs / 1e6:.4f} MHz, {timing.samples_per_line} サンプル/ライン, "
          f"{timing.samples_per_frame} サンプル/フレーム")
    print(f"encode {1e3 * (t1 - t0):.1f} ms / decode {1e3 * (t2 - t1):.1f} ms (NumPy 参照実装)")
    amp = demod.burst_amplitude_pp
    ph = demod.burst_phase_deg
    ok = ~np.isnan(amp)
    print(f"burst: {np.mean(amp[ok]):.3f} IRE p-p, phase {np.mean(ph[ok]):.3f}° "
          f"(基準位相の補正 {demod.phase_error_deg:+.4f}°)")
    pulses = sync_pulses_measured(sig, timing)
    widths = np.round(pulses[:, 1] * 1e6, 2)
    uniq, cnt = np.unique(widths, return_counts=True)
    print("sync widths [µs]: " + ", ".join(f"{u:g}×{c}" for u, c in zip(uniq, cnt)))

    if not args.image and args.pattern in ("bars75", "bars100"):
        amp_ = 0.75 if args.pattern == "bars75" else 1.0
        print(f"{'bar':8s} {'Y':>7s} {'amp':>7s} {'angle':>8s}   (理論値 Y / amp / angle)")
        for m, t in zip(measure_bars(demod, dec), bar_targets(amp_)):
            ang = f"{m.angle_deg:8.2f}" if t.amplitude > 1e-6 else "       -"
            tang = f"{t.angle_deg:7.2f}" if t.amplitude > 1e-6 else "      -"
            print(f"{m.name:8s} {m.y:7.2f} {m.amplitude:7.2f} {ang}   ({t.y:6.2f} / {t.amplitude:6.2f} / {tang})")

    outdir = Path(args.out)
    save_image(img, outdir / "input.png", scale=args.scale)
    save_image(out, outdir / "decoded.png", scale=args.scale)
    mid = timing.active_lines[timing.height // 2]
    plot_waveform(sig, timing, outdir / "waveform.png", highlight_line=mid)
    plot_vectorscope(demod, timing, outdir / "vectorscope.png")
    np.save(outdir / "composite.npy", sig.astype(np.float32))
    print(f"出力: {outdir.resolve()}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="compositesim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    rt = sub.add_parser("roundtrip", help="理想エンコーダ → 理想受像機の往復と計測")
    rt.add_argument("--pattern", default="bars75", help="bars75 | bars100 | ramp | multiburst | smooth")
    rt.add_argument("--image", help="入力画像のパス (指定時は --pattern より優先)")
    rt.add_argument("--timing", default="240p", choices=sorted(TIMINGS))
    rt.add_argument("--width", type=int, default=256, help="画像の横画素数")
    rt.add_argument("--n", type=int, default=8, help="fs = n × fsc")
    rt.add_argument("--yc", default="notch", choices=["notch", "comb"])
    rt.add_argument("--frame", type=int, default=0, help="フレーム番号 (副搬送波位相に影響)")
    rt.add_argument("--scale", type=int, default=2, help="PNG 保存時の拡大率")
    rt.add_argument("--out", default="out/roundtrip")
    rt.set_defaults(func=cmd_roundtrip)
    args = ap.parse_args()
    if not sys.stdout.isatty():  # パイプ / リダイレクト時は UTF-8 で出す
        sys.stdout.reconfigure(encoding="utf-8")
    args.func(args)


if __name__ == "__main__":
    main()
