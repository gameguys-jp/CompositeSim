"""コマンドライン: python -m compositesim {roundtrip | golden | bench | dgdp} ..."""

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


def cmd_golden(args: argparse.Namespace) -> None:
    from .circuit import golden
    from .circuit.library import LINEAR_BLOCKS
    from .circuit.mna import compile_circuit
    from .circuit.discretize import ModalSystem
    from .circuit.spice import DEFAULT_TRAN_OPTIONS, find_ngspice

    if find_ngspice() is None:
        raise SystemExit("ngspice が見つかりません")
    timing = TIMINGS[args.timing](samples_per_cycle=args.n)
    T = 1.0 / timing.fs
    names = list(LINEAR_BLOCKS) if args.circuit == "all" else args.circuit.split(",")
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"T = {T * 1e9:.3f} ns (fs = {timing.fs / 1e6:.4f} MHz)、過渡: {args.samples} サンプル、ngspice の最大刻み T/{args.div}")
    print(f"{'circuit':14s} {'states':>6s} {'AC max':>9s} {'TRAN max':>9s} {'TRAN rms':>9s} {'ngspice':>8s}")
    for name in names:
        ckt = LINEAR_BLOCKS[name]()
        model = ModalSystem.from_state_space(compile_circuit(ckt))
        ac = golden.compare_ac(ckt, model=model)
        tb = np.arange(args.samples) * T
        vals = golden.random_levels(len(ckt.input_names), args.samples, seed=args.seed)
        t0 = time.perf_counter()
        tr = golden.compare_transient(ckt, tb, vals, args.samples * T, T / args.div, options=DEFAULT_TRAN_OPTIONS, model=model)
        dt = time.perf_counter() - t0
        print(f"{name:14s} {model.n_real_states:6d} {ac.max_rel_error:9.1e} {tr.max_rel_error:9.1e} {tr.rms_rel_error:9.1e} {dt:7.2f}s")
        golden.plot_ac(ac, outdir / f"{name}_ac.png", f"{name}: AC (ngspice vs model)")
        golden.plot_transient(tr, outdir / f"{name}_tran.png", f"{name}: transient, ngspice tmax = T/{args.div}")
    print(f"誤差は出力の最大振幅で正規化。図: {outdir.resolve()}")


def cmd_bench(args: argparse.Namespace) -> None:
    import torch

    from .backend.bench import run

    timing = TIMINGS[args.timing](samples_per_cycle=args.n)
    n = timing.samples_per_frame
    dev = torch.cuda.get_device_name() if torch.cuda.is_available() else "GPU なし"
    print(f"{timing.name}: {n} サンプル/フィールド (fs = {timing.fs / 1e6:.4f} MHz)、チャンク長 {args.chunk}、{dev}")
    if args.nonlinear:
        _bench_nonlinear(args, timing, n)
        return
    results, total = run(n, args.chunk, 1.0 / timing.fs)
    print(f"{'block':13s} {'in':>2s} {'out':>3s} {'states':>6s} {'flop/smp':>8s} {'ref f64':>9s} {'CPU 1thr':>9s} {'GPU':>8s} {'GPU graph':>9s} {'GPU err':>8s}")
    for r in results:
        print(f"{r.name:13s} {r.n_inputs:2d} {r.n_outputs:3d} {r.n_states:6d} {r.flops_per_sample:8.0f} {r.ref_ms:7.1f}ms {r.cpu1_ms:7.2f}ms "
              f"{r.gpu_ms:6.3f}ms {r.graph_ms:7.3f}ms {r.max_rel_error:8.1e}")
    print(f"luma_chain 以外の全ブロックを 1 つの CUDA Graph にまとめた場合: {total:.3f} ms/フィールド")
    print("ref f64 = float64 逐次 (SciPy)、CPU 1thr = float32 チャンク並列 (PyTorch 1 スレッド)、時間はすべて 1 フィールドあたり")


def _bench_nonlinear(args: argparse.Namespace, timing, n: int) -> None:
    from .backend.bench import run_nonlinear

    results, line_s, dgdp = run_nonlinear(n, 1.0 / timing.fs, timing.fsc, seg=args.chunk, table_oversample=args.m)
    lines = n / timing.samples_per_line
    print(f"DK 参照 (Newton 法、float64、CPU 1 スレッド): {line_s:.2f} s/ライン → 1 フィールド ≈ {line_s * lines:.0f} s")
    print(f"{'block':18s} {'実行時表現':38s} {'表':>14s} {'GPU':>8s} {'GPU graph':>9s} {'誤差':>8s}  比較相手")
    for r in results:
        print(f"{r.name:18s} {r.form:38s} {r.table:>14s} {r.gpu_ms:6.3f}ms {r.graph_ms:7.3f}ms {r.max_rel_error:8.1e}  {r.reference}")
    print("エミッタフォロワの DG / DP (変調階段波 1 ライン):")
    for name, d in dgdp.items():
        print(f"  {name:22s} DG {d.dg_pp:.4f} %p-p   DP {d.dp_pp:.4f}°p-p")
    print("時間はすべて 1 フィールドあたり。誤差は出力の振れ幅で正規化")


def cmd_dgdp(args: argparse.Namespace) -> None:
    """出力段 (エミッタフォロワ) の DG / DP を、ngspice と各表現で測る。"""
    from .circuit.dk_table import build_table, probe_ports, simulate_table
    from .circuit.golden import compare_transient_sampled
    from .circuit.library import emitter_follower
    from .circuit.nonlinear import NonlinearCircuit
    from .circuit.spice import find_ngspice
    from .measure import measure_dgdp, modulated_staircase
    from .timing import VOLTS_PER_IRE

    timing = TIMINGS["240p"](samples_per_cycle=args.n)
    T = 1.0 / timing.fs
    line = modulated_staircase(timing.fsc, spc=args.n)
    vin = args.bias + line.ire * 2 * VOLTS_PER_IRE / 0.95  # 出力段の利得 (約 0.95) と 75 Ω の分圧 (1/2) を見込む
    u = np.vstack([vin, np.full(len(vin), 5.0)])
    ckt = emitter_follower(v_bias=args.bias)
    dk = NonlinearCircuit(ckt).linearize()
    rows = {}
    if find_ngspice() is not None:
        r = compare_transient_sampled(ckt, u, T, {"vin": "foh"}, 1, tmax=T / 64, model=dk.discretize(T, {"vin": "foh"}, 1))
        rows["ngspice (T/64)"] = measure_dgdp(r.y_spice[0], line)
    for M in (1, 4):
        dd = dk.discretize(T, {"vin": "foh"}, M)
        y, _ = dd.simulate(u, u_prev=u[:, 0])
        rows[f"DK M={M}"] = measure_dgdp(y[0], line)
    dd = dk.discretize(T, {"vin": "foh"}, 1)
    tab = build_table(dd, probe_ports(dd, u, u_prev=u[:, 0]))
    y, oor = simulate_table(dd, tab, u, u_prev=u[:, 0])
    rows[f"R3 表 {tab.shape[0]}×{tab.shape[1]}"] = measure_dgdp(y[0], line)
    try:
        from .backend.dk_runtime import R2Model

        r2 = R2Model.build(dd, "vin", vin.min() - 0.2, vin.max() + 0.2)
        rows["R2 (静特性 + 線形)"] = measure_dgdp(r2.simulate(u)[0], line)
    except ImportError:  # PyTorch / Triton がない
        pass
    levels = " ".join(f"{lv:7.0f}" for lv in line.levels)
    print(f"変調階段波 (輝度 {levels} IRE、副搬送波 40 IRE p-p)、ベース電位 {args.bias} V")
    print(f"{'':22s} {'DG p-p':>8s} {'DP p-p':>8s}   DP [deg] (段ごと)")
    for name, d in rows.items():
        steps = " ".join(f"{v:+7.4f}" for v in d.dp_deg)
        print(f"{name:22s} {d.dg_pp:7.4f}% {d.dp_pp:7.4f}°   {steps}")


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

    gd = sub.add_parser("golden", help="線形ブロックを ngspice と突き合わせる (AC と過渡)")
    gd.add_argument("--circuit", default="all", help="all またはライブラリの回路名 (カンマ区切り)")
    gd.add_argument("--timing", default="240p", choices=sorted(TIMINGS))
    gd.add_argument("--n", type=int, default=8, help="fs = n × fsc")
    gd.add_argument("--samples", type=int, default=400, help="過渡解析のサンプル数")
    gd.add_argument("--div", type=int, default=64, help="ngspice の最大刻み = T / div")
    gd.add_argument("--seed", type=int, default=1)
    gd.add_argument("--out", default="out/golden")
    gd.set_defaults(func=cmd_golden)

    bn = sub.add_parser("bench", help="線形ブロックの 1 フィールドあたりの実行時間を計測する")
    bn.add_argument("--timing", default="240p", choices=sorted(TIMINGS))
    bn.add_argument("--n", type=int, default=8, help="fs = n × fsc")
    bn.add_argument("--chunk", type=int, default=70, help="チャンク長 (1 フィールドのサンプル数を割り切る値)")
    bn.add_argument("--nonlinear", action="store_true", help="非線形ブロック (出力段、平衡変調器) の実行時表現を計測する")
    bn.add_argument("--m", type=int, default=4, help="平衡変調器の表を作る DK 参照のオーバーサンプリング")
    bn.set_defaults(func=cmd_bench)

    dg = sub.add_parser("dgdp", help="出力段 (エミッタフォロワ) の DG / DP を ngspice と各表現で測る")
    dg.add_argument("--n", type=int, default=8, help="fs = n × fsc")
    dg.add_argument("--bias", type=float, default=2.0, help="ブランキング時のベース電位 [V]")
    dg.set_defaults(func=cmd_dgdp)
    args = ap.parse_args()
    if not sys.stdout.isatty():  # パイプ / リダイレクト時は UTF-8 で出す
        sys.stdout.reconfigure(encoding="utf-8")
    args.func(args)


if __name__ == "__main__":
    main()
