"""コマンドライン: python -m compositesim {roundtrip | golden | bench | dgdp | osc | ref1 | ref2 | ref3 | receive | runtime} ..."""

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


def cmd_osc(args: argparse.Namespace) -> None:
    """主発振器 (水晶のピアス発振) の周期定常解と位相感度。"""
    from .circuit.library import Crystal, pierce_oscillator
    from .circuit.oscillator import find_pss

    xt = Crystal()
    print(f"水晶: 負荷時 {xt.f_load / 1e6:.6f} MHz (CL = {xt.c_load * 1e12:.0f} pF)、直列共振 {xt.f_series / 1e6:.6f} MHz、Q = {xt.q:.0f}")
    t0 = time.perf_counter()
    pss = find_pss(pierce_oscillator(), M=args.m, initial={"#il:lx1": 8e-3}, log=print)
    dt = time.perf_counter() - t0
    print(f"周期定常解 (M = {args.m}、{dt:.1f} s): f = {pss.frequency / 1e6:.6f} MHz ({(pss.frequency / xt.f_load - 1) * 1e6:+.2f} ppm)")
    print(f"  Floquet 乗数: {', '.join(f'{abs(z):.6f}' for z in pss.floquet[:4])}")
    lx = pss.output("#il:lx1")
    print(f"  水晶の電流 {np.abs(lx).max() * 1e3:.2f} mA (片振幅)、x1 {np.ptp(pss.output('x1')):.2f} Vp-p、x2 {np.ptp(pss.output('x2')):.2f} Vp-p")
    print(f"  クロックの立ち上がり (2.5 V): 周期の {pss.crossing('clk', 2.5) / pss.period:.4f}")
    push = pss.pushing("vdd")
    print(f"  電源電圧に対する周波数の感度 (PPV): {-push / pss.period * 1e6:+.3f} ppm/V")
    ppv = pss.input_ppv("vdd")
    print(f"  電源の位相感度 (1 周期内): {ppv.min():.3e} 〜 {ppv.max():.3e} 1/V")


def cmd_ref1(args: argparse.Namespace) -> None:
    """Ref-1 (ゲーム機風の生成回路) か Ref-3 (エンコーダ IC 型) をブロック分割のモデルで計算し、ngspice または L0 と比べる。"""
    from .circuit.ref1_sim import Ref1Model, evaluate_frame, oscillator_grid, plot_spice_compare
    from .timing import FSC_NTSC

    circuit = getattr(args, "circuit", "ref1")
    ref3 = circuit in ("ref3", "fc85")
    label, tag = {"ref1": ("Ref-1", "ref1"), "ref3": ("Ref-3", "ref3"), "fc85": ("fc85", "fc85")}[circuit]
    if circuit == "fc85":
        from .circuit.fc85 import Fc85Config, Fc85Generator, Fc85Model

        cfg85 = Fc85Config(dot_phase=args.dot_phase)

        def Model(timing, T, log=None):
            return Fc85Model(T, cfg85, log=log)

        timing = Fc85Generator(cfg85).timing
        if args.yc == "comb":  # 228 fsc のラインでは隣のラインの色が反転しない
            print("fc85 は 1 ラインが 228 fsc で、理想受像機のくし形は使えない。トラップ (notch) にする")
            args.yc = "notch"
        if args.calibrate:
            raise SystemExit("fc85 の回路は Ref-3 と同じ (調整は ref3 --calibrate)")
    elif ref3:
        from .circuit.ref3_sim import Ref3Model as Model
    else:
        Model = Ref1Model

    if circuit != "fc85":
        timing = TIMINGS[args.timing]()
    if args.grid == "osc":
        T, _ = oscillator_grid(log=print)
        fsc = 1 / (8 * T)
        print(f"格子: 主発振器の周期定常解から T = {T * 1e9:.6f} ns (fsc = {fsc / 1e6:.6f} MHz、{(fsc / FSC_NTSC - 1) * 1e6:+.2f} ppm)")
    else:
        T = 1.0 / timing.fs
        print(f"格子: 規格の値 T = {T * 1e9:.6f} ns")
    if args.calibrate:
        if ref3:
            from .circuit.ref3_sim import calibrate
        else:
            from .circuit.ref1_sim import calibrate

        print("出力のレベルの調整 (白 714 mV、同期 −286 mV、バースト 286 mV p-p):")
        p, _ = calibrate(timing, T, log=print)
        print(f"trim_y = {p.trim_y:.5f}、trim_sync = {p.trim_sync:.5f}、trim_c = {p.trim_c:.5f}")
        return
    t0 = time.perf_counter()
    model = Model(timing, T, log=print)
    print(f"モデルの準備 {time.perf_counter() - t0:.1f} s (OUT: {model.out_dk.d} 状態、変調器の表: 区間内 {model.m_mod} 点)")
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    img = _make_input(args, timing.height, model.gen.picture_window()[1])
    codes = model.gen.quantize(img)

    if args.spice is not None:
        n0 = args.spice * timing.samples_per_line - args.pre
        n = args.samples
        t1 = time.perf_counter()
        r = model.simulate(n0, n, codes)
        t2 = time.perf_counter()
        sp = model.run_spice(n0, n, codes, tmax=T / args.div)
        t3 = time.perf_counter()
        sk = args.skip
        print(f"ライン {args.spice} の前 {args.pre} サンプルから {n} サンプル (最初の {sk} サンプルは比べない)。"
              f"モデル {t2 - t1:.1f} s、ngspice (最大刻み T/{args.div}) {t3 - t2:.1f} s")
        rows = [("out", r.y, sp["out"]), ("vsu", r.vs[0], sp["vsu"]), ("vsv", r.vs[1], sp["vsv"]),
                ("cu", r.extra["cu"], sp["cu"]), ("cv", r.extra["cv"], sp["cv"])]  # fmt: skip
        print(f"{'信号':6s} {'p-p [V]':>8s} {'最大誤差':>10s} {'(p-p 比)':>9s} {'RMS (p-p 比)':>12s}")
        for name, a, b in rows:
            e = a[sk:] - b[sk:]
            pp = float(np.ptp(b[sk:]))
            print(f"{name:6s} {pp:8.4f} {np.abs(e).max() * 1e3:8.3f}mV {np.abs(e).max() / pp:9.2e} {np.sqrt(np.mean(e**2)) / pp:12.2e}")
        tk = np.arange(n) * T
        plot_spice_compare(tk[sk:], r.y[sk:], sp["out"][sk:], outdir / "spice_compare.png", f"{label} composite, line {args.spice}")
        np.savez(outdir / "spice_compare.npz", t=tk, model=r.y, spice=sp["out"])
        print(f"出力: {outdir.resolve()}")
        return

    t1 = time.perf_counter()
    ev = evaluate_frame(model, img, args.frame, yc=args.yc, log=print)
    print(f"1 フレームの計算と復調 {time.perf_counter() - t1:.1f} s。回路の遅延 {ev.delay:.2f} サンプル ({ev.delay * T * 1e9:.1f} ns)")
    for name, dm in ((label, ev.demod_ref1), ("L0", ev.demod_l0)):
        amp = dm.burst_amplitude_pp
        ok = ~np.isnan(amp)
        print(f"  {name:5s} バースト {np.mean(amp[ok]):.2f} IRE p-p (ばらつき {np.std(amp[ok]):.3f})、位相の補正 {dm.phase_error_deg:+.2f}°")
    if not args.image and args.pattern in ("bars75", "bars100"):
        print(f"{'bar':8s} {'Y':>7s} {'amp':>7s} {'angle':>8s}   (L0: Y / amp / angle)")
        for a, b in zip(measure_bars(ev.demod_ref1, ev.decoder), measure_bars(ev.demod_l0, ev.decoder)):
            ang = f"{a.angle_deg:8.2f}" if b.amplitude > 0.5 else "       -"
            angb = f"{b.angle_deg:7.2f}" if b.amplitude > 0.5 else "      -"
            print(f"{a.name:8s} {a.y:7.2f} {a.amplitude:7.2f} {ang}   ({b.y:6.2f} / {b.amplitude:6.2f} / {angb})")
    print(f"同期を基準にした遅延 (回路の群遅延): 輝度 {ev.luma_delay * T * 1e9:.0f} ns、色 {ev.chroma_delay * T * 1e9:.0f} ns、"
          f"Y/C の差 {(ev.chroma_delay - ev.luma_delay) * T * 1e9:+.1f} ns")
    print(f"L0 との差 (復調画像の PSNR): 同期でそろえて {ev.psnr:.1f} dB、輝度の遅延を戻して {ev.psnr_aligned:.1f} dB")
    save_image(model.gen.code_image(codes), outdir / "input.png", scale=args.scale)
    save_image(ev.image_ref1, outdir / f"decoded_{tag}.png", scale=args.scale)
    save_image(ev.image_l0, outdir / "decoded_l0.png", scale=args.scale)
    vt = ev.decoder.timing
    mid = vt.active_lines[vt.height // 2]
    from .timing import VOLTS_PER_IRE

    # 出力は AC 結合なので、映像の平均レベルで直流が動く。波形モニタには直流再生 (クランプ) した波形を出す
    clamped = IdealDecoder(vt, DecoderConfig(clamp=True)).restore_levels(ev.composite / VOLTS_PER_IRE) * VOLTS_PER_IRE
    plot_waveform(clamped, vt, outdir / "waveform.png", highlight_line=mid)
    plot_vectorscope(ev.demod_ref1, vt, outdir / "vectorscope.png")
    np.save(outdir / "composite.npy", ev.composite.astype(np.float32))
    print(f"出力: {outdir.resolve()}")


def cmd_ref2(args: argparse.Namespace) -> None:
    """Ref-2 (デジタル位相選択型の生成回路) を計算し、ngspice (短区間) または L0 (1 フレーム) と比べる。"""
    from .circuit.digital_ps import palette_chart
    from .circuit.ref2_sim import Ref2Model, calibrate, evaluate_frame, measure_levels
    from .circuit.ref1_sim import plot_spice_compare
    from .timing import VOLTS_PER_IRE

    timing = TIMINGS[args.timing]()
    T = 1.0 / timing.fs
    if args.calibrate:
        print("出力のレベルの調整 (白 714 mV):")
        p, _ = calibrate(timing, T, log=print)
        print(f"trim = {p.trim:.5f}")
        return
    model = Ref2Model(timing, T, log=print)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    gen = model.gen
    if args.image or args.pattern != "palette":
        pix = gen.quantize(_make_input(args, timing.height, gen.picture_window()[1]))
    else:
        pix = palette_chart(gen)
    lv = measure_levels(model)
    print(f"レベル (75 Ω 終端、ブランキング基準): 白 {lv.white * 1e3:.2f} mV、同期 {lv.sync * 1e3:.2f} mV、"
          f"バースト {lv.burst_pp / VOLTS_PER_IRE:.2f} IRE p-p")  # fmt: skip

    if args.spice is not None:
        n0 = args.spice * timing.samples_per_line - args.pre
        n = args.samples
        t1 = time.perf_counter()
        r = model.simulate(n0, n, pix)
        t2 = time.perf_counter()
        sp = model.run_spice(n0, n, pix, tmax=T / args.div)
        t3 = time.perf_counter()
        sk = args.skip
        n2 = int((r.signals.tau2 > 0).any(axis=0).sum())
        print(f"ライン {args.spice} の前 {args.pre} サンプルから {n} サンプル (最初の {sk} サンプルは比べない。区間内に 2 つのエッジがある"
              f"区間 {n2})。モデル {t2 - t1:.1f} s、ngspice (最大刻み T/{args.div}) {t3 - t2:.1f} s")  # fmt: skip
        print(f"{'信号':6s} {'p-p [V]':>8s} {'最大誤差':>10s} {'(p-p 比)':>9s} {'RMS (p-p 比)':>12s}")
        for name in ("out", "base", "o_out"):
            a, b = r.extra[name][sk:], sp[name][sk:]
            e = a - b
            pp = float(np.ptp(b))
            print(f"{name:6s} {pp:8.4f} {np.abs(e).max() * 1e3:8.3f}mV {np.abs(e).max() / pp:9.2e} {np.sqrt(np.mean(e**2)) / pp:12.2e}")
        tk = np.arange(n) * T
        plot_spice_compare(tk[sk:], r.y[sk:], sp["out"][sk:], outdir / "spice_compare.png", f"Ref-2 composite, line {args.spice}")
        np.savez(outdir / "spice_compare.npz", t=tk, model=r.y, spice=sp["out"])
        print(f"出力: {outdir.resolve()}")
        return

    t1 = time.perf_counter()
    ev = evaluate_frame(model, pix, yc=args.yc, log=print)
    print(f"1 フレームの計算と復調 {time.perf_counter() - t1:.1f} s。回路の遅延 {ev.delay:.2f} サンプル ({ev.delay * T * 1e9:.1f} ns)")
    for name, dm in (("Ref-2", ev.demod_ref2), ("L0", ev.demod_l0)):
        amp = dm.burst_amplitude_pp
        ok = ~np.isnan(amp)
        print(f"  {name:5s} バースト {np.mean(amp[ok]):.2f} IRE p-p (ばらつき {np.std(amp[ok]):.3f})、位相の補正 {dm.phase_error_deg:+.2f}°")
    if not args.image and args.pattern == "palette":
        dec = ev.decoder
        rows = np.asarray(dec.timing.active_lines)
        pos = dec.sample_positions(pix.shape[1]).astype(int)
        h = len(rows)
        print("パレット (輝度・色相): Ref-2 の Y / 振幅 / 色相 (L0 の Y / 振幅 / 色相)。理想受像機には ACC がない")
        for lum in range(4):
            rs = rows[lum * h // 4 + h // 24 : (lum + 1) * h // 4 - h // 24]
            for hue in range(14):
                cs = pos[hue * 16 + 4 : hue * 16 + 12]
                vals = []
                for dm in (ev.demod_ref2, ev.demod_l0):
                    y, u, v = (p[rs][:, cs].mean() for p in (dm.y, dm.u, dm.v))
                    vals.append((y, np.hypot(u, v), np.degrees(np.arctan2(v, u)) % 360))
                (ya, aa, ga), (yb, ab, gb) = vals
                ang = f"{ga:6.1f}" if ab > 0.5 else "     -"
                angb = f"{gb:6.1f}" if ab > 0.5 else "     -"
                print(f"  {lum} {hue:2d}  {ya:7.2f} {aa:6.2f} {ang}   ({yb:6.2f} / {ab:6.2f} / {angb})")
    print(f"L0 との差 (復調画像の PSNR、同期でそろえて): {ev.psnr:.1f} dB")
    save_image(np.clip(gen.index_image(pix), 0, 1), outdir / "input.png", scale=args.scale)
    save_image(ev.image_ref2, outdir / "decoded_ref2.png", scale=args.scale)
    save_image(ev.image_l0, outdir / "decoded_l0.png", scale=args.scale)
    vt = ev.decoder.timing
    mid = vt.active_lines[vt.height // 2]
    clamped = IdealDecoder(vt, DecoderConfig(clamp=True)).restore_levels(ev.composite / VOLTS_PER_IRE) * VOLTS_PER_IRE
    plot_waveform(clamped, vt, outdir / "waveform.png", highlight_line=mid)
    plot_vectorscope(ev.demod_ref2, vt, outdir / "vectorscope.png")
    np.save(outdir / "composite.npy", ev.composite.astype(np.float32))
    print(f"出力: {outdir.resolve()}")


def _parse_overrides(items: list[str] | None, cls) -> dict:
    """"key=value" の並びを dataclass のフィールドの型に合わせて変換する。"""
    import dataclasses

    fields = {f.name: f for f in dataclasses.fields(cls)}
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        k = k.strip().replace("-", "_")
        if k not in fields:
            raise SystemExit(f"{cls.__name__} に {k} という設定はありません: {', '.join(fields)}")
        default = fields[k].default
        if isinstance(default, bool):
            out[k] = v.strip().lower() in ("1", "true", "yes", "on")
        elif isinstance(default, tuple):
            out[k] = tuple(float(x) for x in v.split(",") if x.strip())
        elif isinstance(default, int):
            out[k] = int(v)
        elif isinstance(default, float):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def cmd_receive(args: argparse.Namespace) -> None:
    """信号源 → 伝送路 → 受像機を数フレーム流し、表示されたフィールドを画像に書き出す (グリッチの観察用)。"""
    from .channel import ChannelConfig
    from .receiver import ReceiverConfig
    from .scenario import frame_image, l0_frames, ref1_frames, run_chain, switch_source

    timing = TIMINGS[args.timing]()
    ch_kw = _parse_overrides(args.ch, ChannelConfig)
    rx_kw = _parse_overrides(args.rx, ReceiverConfig)
    rx_kw.setdefault("yc", args.yc)
    t0 = time.perf_counter()
    if args.source == "ref1":
        from .circuit.ref1_sim import Ref1Model, oscillator_grid

        T = oscillator_grid(log=print)[0] if args.grid == "osc" else 1.0 / timing.fs
        model = Ref1Model(timing, T, log=print)
        fsc = 1.0 / (8 * T)
        vt = model.gen.video_timing(fsc)
        img = _make_input(args, timing.height, model.gen.picture_window(fsc)[1])
        frames = ref1_frames(model, img, args.frames, log=print)
        fs = 1.0 / T
        cfg = ReceiverConfig.for_timing(vt, width=args.out_width, picture=model.gen.picture_window(fsc), **rx_kw)
        print(f"信号源: Ref-1 (格子 {args.grid}、fsc = {fsc / 1e6:.6f} MHz)")
    else:
        img = _make_input(args, timing.height, IdealEncoder(timing).picture_width)
        frames = l0_frames(timing, img, args.frames, start=args.frame)
        if args.switch is not None:
            frames = switch_source(l0_frames(timing, img, args.switch_after, start=args.frame), 
                                   l0_frames(timing, img, args.frames, start=args.frame + 7), args.switch)  # fmt: skip
        fs = timing.fs
        cfg = ReceiverConfig.for_timing(timing, width=args.out_width, **rx_kw)
        print("信号源: L0 (理想エンコーダ)")
    r = run_chain(frames, fs, ChannelConfig(**ch_kw), cfg)
    dt = time.perf_counter() - t0
    rx = r.receiver
    print(f"{len(r.fields)} フィールド、{len(rx.lines)} ライン ({dt:.1f} s)")
    print("field  帰線   行数  AFC誤差[ns] (最大/中央)  周期[サンプル]  色ON  ロック  バースト[IRE]")
    for fl in r.fields:
        e = np.array([abs(ln.afc_error) for ln in fl.lines if not ln.afc_gated]) / fs * 1e9
        P = np.median([ln.period for ln in fl.lines]) if fl.lines else float("nan")
        on = np.mean([ln.chroma.color_on for ln in fl.lines]) if fl.lines else 0.0
        lk = np.median([ln.chroma.lock for ln in fl.lines]) if fl.lines else 0.0
        b = np.median([ln.chroma.burst_amp for ln in fl.lines]) if fl.lines else 0.0
        e_max, e_med = (e.max(), np.median(e)) if len(e) else (0.0, 0.0)
        print(f"{fl.index:5d}  {'同期' if fl.synced else '自走'}  {len(fl.rows):4d}  {e_max:9.2f} / {e_med:7.2f}"
              f"         {P:9.3f}   {on:4.2f}  {lk:6.3f}  {b:8.2f}")  # fmt: skip
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    save_image(img, outdir / "input.png", scale=args.scale)
    interlaced = timing.lines_per_frame % 2 == 1
    for fl in r.fields:
        save_image(np.clip(fl.image(cfg.height), 0, 1), outdir / f"field_{fl.index:03d}.png", scale=args.scale)
    if interlaced and len(r.fields) >= 2:
        save_image(np.clip(frame_image(r.fields[-3:-1], cfg.height), 0, 1), outdir / "frame.png", scale=args.scale)
    print(f"出力: {outdir.resolve()}")


def _display_window(args: argparse.Namespace, model, fsc: float) -> tuple[float, float]:
    """受像機の表示の横の窓 (同期前縁からの開始 [s]、幅 [s])。既定は生成側のデジタル部の映像期間 (標準の信号で合わせた
    受像機と同じ)。--align-picture なら生成回路の輝度の遅れ (同期に対する群遅延、`path_delays`) だけ右にずらす。"""
    from .circuit.ref1_sim import path_delays

    ps, pw = model.gen.picture_window(fsc)
    if not args.align_picture:
        return ps, pw
    pd = path_delays(model.ref)
    d = pd["luma"] - pd["sync"]
    print(f"表示の窓: 生成回路の輝度の遅れ {d * 1e9:.0f} ns だけ右にずらす")
    return ps + d, pw


def cmd_runtime(args: argparse.Namespace) -> None:
    """実時間ランタイム (GPU + Rust の遅いパス) で信号源 → 伝送路 → 受像機を回し、1 フレームあたりの時間を測る。"""
    import torch

    from .channel import ChannelConfig
    from .receiver import ReceiverConfig
    from .runtime.chain import ChainRuntime, HostSource, Ref1Source, summarize
    from .scenario import l0_frames

    if not args.native and not torch.cuda.is_available():
        raise SystemExit("CUDA が必要です (本番のランタイムは --native)")
    timing = TIMINGS[args.timing]()
    ch_kw = _parse_overrides(args.ch, ChannelConfig)
    rx_kw = _parse_overrides(args.rx, ReceiverConfig)
    rx_kw.setdefault("yc", args.yc)
    t0 = time.perf_counter()
    if args.source == "ref1":
        from .circuit.ref1_sim import Ref1Model, oscillator_grid, wide_digital
        from .runtime.ref1_gpu import LATENCY, Ref1Gpu

        T = oscillator_grid(log=print)[0] if args.grid == "osc" else 1.0 / timing.fs
        model = Ref1Model(timing, T, log=print, digital=wide_digital() if args.wide else None)
        fsc = 1.0 / (8 * T)
        vt = model.gen.video_timing(fsc)
        img = _make_input(args, timing.height, model.gen.picture_window(fsc)[1])
        codes = model.gen.quantize(img)
        n = vt.samples_per_frame
        fs = 1.0 / T
        cfg = ReceiverConfig.for_timing(vt, width=args.out_width, picture=_display_window(args, model, fsc), **rx_kw)
        if args.light is not None:
            if not args.native:
                raise SystemExit("--light は本番のランタイム (--native) だけ")
            from .circuit.ref1_light import build_light

            # 遅いモード: 4 ビットの DAC は実 2 個 + 複素の組 (偶数、既定 10)、広い DAC は実 1 個 + 複素の組 (奇数、既定 11)
            lm = build_light(model, ds=args.light or (11 if args.wide else 10), log=print)
            print(f"信号源: Ref-1 の軽い版 (モード L: 遅いモード {lm.ds} 個、FIR {lm.lf} サンプル、切った誤差の上限 {lm.bound:.1e} V)")
            _runtime_native(args, lm, fs, n, ChannelConfig(**ch_kw), cfg, timing.lines_per_frame % 2 == 1, t0, codes=codes)
            return
        passes = args.passes
        if passes == 0:
            passes, est = Ref1Gpu.choose_passes(model, n, codes, budget=args.budget, start=vt.frame_offset(0) + LATENCY)
            print("固定点の回数の自動選択: " + ", ".join(f"{i + 1} 回 {e:.1e}" for i, e in enumerate(est)) + f" → {passes} 回")
        if args.native:
            source = Ref1Gpu(model, n, codes, start=vt.frame_offset(0) + LATENCY, passes=passes, device="cpu")
        else:
            source = Ref1Source(Ref1Gpu(model, n, codes, start=vt.frame_offset(0) + LATENCY, passes=passes))
        print(f"信号源: Ref-1 GPU (格子 {args.grid}、固定点 {passes} 回)")
    elif args.source == "ref3":
        if not args.native:
            raise SystemExit("Ref-3 は本番のランタイム (--native) だけ")
        from .circuit.ref1_sim import oscillator_grid, wide_digital
        from .circuit.ref3_sim import Ref3Model
        from .runtime.ref1_gpu import LATENCY
        from .runtime.ref3_rt import Ref3Split

        T = oscillator_grid(log=print)[0] if args.grid == "osc" else 1.0 / timing.fs
        model = Ref3Model(timing, T, log=print, digital=wide_digital() if args.wide else None)
        fsc = 1.0 / (8 * T)
        vt = model.gen.video_timing(fsc)
        pic = model.gen.picture_window(fsc)
        codes = model.gen.quantize(_make_input(args, timing.height, pic[1]))
        n = vt.samples_per_frame
        fs = 1.0 / T
        cfg = ReceiverConfig.for_timing(vt, width=args.out_width, picture=_display_window(args, model, fsc), **rx_kw)
        if args.light is not None:
            from .circuit.ref3_light import build_light3

            lm = build_light3(model, ds=args.light or 11, log=print)
            print(f"信号源: Ref-3 の軽い版 (モード L: 遅いモード {lm.base.ds} 個、FIR {lm.base.lf} サンプル、"
                  f"切った誤差の上限 {lm.base.bound:.1e} V、δV の FIR {lm.lv} サンプル・上限 {lm.bound:.1e} V)")  # fmt: skip
            _runtime_native(args, lm, fs, n, ChannelConfig(**ch_kw), cfg, timing.lines_per_frame % 2 == 1, t0, codes=codes)
            return
        sp = Ref3Split(model, n, codes, start=vt.frame_offset(0) + LATENCY, passes=args.passes or 2)
        print(f"信号源: Ref-3 (格子 {args.grid}、固定点 {sp.passes} 回、線形ブロック a・x の状態 {sp.sys_a.d}・{sp.sys_x.d}、"
              f"F 群 {len(sp.F)}、クランプの DAC の RC を畳んだ誤差 {sp.clamp_tail:.1e} V)")  # fmt: skip
        _runtime_native(args, sp, fs, n, ChannelConfig(**ch_kw), cfg, timing.lines_per_frame % 2 == 1, t0, codes=codes)
        return
    elif args.source == "fc85":
        if not args.native:
            raise SystemExit("fc85 は本番のランタイム (--native) だけ")
        from .circuit.fc85 import Fc85Config, Fc85Model
        from .circuit.ref1_sim import oscillator_grid
        from .runtime.fc85_rt import fc85_split
        from .timing import FSC_NTSC

        cfg85 = Fc85Config(dot_phase=args.dot_phase)
        T = oscillator_grid(log=print)[0] if args.grid == "osc" else 1.0 / (8 * FSC_NTSC)
        model = Fc85Model(T, cfg85, log=print)
        gen = model.gen
        fsc = 1.0 / (8 * T)
        codes = gen.quantize(_make_input(args, cfg85.height, gen.picture_window(fsc)[1]))
        n = gen.samples_per_frame
        fs = 1.0 / T
        if rx_kw["yc"] == "comb":
            raise SystemExit("fc85 は 1 ラインが 228 fsc で、くし形は使えない (--yc trap)")
        cfg = gen.receiver_config(fsc, width=args.out_width, **rx_kw)
        if args.light is not None:
            from .circuit.ref3_light import build_light3

            lm = build_light3(model, ds=args.light or 11, log=print)
            print(f"信号源: fc85 のタイミングの Ref-3 の軽い版 (モード L、dot_phase {cfg85.dot_phase}: 遅いモード {lm.base.ds} 個、"
                  f"FIR {lm.base.lf} サンプル、切った誤差の上限 {lm.base.bound:.1e} V、δV の FIR {lm.lv} サンプル・上限 {lm.bound:.1e} V)")  # fmt: skip
            _runtime_native(args, lm, fs, n, ChannelConfig(**ch_kw), cfg, False, t0, codes=codes)
            return
        sp = fc85_split(model, codes, passes=args.passes or 2)
        print(f"信号源: fc85 のタイミングの Ref-3 (dot_phase {cfg85.dot_phase}、格子 {args.grid}、固定点 {sp.passes} 回、"
              f"線形ブロック a・x の状態 {sp.sys_a.d}・{sp.sys_x.d}、エッジの相 {sp.edge_P}、F 群 {len(sp.F)}、"
              f"クランプの DAC の RC を畳んだ誤差 {sp.clamp_tail:.1e} V)")  # fmt: skip
        _runtime_native(args, sp, fs, n, ChannelConfig(**ch_kw), cfg, False, t0, codes=codes)
        return
    elif args.source == "ref2":
        if not args.native:
            raise SystemExit("Ref-2 は本番のランタイム (--native) だけ")
        from .circuit.digital_ps import palette_chart
        from .circuit.ref2_sim import Ref2Model
        from .runtime.ref2_rt import Ref2Split

        T = 1.0 / timing.fs
        model = Ref2Model(timing, T, log=print)
        gen = model.gen
        fsc = 1.0 / (8 * T)
        vt = gen.video_timing(fsc)
        pic = gen.picture_window(fsc)
        pix = palette_chart(gen) if args.pattern == "palette" and not args.image else gen.quantize(_make_input(args, timing.height, pic[1]))
        n = vt.samples_per_frame
        fs = 1.0 / T
        cfg = ReceiverConfig.for_timing(vt, width=args.out_width, picture=pic, **rx_kw)
        sp = Ref2Split(model, n, passes=args.passes or 2, pix=pix)
        print(f"信号源: Ref-2 (固定点 {sp.passes} 回、線形ブロック a・n の状態 {sp.sys_a.d}・{sp.sys_n.d}、F 群 {len(sp.F)})")
        _runtime_native(args, sp, fs, n, ChannelConfig(**ch_kw), cfg, timing.lines_per_frame % 2 == 1, t0, codes=pix)
        return
    else:
        img = _make_input(args, timing.height, IdealEncoder(timing).picture_width)
        n = timing.samples_per_frame
        print("L0 のフレームを用意中…")
        frames = list(l0_frames(timing, img, args.frames))
        source = np.stack(frames).astype(np.float32) if args.native else HostSource(frames, n)
        fs = timing.fs
        cfg = ReceiverConfig.for_timing(timing, width=args.out_width, **rx_kw)
        print("信号源: L0 (CPU で作って転送)")
    if args.native:
        _runtime_native(args, source, fs, n, ChannelConfig(**ch_kw), cfg, timing.lines_per_frame % 2 == 1, t0)
        return
    rt = ChainRuntime(source, fs, n, ChannelConfig(**ch_kw), cfg)
    print(f"準備 {time.perf_counter() - t0:.1f} s。{args.frames} フレームを回します (CUDA Graph: {'なし' if args.no_graph else 'あり'})")
    for i in range(args.frames):
        rt.step()
        if i == 0 and not args.no_graph:
            rt.capture()
    s = summarize(rt.timings)
    print("1 フレームあたり (中央値、最初の 2 フレームを除く):")
    print(f"  GPU 段 1 (信号源 + 伝送路 + 受像機の速いパス 1): {s['gpu1_ms']:.2f} ms")
    print(f"  CPU (Rust の遅いパス + 表):                      {s['cpu_ms']:.2f} ms")
    print(f"  GPU 段 2 (受像機の速いパス 2 + 表示):            {s['gpu2_ms']:.2f} ms")
    print(f"  計 (実時間):                                     {s['wall_ms']:.2f} ms")
    if rt.rx.late:
        print(f"  注意: 段 2 が遅いパスより先を読んだブロックが {rt.rx.late} 回 (lag を増やす)")
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    rgb = rt.rgb().clamp(0, 1).cpu().numpy()
    save_image(rgb[0::2], outdir / "display_even.png", scale=args.scale)
    if timing.lines_per_frame % 2:
        save_image(rgb, outdir / "display.png", scale=args.scale)
    print(f"出力: {outdir.resolve()}")


def _anim_box(codes: np.ndarray, i: int, top: int) -> np.ndarray:
    """画素のコードの上を横に動く白い四角 (フレーム i、1 フレーム 3 画素)。"""
    c = codes.copy()
    h, w = c.shape[:2]
    x = (3 * i) % (w - 32)
    c[h // 2 - 16 : h // 2 + 16, x : x + 32] = top
    return c


def _runtime_native(args, source, fs: float, n: int, channel, cfg, interlaced: bool, t0: float, codes=None) -> None:
    """本番のランタイム (Rust + wgpu、`native/runtime`) で鎖を回す。

    source は `Ref1Gpu` (device="cpu")、`Ref3Split`、軽い版の `LightModel` (最初の画素は codes)、`Ref2Split` (画素は codes のパレットの番号)、
    L0 のフレーム (frames, n) のどれか。
    """
    from .runtime.ref2_rt import Ref2Split

    from .runtime import native_rt
    from .runtime.export import export_chain

    outdir = Path(args.out)
    bundle = outdir / "bundle"
    host = isinstance(source, np.ndarray)
    light_rx = args.light_rx if args.light_rx is not None else args.light is not None
    d = export_chain(bundle, fs, n, channel=channel, receiver=cfg, ref1=None if host else source, reduce=args.reduce, ref1_codes=codes,
                     light_rx=light_rx, adjustable=args.adjustable)  # fmt: skip
    shape = (d["rx"]["H2"], d["rx"]["W"])
    if light_rx:
        print("受像機: 軽い版 (段 2 を 4fsc、receiver/light.py)")
    print(f"バンドル {bundle.resolve()} (準備 {time.perf_counter() - t0:.1f} s)")
    if "ref1" in d and args.reduce:
        dm = d["ref1"]["dims"]
        lin = "、".join(f"{nm} {v['d_full']} → {v['d']}" for nm, v in dm.items() if nm != "mod")
        m = dm["mod"]
        print(f"モード C (誤差の上限 {args.reduce:g} V): 状態 {lin}、変調器の表の項 {m['terms_full']} → {m['terms']} "
              f"(うち 16 ビット {m['q16']}、1 セル vec4 {m['nv_full']} → {m['nv']} 個、上限 {m['bound']:.1e} V)")
    # カーネルごとの時間 (同期で回し、最後のフレームを測る)
    _, info, _, _ = native_rt.chain_run(bundle, min(args.frames, 8), shape, source[:8] if host else None, backend=args.backend)
    g1, g2 = sum(info["g1"]["us"]), sum(info["g2"]["us"])
    print(f"GPU: {info['gpu']}")
    print(f"  G1 (信号源 + 伝送路 + 受像機の段 1): {g1 / 1e3:.2f} ms ({len(info['g1']['us'])} 起動)")
    print(f"  G2 (受像機の段 2 + 表示):            {g2 / 1e3:.2f} ms ({len(info['g2']['us'])} 起動)")
    w = dict(zip(info["wall_labels"], info["wall_us"]))
    print(f"同期 (step) の 1 フレーム: 計 {w['total'] / 1e3:.2f} ms (CPU: 記録 {(w['encode1'] + w['encode2']) / 1e3:.2f} ms、"
          f"遅いパス {w['slowpath'] / 1e3:.2f} ms、表 {w['tables'] / 1e3:.2f} ms)")  # fmt: skip
    # パイプライン (エミュレータの使い方): [エミュレータの 1 フレーム] → 画素を渡す → submit → 表示を読む (前のフレーム)。
    # 深さ 2 は表示を submit の前に読む (compositesim_rt.h)。CPU が止まる時間を測る (1 フレームの GPU の仕事は鎖の中の
    # 作業のスレッドが回す。出力の配列は使い回す)
    nc = native_rt.NativeChain(bundle, backend=args.backend)
    nc.set_depth(args.depth)
    for kv in args.set or []:  # 実行中のパラメータ (上のカーネルごとの時間はバンドルの値のまま)
        nm, v = kv.split("=", 1)
        nc.set_param(nm.strip(), float(v))
    if args.set:
        print("パラメータ: " + "、".join(f"{nm} {v[2]:g} [{v[0]:g}, {v[1]:g}]" for nm, v in nc.params().items()))
    rows = (0, 1) if interlaced else (0, 2)  # 240p はフィールドの行だけ読む
    pix, fmt = None, None
    if isinstance(source, Ref2Split):
        base = np.asarray(codes, dtype=np.uint8)
        pix = [_anim_box(base, i, 60) if args.anim else base for i in range(args.frames)]  # 60: 輝度 3 の灰色 (白)
    elif not host:
        bits = nc.pixel_size()[2]
        codes0 = codes if codes is not None else source.digital.codes.cpu().numpy()
        frames = [_anim_box(codes0, i, (1 << bits) - 1) if args.anim else codes0 for i in range(args.frames)]
        # DAC のコード: 3 色で 16 ビットまでなら u16 (CODE16)、広い DAC は u32 (CODE32)
        dt, fmt = (np.uint16, None) if 3 * bits <= 16 else (np.uint32, nc.PIX_CODE32)
        pix = [(c[..., 0].astype(np.int64) | (c[..., 1].astype(np.int64) << bits) | (c[..., 2].astype(np.int64) << 2 * bits)).astype(dt)
               for c in frames]  # fmt: skip
    tm, parts, gif = [], [], []
    keys = ("encode1_us", "wait1_us", "slow_us", "tables_us", "encode2_us", "wait_worker_us")
    out = nc.rgba(*rows)
    for i in range(args.frames):
        time.sleep(args.emu_ms / 1e3)
        ta = time.perf_counter()
        if args.depth >= 2:
            img = nc.rgba(*rows, out=out)
        tb = time.perf_counter()
        if pix is not None:
            nc.set_pixels(pix[i], fmt)
        tc = time.perf_counter()
        nc.submit(source[i] if host else None)
        td = time.perf_counter()
        if args.depth < 2:
            img = nc.rgba(*rows, out=out)
        te = time.perf_counter()
        tm.append([tb - ta + te - td, tc - tb, td - tc, te - ta])
        if args.anim:
            gif.append(img[..., :3].copy())
        inf = nc.info()
        parts.append([inf[k] for k in keys])
    nc.flush()
    if args.anim:
        gif.append(nc.rgba(*rows)[..., :3].copy())
    inf = nc.info()
    t = np.median(tm[2:] or tm, axis=0) * 1e3
    pm = np.median(parts[2:] or parts, axis=0) / 1e3
    where = "作業のスレッド、呼び出し側は待たない" if inf["worker"] else "submit の中 (CSRT_WORKER=0)"
    print(f"パイプライン (深さ {args.depth}、エミュレータの時間 {args.emu_ms:.0f} ms をはさむ) の 1 フレームで CPU が止まる時間: "
          f"{t[3]:.2f} ms (中央値)")  # fmt: skip
    print(f"  表示の読み出し {t[0]:.2f} ms ({args.depth} つ前のフレーム)、画素を渡す {t[1]:.2f} ms、submit {t[2]:.2f} ms "
          f"(前のフレームの仕事を待った時間 {pm[5]:.2f} ms)")  # fmt: skip
    print(f"  1 フレームの GPU の仕事 ({where}): 画素と段 1 の記録・送信 {pm[0]:.2f} ms、段 1 の完了の待ち {pm[1]:.2f} ms、"
          f"遅いパス {pm[2]:.2f} ms、表 {pm[3]:.2f} ms、段 2 の記録・送信 {pm[4]:.2f} ms")  # fmt: skip
    if inf["late"]:
        print(f"  注意: 段 2 が遅いパスより先を読んだブロックが {inf['late']} 回 (lag を増やす)")
    if inf["oor_mod_total"] or inf["oor_out_total"]:
        print(f"  注意: 生成側の表の範囲を外れたサンプル (端の値で打ち切り) が、変調器 {inf['oor_mod_total']}、"
              f"出力段 {inf['oor_out_total']} ({args.frames} フレームの合計。表の範囲を広げる)")  # fmt: skip
    outdir.mkdir(parents=True, exist_ok=True)
    if gif:
        from PIL import Image

        ims = [Image.fromarray(g) for g in gif[1:]]
        ims[0].save(outdir / "anim.gif", save_all=True, append_images=ims[1:], duration=1000 / 60, loop=0)
    rgb = nc.rgba()[..., :3].astype(np.float64) / 255.0
    nc.close()
    save_image(rgb[0::2], outdir / "display_even.png", scale=args.scale)
    if interlaced:
        save_image(rgb, outdir / "display.png", scale=args.scale)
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

    osc = sub.add_parser("osc", help="主発振器 (水晶のピアス発振) の周期定常解と位相感度")
    osc.add_argument("--m", type=int, default=128, help="1 周期のステップ数")
    osc.set_defaults(func=cmd_osc)

    for name, help_, pre in (("ref1", "Ref-1 (ゲーム機風の生成回路)", 40), ("ref3", "Ref-3 (エンコーダ IC 型の生成回路)", 16),
                             ("fc85", "fc85 のタイミング (6fsc の主クロック、228 fsc/ライン) の Ref-3", 16)):  # fmt: skip
        # Ref-3 の ngspice の区間はフロントポーチから (結合コンデンサが最初の画素の電圧で始まらないように)
        r1 = sub.add_parser(name, help=f"{help_}を計算し、L0 (1 フレーム) または ngspice (短区間) と比べる")
        r1.add_argument("--pattern", default="bars75", help="bars75 | bars100 | ramp | multiburst | smooth")
        r1.add_argument("--image", help="入力画像のパス")
        r1.add_argument("--timing", default="240p", choices=sorted(TIMINGS))
        r1.add_argument("--width", type=int, default=256, help="画像の横画素数 (256 画素)")
        r1.add_argument("--grid", default="osc", choices=["osc", "nominal"], help="格子の間隔: 主発振器の周期定常解 / 規格の値")
        r1.add_argument("--yc", default="comb", choices=["notch", "comb"])
        r1.add_argument("--frame", type=int, default=0)
        r1.add_argument("--spice", type=int, metavar="LINE", help="ライン LINE の近くの短区間を ngspice (回路全体) と比べる")
        r1.add_argument("--samples", type=int, default=1900, help="ngspice と比べるサンプル数")
        r1.add_argument("--pre", type=int, default=pre, help="ラインの先頭より前から始めるサンプル数")
        r1.add_argument("--skip", type=int, default=40, help="最初に比べないサンプル数 (変調器の立ち上がり)")
        r1.add_argument("--div", type=int, default=64, help="ngspice の最大刻み = T / div")
        r1.add_argument("--calibrate", action="store_true", help="加算器の利得の調整値 (trim) を求めて表示する")
        r1.add_argument("--scale", type=int, default=2)
        r1.add_argument("--out", default=f"out/{name}")
        if name == "fc85":
            r1.add_argument("--dot-phase", type=int, default=0, help="ドット 0 の主クロック K (副搬送波の立ち上がりが 0、0〜11、K と K + 6 は同じ)")
        r1.set_defaults(func=cmd_ref1, circuit=name)

    r2 = sub.add_parser("ref2", help="Ref-2 (デジタル位相選択型の生成回路) を計算し、L0 (1 フレーム) または ngspice (短区間) と比べる")
    r2.add_argument("--pattern", default="palette", help="palette (パレットの全色) | bars75 | bars100 | ramp | multiburst | smooth (パレットの最も近い色にする)")
    r2.add_argument("--image", help="入力画像のパス (パレットの最も近い色にする)")
    r2.add_argument("--timing", default="240p", choices=sorted(TIMINGS))
    r2.add_argument("--width", type=int, default=256, help="画像の横画素数 (Ref-2 は 256 画素)")
    r2.add_argument("--yc", default="comb", choices=["notch", "comb"])
    r2.add_argument("--spice", type=int, metavar="LINE", help="ライン LINE の近くの短区間を ngspice (回路全体) と比べる")
    r2.add_argument("--samples", type=int, default=1900, help="ngspice と比べるサンプル数")
    r2.add_argument("--pre", type=int, default=40, help="ラインの先頭より前から始めるサンプル数")
    r2.add_argument("--skip", type=int, default=20, help="最初に比べないサンプル数")
    r2.add_argument("--div", type=int, default=64, help="ngspice の最大刻み = T / div")
    r2.add_argument("--calibrate", action="store_true", help="利得の調整値 (trim) を求めて表示する")
    r2.add_argument("--scale", type=int, default=2)
    r2.add_argument("--out", default="out/ref2")
    r2.set_defaults(func=cmd_ref2)

    rc = sub.add_parser("receive", help="信号源 → 伝送路 → 受像機 (同期・クランプ・色) を流し、表示を画像に出す")
    rc.add_argument("--source", default="l0", choices=["l0", "ref1"])
    rc.add_argument("--pattern", default="bars75", help="bars75 | bars100 | ramp | multiburst | smooth")
    rc.add_argument("--image", help="入力画像のパス")
    rc.add_argument("--timing", default="240p", choices=sorted(TIMINGS))
    rc.add_argument("--width", type=int, default=256, help="入力画像の横画素数")
    rc.add_argument("--out-width", type=int, default=640, help="表示の横画素数")
    rc.add_argument("--frames", type=int, default=4)
    rc.add_argument("--frame", type=int, default=0, help="最初のフレーム番号 (L0)")
    rc.add_argument("--grid", default="osc", choices=["osc", "nominal"], help="Ref-1 の格子")
    rc.add_argument("--yc", default="trap", choices=["trap", "comb"])
    rc.add_argument("--ch", action="append", metavar="KEY=VALUE",
                    help="伝送路の設定 (ChannelConfig)。例: --ch length=150 --ch r_load=1e4 --ch noise_rms=0.01")  # fmt: skip
    rc.add_argument("--rx", action="append", metavar="KEY=VALUE",
                    help="受像機の設定 (ReceiverConfig)。例: --rx h_hold=0.05 --rx v_free=65 --rx clamp=false")  # fmt: skip
    rc.add_argument("--switch", type=int, metavar="SKIP", help="L0 の信号源を途中で切り替える (次の信号源の先頭 SKIP サンプルを捨てる)")
    rc.add_argument("--switch-after", type=int, default=2, help="切り替えまでのフレーム数")
    rc.add_argument("--scale", type=int, default=1)
    rc.add_argument("--out", default="out/receive")
    rc.set_defaults(func=cmd_receive)

    ru = sub.add_parser("runtime", help="実時間ランタイム (GPU + Rust の遅いパス) で回し、1 フレームあたりの時間を測る")
    ru.add_argument("--source", default="ref1", choices=["ref1", "ref2", "ref3", "fc85", "l0"],
                    help="ref2・ref3・fc85 は本番のランタイム (--native) だけ")  # fmt: skip
    ru.add_argument("--dot-phase", type=int, default=0, help="fc85: ドット 0 の主クロック K (0〜11、K と K + 6 は同じ)")
    ru.add_argument("--pattern", default="bars75", help="bars75 | bars100 | ramp | multiburst | smooth | palette (ref2: パレットの全色)")
    ru.add_argument("--image", help="入力画像のパス")
    ru.add_argument("--timing", default="240p", choices=sorted(TIMINGS))
    ru.add_argument("--width", type=int, default=256, help="入力画像の横画素数")
    ru.add_argument("--out-width", type=int, default=640, help="表示の横画素数")
    ru.add_argument("--frames", type=int, default=30)
    ru.add_argument("--grid", default="osc", choices=["osc", "nominal"], help="Ref-1・Ref-3 の格子")
    ru.add_argument("--passes", type=int, default=2, help="出力段の固定点の回数 (Ref-1 は 0 = 誤差の予算で自動選択)")
    ru.add_argument("--budget", type=float, default=1e-5, help="--passes 0 のときの誤差の予算 (出力の振れ幅比)")
    ru.add_argument("--yc", default="trap", choices=["trap", "comb"])
    ru.add_argument("--ch", action="append", metavar="KEY=VALUE", help="伝送路の設定 (ChannelConfig)")
    ru.add_argument("--rx", action="append", metavar="KEY=VALUE", help="受像機の設定 (ReceiverConfig)")
    ru.add_argument("--no-graph", action="store_true", help="CUDA Graph を使わない")
    ru.add_argument("--native", action="store_true", help="本番のランタイム (Rust + wgpu、native/runtime) で回す")
    ru.add_argument("--backend", default="", help="--native の GPU の API (vulkan | dx12 | 空なら既定)")
    ru.add_argument("--emu-ms", type=float, default=8.0, help="--native のパイプラインの計測で、エミュレータが 1 フレームに使う時間 (ms)")
    ru.add_argument("--depth", type=int, default=1, choices=(1, 2),
                    help="--native のパイプラインの深さ (2: 表示が 1 フレーム遅れる代わりに、作業が 1 フレーム遅れても止まらない)")  # fmt: skip
    ru.add_argument("--reduce", type=float, nargs="?", const=1e-7, default=None, metavar="TOL",
                    help="--native の Ref-1 の線形ブロックを平衡化で縮め、変調器の表の弱い項を落とす (モード C、誤差の上限 TOL [V]、既定 1e-7)")
    ru.add_argument("--light", type=int, nargs="?", const=0, default=None, metavar="DS",
                    help="--native の Ref-1・Ref-3 を軽い版にする (モード L: 灰色の絵のまわりで線形化、遅いモード DS 個、"
                         "既定は Ref-1 で 10 (--wide は 11)、Ref-3 で 11)")  # fmt: skip
    ru.add_argument("--light-rx", action=argparse.BooleanOptionalAction, default=None,
                    help="--native の受像機を軽い版にする (段 2 を 4fsc。既定は --light のときだけ)")
    ru.add_argument("--wide", action="store_true",
                    help="Ref-1・Ref-3 の DAC を広くする (横 768 ドット・各色 8 ビット。任意の映像向け、PLAN §13)")  # fmt: skip
    ru.add_argument("--align-picture", action="store_true",
                    help="Ref-1・Ref-3 の受像機の表示の窓を、生成回路の輝度の遅れ (同期に対する群遅延) だけ右にずらす "
                         "(テレビの水平位置をこの本体に合わせる。既定は標準の信号で合わせた位置で、絵が 0.34 µs 右に寄る)")  # fmt: skip
    ru.add_argument("--adjustable", action="store_true",
                    help="--native の伝送路を実行中に変えられる形でバンドルに書く (雑音・ハム・クロストーク・ケーブル。"
                         "受像機のパラメータはいつも変えられる。PLAN §13)")  # fmt: skip
    ru.add_argument("--set", action="append", metavar="NAME=VALUE",
                    help="--native で最初のフレームの前に実行中のパラメータを変える (例 rx.hue_deg=10、ch.length=30)")
    ru.add_argument("--anim", action="store_true", help="--native の Ref-1 で、動く四角の画素を毎フレーム渡す (anim.gif を出す)")
    ru.add_argument("--scale", type=int, default=1)
    ru.add_argument("--out", default="out/runtime")
    ru.set_defaults(func=cmd_runtime)
    args = ap.parse_args()
    if not sys.stdout.isatty():  # パイプ / リダイレクト時は UTF-8 で出す
        sys.stdout.reconfigure(encoding="utf-8")
    args.func(args)


if __name__ == "__main__":
    main()
