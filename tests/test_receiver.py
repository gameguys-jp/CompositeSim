"""受像機 (Phase 5) の基本の検証: フィルタの離散化、ストリーム処理、カラーバーの往復、色相の静的な誤差。"""

import numpy as np
import pytest

from compositesim.circuit.discretize import ModalSystem
from compositesim.circuit.library import chroma_bpf, luma_trap, rx_demod_lpf, rx_input, y_delay_line
from compositesim.circuit.mna import compile_circuit
from compositesim.encoder_ideal import IdealEncoder
from compositesim.measure import bar_targets
from compositesim.patterns import color_bars
from compositesim.receiver import Receiver, ReceiverConfig
from compositesim.receiver.filters import COMP_LATENCY, Fir, FohFilter, FracDelay, foh_compensator
from compositesim.timing import FSC_NTSC, ntsc_240p, ntsc_480i

FS = 8 * FSC_NTSC
W = 256


@pytest.mark.parametrize("ckt", [y_delay_line(5e-7, 9), chroma_bpf(), luma_trap(), rx_input(), rx_demod_lpf()],
                         ids=["delay_line", "bpf", "trap", "input", "demod_lpf"])  # fmt: skip
def test_foh_filter_is_exact_for_piecewise_linear_input(ckt):
    """実係数の 2 次の IIR に組み直した FOH の離散化が、区分線形入力の厳密解 (`eval_pwl`) と一致する。"""
    ss = compile_circuit(ckt)
    rng = np.random.default_rng(0)
    u = np.cumsum(rng.standard_normal(8000)) * 0.01
    f = FohFilter(ss, 1 / FS)
    y = np.concatenate([f.process(u[:3000]), f.process(u[3000:])])
    ms = ModalSystem.from_state_space(ss)
    t = np.arange(len(u)) / FS
    y_ex = ms.eval_pwl(np.r_[-1 / FS, t], np.r_[0.0, u][None, :], t)[0]
    assert np.abs(y - y_ex).max() < 1e-12 * max(1.0, np.ptp(y_ex))


def test_compensated_foh_matches_continuous_response():
    """補償の FIR (7 タップ) + FOH で、帯域の狭い信号に対する連続時間の応答に 0.25 fs まで合う。"""
    ss = compile_circuit(chroma_bpf())
    ms = ModalSystem.from_state_space(ss)
    n = 6000
    k = np.arange(n)
    for f in (0.5e6, FSC_NTSC, 6e6):
        x = np.sin(2 * np.pi * f * k / FS)
        y = FohFilter(ss, 1 / FS).process(Fir(foh_compensator()).process(x), np.r_[np.zeros(COMP_LATENCY), x[:-COMP_LATENCY]])
        h = ms.freq_response(np.array([f]))[0, 0, 0]
        y_ex = np.abs(h) * np.sin(2 * np.pi * f * (k - COMP_LATENCY) / FS + np.angle(h))
        # 残る差は FOH の像 (fs − f 付近) がフィルタを漏れる分
        assert np.abs(y - y_ex)[3000:].max() < 1e-3


def test_frac_delay():
    d = 1820.37
    fd = FracDelay(d)
    k = np.arange(8000)
    x = np.sin(2 * np.pi * 0.11 * k) + 0.5 * np.cos(2 * np.pi * 0.023 * k)
    y = fd.process(x)
    ex = np.sin(2 * np.pi * 0.11 * (k - d)) + 0.5 * np.cos(2 * np.pi * 0.023 * (k - d))
    assert np.abs(y - ex)[2000:].max() < 2e-4


def _bars(fl, height):
    Y, U, V = (np.nanmean(fl.plane(i, height)[height // 4 : 3 * height // 4], axis=0) for i in range(3))
    edges = np.linspace(0, W, 9)
    out = []
    for b, tg in enumerate(bar_targets(0.75)):
        c0, c1 = int(edges[b] + 0.35 * W / 8), int(edges[b] + 0.65 * W / 8)
        y, u, v = Y[c0:c1].mean(), U[c0:c1].mean(), V[c0:c1].mean()
        out.append((tg, y, np.hypot(u, v), np.degrees(np.arctan2(v, u))))
    return out


def _check_bars(fl, height, y_tol=0.15, amp_tol=0.003, ang_tol=0.1):
    for tg, y, amp, ang in _bars(fl, height):
        assert y == pytest.approx(tg.y, abs=y_tol)
        if tg.amplitude > 1:
            assert amp / tg.amplitude == pytest.approx(1.0, abs=amp_tol)
            assert (ang - tg.angle_deg + 180) % 360 - 180 == pytest.approx(0.0, abs=ang_tol)


@pytest.fixture(scope="module")
def bars_240p():
    tm = ntsc_240p()
    enc = IdealEncoder(tm)
    img = color_bars(W, tm.height)
    return tm, [enc.encode(img, frame_index=f) for f in range(3)]


@pytest.mark.parametrize("yc", ["trap", "comb"])
def test_color_bars_240p(bars_240p, yc):
    tm, xs = bars_240p
    rx = Receiver(tm.fs, ReceiverConfig.for_timing(tm, width=W, yc=yc))
    fields = []
    for x in xs:
        fields += rx.feed(x)
    # 3 フレーム目のフィールドは、次の帰線が来るまで出ない (最初のフィールドは電源投入時の自走)
    assert [f.synced for f in fields] == [False, True]
    fl = fields[-1]
    assert list(fl.rows) == list(range(0, 2 * tm.height, 2))  # 240p は偶数の行 (半ライン単位) にそろう
    _check_bars(fl, tm.height)
    # 同期がとれた後: H の位相誤差 0、周期 = 名目、バーストは 20 IRE で色 ON
    ln = fl.lines[len(fl.lines) // 2]
    assert abs(ln.afc_error) < 1e-3 and ln.period == pytest.approx(tm.samples_per_line, abs=1e-3)
    # ロックの検出は平滑化してあり、垂直帰線 (バーストなし) で少し下がって戻る途中
    assert ln.chroma.color_on and ln.chroma.lock == pytest.approx(1.0, abs=0.05)
    assert ln.chroma.burst_amp == pytest.approx(20.0 * rx.burst_gain, rel=1e-3) and ln.chroma.gain == pytest.approx(1.0, abs=1e-3)


def test_comb_cancels_chroma_in_flat_colors(bars_240p):
    """くし形: 平坦な色の帯の中で、輝度に副搬送波が残らない (輝度の遅延線を fsc の位相で色の BPF に合わせてある)。

    遅延線を群遅延で合わせると、fsc で位相が 14° ずれて色の 24 % が残り、ラインごとに反転する模様になる (± 数 IRE)。
    """
    tm, xs = bars_240p
    rx = Receiver(tm.fs, ReceiverConfig.for_timing(tm, width=W, yc="comb"))
    f_sc = rx.config.f_sc
    assert abs(rx.f_luma.gain(f_sc) / rx.f_chroma2.gain(f_sc) - rx.comb_gain) < 1e-9
    fields = [f for x in xs for f in rx.feed(x)]
    Y = fields[-1].plane(0, tm.height)[tm.height // 4 : 3 * tm.height // 4]
    edges = np.linspace(0, W, 9)
    for b in range(8):
        blk = Y[:, int(edges[b] + 0.3 * W / 8) : int(edges[b] + 0.7 * W / 8)]
        alt = 0.5 * (blk[0::2] - blk[1::2])  # ラインごとに反転する成分 (トラップ分離では片振幅 1〜4 IRE)
        assert np.abs(alt).max() < 0.1, (b, np.abs(alt).max())  # IRE


def test_streaming_is_independent_of_chunking(bars_240p):
    """入力の区切り方によらず同じ表示になる (遅いパスの順序と、速いパスのストリーム処理が正しい)。"""
    tm, xs = bars_240p
    x = np.concatenate(xs[:2])
    outs = []
    for cuts in ([len(xs[0])], [12345, 200000, 400001, 700000]):
        rx = Receiver(tm.fs, ReceiverConfig.for_timing(tm, width=W))
        fields = []
        for a, b in zip([0, *cuts], [*cuts, len(x)]):
            fields += rx.feed(x[a:b])
        fields += rx.flush()
        outs.append(fields)
    assert len(outs[0]) == len(outs[1])
    for f0, f1 in zip(*outs):
        assert np.array_equal(f0.rows, f1.rows)
        assert np.abs(f0.yuv - f1.yuv).max() < 1e-9


def test_interlaced_rows_480i():
    tm = ntsc_480i()
    enc = IdealEncoder(tm)
    img = color_bars(W, tm.height)
    cfg = ReceiverConfig.for_timing(tm, width=W)
    assert cfg.height == tm.height // 2
    rx = Receiver(tm.fs, cfg)
    fields = []
    for f in range(2):
        fields += rx.feed(enc.encode(img, frame_index=f))
    synced = [f for f in fields if f.synced]
    assert len(synced) >= 2
    # 第 1 フィールドは偶数行、第 2 フィールドは奇数行 (半ライン単位の格子)
    parities = [int(f.rows[0]) % 2 for f in synced]
    assert parities[:2] in ([1, 0], [0, 1]) and all(len(f.rows) == cfg.height for f in synced)
    assert all(np.all(np.diff(f.rows) == 2) for f in synced)
    _check_bars(synced[-1], cfg.height)


@pytest.mark.parametrize("ppm", [50.0, -50.0])
def test_static_hue_error_of_burst_pll(bars_240p, ppm):
    """VCXO の自走周波数のずれ δ による色相のずれ。ラインごとの (キック α + 1 次の遅れ進み) のループで、
    バーストでの位相誤差は ε = δ / (K_dc + α f_H / 2π)。キックの後は ε(1 − α) から始まり、次のバーストまでに ε へ戻る。
    """
    tm, xs = bars_240p
    cfg = ReceiverConfig.for_timing(tm, width=W, xtal_ppm=ppm)
    rx = Receiver(tm.fs, cfg)
    fields = []
    for x in xs:
        fields += rx.feed(x)
    f_h = tm.fs / tm.samples_per_line
    alpha = rx.pll.alpha
    eps = np.degrees(cfg.f_sc * ppm * 1e-6 / (cfg.apc_kdc + alpha * f_h / (2 * np.pi)))
    # バーのラインの中での時刻 (バーストのゲートの終わりからの割合)
    edges = np.linspace(0, W, 9)
    for b, (tg, y, amp, ang) in enumerate(_bars(fields[-1], tm.height)):
        if tg.amplitude < 1:
            continue
        col = 0.5 * (edges[b] + edges[b + 1]) / W
        t_bar = cfg.h_start + col * cfg.h_width
        frac = (t_bar - cfg.burst_gate[1]) / (tm.samples_per_line / tm.fs)
        expect = -eps * (1 - alpha + alpha * frac)
        assert (ang - tg.angle_deg + 180) % 360 - 180 == pytest.approx(expect, abs=0.15)
