"""軽い受像機 (`receiver.light.LightReceiver`、段 2 を 4fsc) と、2 サンプルを 1 行にまとめた系 (`lti.lift2`)。"""

import numpy as np
import pytest

from compositesim.receiver import Receiver, ReceiverConfig
from compositesim.receiver.filters import COMP_LATENCY, foh_compensator
from compositesim.receiver.light import LightReceiver
from compositesim.runtime.lti import fold_fir, foh_system, lift2, stack
from compositesim.timing import ntsc_240p


def _run(sys, sig, n):
    """TapSystem を逐次に回す。sig (信号, H + n) は先頭 H 列が履歴。"""
    H = max(lag for _, lag in sys.taps)
    x = np.zeros(sys.d)
    ys = []
    for k in range(n):
        v = np.array([sig[s, H + k - lag] for s, lag in sys.taps])
        ys.append(sys.C @ x + sys.D @ v)
        x = sys.A @ x + sys.B @ v
    return np.array(ys)


@pytest.mark.parametrize("outs", [[(0, 0), (1, 0)], [(0, 1), (1, 0), (1, 1)]])
def test_lift2_matches_original(outs):
    """2 サンプルの行にまとめた系は、元の系の各相の出力と丸め誤差で一致する (受像機の段 2 の r2)。"""
    rx = Receiver(ntsc_240p().fs, ReceiverConfig())
    dl = np.zeros(COMP_LATENCY + 1)
    dl[-1] = 1.0
    s2 = fold_fir(stack([foh_system(rx.f_luma.model, 0, 1), foh_system(rx.f_chroma2.model, 0, 1)]),
                  {0: (0, foh_compensator()), 1: (0, dl)})  # fmt: skip
    a = np.random.default_rng(0).standard_normal(464)
    N = 400
    y = _run(s2, a[None, 64 - max(lag for _, lag in s2.taps) :], N)
    lt = lift2(s2, outs)
    HL = max(lag for _, lag in lt.taps)
    yl = _run(lt, a[64 - 2 * HL :].reshape(-1, 2).T, N // 2)
    for q, (o, e) in enumerate(outs):
        np.testing.assert_allclose(yl[:, q], y[e::2, o], atol=1e-12)


def _bars(frames=3):
    from compositesim.encoder_ideal import IdealEncoder
    from compositesim.patterns import color_bars

    tm = ntsc_240p()
    enc = IdealEncoder(tm)
    img = color_bars(640, tm.height)
    return tm, [enc.encode(img, frame_index=f) for f in range(frames)]


@pytest.mark.parametrize("yc", ["trap", "comb"])
def test_light_receiver_close_to_full(yc):
    """表示は元の受像機に近い。トラップでは輝度の帯域が 4fsc のナイキストより下なので輝度はほぼ同じ (半サンプルの補間の誤差)。
    くし形では、くし形が輝度を打ち消せない 240p で色の BPF の裾から入る 7.2 MHz より上の分だけ違う。U・V は検波の 2fsc の分。
    """
    tm, xs = _bars()
    cfg = ReceiverConfig.for_timing(tm, width=640, yc=yc)
    a, b = Receiver(tm.fs, cfg), LightReceiver(tm.fs, cfg)
    fa = [f for x in xs for f in a.feed(x)]
    fb = [f for x in xs for f in b.feed(x)]
    assert len(fa) == len(fb) >= 2
    errs = []
    for p, q in zip(fa[1:], fb[1:]):  # 最初のフィールドは段 2 の立ち上がりを含む
        assert np.array_equal(p.rows, q.rows)
        errs.append((q.yuv - p.yuv).reshape(3, -1))
    e = np.concatenate(errs, axis=1)
    mx = np.abs(e).max(axis=1)
    rms = np.sqrt((e**2).mean(axis=1))
    assert mx[1] < 0.3 and mx[2] < 0.3, mx
    if yc == "trap":
        assert mx[0] < 0.02, mx
    else:
        assert rms[0] < 0.5 and mx[0] < 5.0, (rms, mx)
