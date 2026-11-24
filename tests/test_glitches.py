"""PLAN §5 の主なグリッチの再現 (生成 → 伝送路 → 受像機)。各現象を物理の予測と定量的に比べる。

1 件あたり 1〜3 フィールド (240p、横 256 画素) を流す。
"""

import numpy as np
import pytest

from compositesim.channel import ChannelConfig
from compositesim.encoder_ideal import IdealEncoder, picture_window
from compositesim.patterns import color_bars, multiburst
from compositesim.receiver import ReceiverConfig
from compositesim.scenario import l0_frames, run_chain, switch_source
from compositesim.timing import VOLTS_PER_IRE, ntsc_240p, ntsc_480i

TM = ntsc_240p()
H = TM.height
W = 256
COL = 52.6e-6  # 表示の幅 (秒)


def run(img, n=3, channel=None, timing=TM, width=W, **kw):
    return run_chain(l0_frames(timing, img, n), timing.fs, channel, ReceiverConfig.for_timing(timing, width=width, **kw))


def profile(fl, which=0, rows=slice(60, 180), height=H):
    """表示の中ほどの行で平均した横方向の分布 (IRE)。"""
    return np.nanmean(fl.plane(which, height)[rows], axis=0)


def black(width=W):
    return np.zeros((H, width, 3))


@pytest.fixture(scope="module")
def bars():
    return color_bars(W, H)


# ---------------------------------------------------------------- 伝送路


def test_ghost_from_cable_mismatch():
    """両端が整合していないケーブル: 往復の遅延 2τ ごとに、反射係数の積 Γs·ΓL の像が出る。"""
    w = 512
    img = black(w)
    img[:, 200:300] = 1.0
    out = {}
    for name, cc in (("matched", ChannelConfig(length=150.0)),
                     ("mismatch", ChannelConfig(length=150.0, r_source=37.5, r_load=150.0))):  # fmt: skip
        p = profile(run(img, 3, cc, width=w).fields[-1])
        n2 = 2 * cc.delay / (COL / w)  # 往復の遅延 (画素)
        mid = p[230:270].mean()
        ghost = p[305 : int(300 + n2) - 2].mean()  # 白の棒の終わりから 2τ の間
        out[name] = (mid, ghost / mid, cc)
    assert abs(out["matched"][1]) < 0.01
    mid, ratio, cc = out["mismatch"]
    r = cc.gamma_source * cc.gamma_load  # −1/9
    assert ratio == pytest.approx(r, abs=0.006)
    # 棒の中の明るさ = 直流の利得 / (1 − r) の和 (反射が重なる)
    g = (1 + cc.gamma_load) * 2 * cc.z0 / (cc.r_source + cc.z0)
    assert mid == pytest.approx(100 * g / (1 - r), rel=0.01)


def test_hum_bars_and_clamp():
    """電源のハム: クランプがなければ映像にそのまま乗る。キード・クランプはライン単位で引き戻し、残りは 1 ライン分の変化の程度。
    縞はフィールドごとに 2π f_hum T_field だけ動く (60 Hz ではほぼ止まり、50 Hz では流れる)。
    """
    gray = np.full((H, W, 3), 0.5)
    hum_v = 0.03
    rows = np.arange(H)

    def fit(fl, hz, ref=None):
        p = np.nanmean(fl.plane(0, H)[:, 20:-20], axis=1)
        if ref is not None:
            p = p - ref
        ok = ~np.isnan(p)
        fr = hz * TM.line_period
        A = np.c_[np.sin(2 * np.pi * fr * rows[ok]), np.cos(2 * np.pi * fr * rows[ok]), np.ones(ok.sum())]
        c, *_ = np.linalg.lstsq(A, p[ok], rcond=None)
        return np.hypot(c[0], c[1]), np.arctan2(c[1], c[0]), p

    T_field = TM.lines_per_frame * TM.line_period
    for hz in (60.0, 50.0):
        res = {}
        for clamp in (False, True):
            ref = run(gray, 4, clamp=clamp).fields
            r = run(gray, 4, ChannelConfig(hum_v=hum_v, hum_freq=hz), clamp=clamp).fields
            amps, phs = [], []
            for f0, f1 in zip(ref[1:4], r[1:4]):
                a, ph, _ = fit(f1, hz, np.nanmean(f0.plane(0, H)[:, 20:-20], axis=1))
                amps.append(a)
                phs.append(ph)
            res[clamp] = (np.mean(amps), np.degrees(np.angle(np.exp(1j * np.diff(phs)))))
        a_off, dph = res[False]
        assert a_off == pytest.approx(hum_v / VOLTS_PER_IRE, rel=0.03)  # 結合の時定数 0.1 s は 60 Hz を通す
        theory = np.degrees(np.angle(np.exp(2j * np.pi * hz * T_field)))
        assert np.allclose(dph, theory, atol=1.0)
        # クランプ: 1 ラインでのハムの変化 s = A·2π f T_H、利得 g の追従の遅れ s(1 − g)/g + s/2 程度まで抑える
        a_on = res[True][0]
        s = hum_v / VOLTS_PER_IRE * 2 * np.pi * hz * TM.line_period
        assert a_on < 0.1 * a_off
        assert a_on == pytest.approx(s * (0.7 / 0.3 + 0.5), rel=0.35)


def test_jailbars_from_supply_crosstalk():
    """ドットクロック (ラインに同期) の電源の揺れが映像に乗ると、毎ライン同じ位置の縦縞になる。
    トラップ分離では縞の 3.58 MHz 付近の成分が色になり、副搬送波の位相がラインごとに反転するので色はラインごとに反転する。
    くし形分離では毎ライン同じ成分は色から消え、輝度の縞だけが残る。
    """
    gray = np.full((H, W, 3), 0.5)
    rows = slice(30, 220)
    for yc in ("trap", "comb"):
        base = run(gray, 3, yc=yc).fields[-1]
        jb = run(gray, 3, ChannelConfig(crosstalk=0.5), yc=yc).fields[-1]
        d = np.array([jb.plane(i, H)[rows, 20:-20] - base.plane(i, H)[rows, 20:-20] for i in range(3)])
        y = d[0]
        col = np.nanmean(y, axis=0)
        assert np.nanstd(col) > 0.2  # 輝度の縦縞 (IRE)
        assert np.nanmax(np.abs(y - col)) < 0.05 * np.nanmax(np.abs(col))  # 毎ライン同じ
        chroma = np.sqrt(np.nanmean(d[1] ** 2 + d[2] ** 2))
        if yc == "trap":
            assert chroma > 0.1
            u = d[1]
            assert np.nanmean(u[:-1] * u[1:]) / np.nanmean(u**2) < -0.95  # ラインごとに反転
        else:
            assert chroma < 1e-3


# ---------------------------------------------------------------- 受像機: 結合とクランプ


def test_streaking_from_small_coupling_capacitor():
    """結合容量が小さい (時定数 τ が短い) と、白い区間 (幅 w) の間に直流が下がり、その後ろが暗く尾を引く: −A(1 − e^{−w/τ})。"""
    img = black()
    img[:, 64:128] = 1.0
    c_in = 22e-9
    p = profile(run(img, 3, c_in=c_in).fields[-1])
    before, after, box = p[40:60].mean(), p[134:150].mean(), p[90:110].mean()
    w = 64 * COL / W
    tau = c_in * 10e3
    assert after - before == pytest.approx(-box * (1 - np.exp(-w / tau)), rel=0.1)
    # 既定の結合 (0.1 s) では尾はない (輝度の遅延線のリンギングの残り程度)
    p0 = profile(run(img, 3).fields[-1])
    assert abs(p0[134:150].mean() - p0[40:60].mean()) < 0.5


def test_black_level_follows_apl_without_clamp():
    """クランプがないと、結合容量の後の直流は信号の平均になり、黒レベルが絵の平均輝度 (APL) で動く。クランプで止まる。"""
    enc = IdealEncoder(TM)
    for clamp in (False, True):
        out = []
        for apl in (0.2, 0.8):
            img = black()
            img[:, 64:] = apl
            m = float(np.mean(enc.encode(img, frame_index=0)))
            p = profile(run(img, 3, clamp=clamp, dc_init=m).fields[-1])
            out.append((m, p[10:50].mean()))
        (m0, b0), (m1, b1) = out
        if clamp:
            assert abs(b1 - b0) < 0.2
        else:
            assert b1 - b0 == pytest.approx(-(m1 - m0) / VOLTS_PER_IRE, rel=0.03)


# ---------------------------------------------------------------- 受像機: 同期


def test_top_bending_without_vertical_gate():
    """垂直帰線の等化パルスと垂直同期パルスを H-AFC がそのまま比較すると、乱れが画面の上部まで残る (上部の曲がり)。"""
    w = 512
    img = black(w)
    img[:, 250:262] = 1.0
    px = COL / w * 1e9
    shift = {}
    for vg in (True, False):
        Y = run(img, 3, width=w, afc_vgate=vg).fields[-1].plane(0, H)[:, 236:276]
        xs = np.arange(236, 276)
        cen = np.nansum(Y * xs, axis=1) / np.nansum(Y, axis=1)
        shift[vg] = (cen[:12] - np.nanmedian(cen[100:200])) * px  # ns
    assert np.nanmax(np.abs(shift[True])) < 3.0
    assert np.nanmax(np.abs(shift[False])) > 80.0
    assert abs(shift[False][-1]) < abs(shift[False]).max()  # 下へ行くほど戻る


def test_horizontal_hold_out_of_range(bars):
    """H 発振の自走周波数のずれ (水平ホールド) が引き込み範囲を越えると同期が外れる。範囲内なら位相誤差 0 で引き込む (2 次のループ)。"""
    r = run(bars, 3, h_hold=0.02).fields[-1]
    mid = r.lines[len(r.lines) // 2]
    assert abs(mid.afc_error) < 0.01 and mid.period == pytest.approx(TM.samples_per_line, abs=0.01)
    r = run(bars, 3, h_hold=0.05).fields[-1]
    e = np.array([abs(ln.afc_error) for ln in r.lines])
    P = np.array([ln.period for ln in r.lines])
    p_max = TM.samples_per_line / 1.05 / (1 - 0.03)  # 周期の上限 (周波数で自走 × (1 − 範囲))
    assert np.median(e) > 10 and P.max() == pytest.approx(p_max, abs=0.01)


@pytest.mark.parametrize("v_free", [65.0, 45.0])
def test_vertical_roll(bars, v_free):
    """V 発振の自走周波数が引き込みの窓から外れると、同期がかからず自走の周期で流れる。"""
    r = run(bars, 4, v_free=v_free)
    t = np.array([f.t_start for f in r.fields[1:]])
    assert not any(f.synced for f in r.fields)
    assert np.allclose(np.diff(t), TM.fs / v_free, atol=1e-6)


def test_noise_and_jitter():
    """白色雑音: 輝度の雑音は路の雑音帯域で決まる (連続時間の応答から予測)。同期の揺れは H-AFC で平均される。"""
    gray = np.full((H, W, 3), 0.5)
    ref = run(gray, 3).fields[-1]
    f = np.linspace(1e3, TM.fs / 2, 20001)
    r0 = run(gray, 3, ChannelConfig(noise_rms=0.0, seed=1))
    rx = r0.receiver
    Hf = rx.f_hp.cont.freq_response(f)[:, 0, 0] * rx.f_luma.cont.freq_response(f)[:, 0, 0]
    gain = np.sqrt(np.trapezoid(np.abs(Hf) ** 2, f) / (TM.fs / 2))
    stds, jit = [], []
    for ire in (1.0, 5.0):
        fl = run(gray, 3, ChannelConfig(noise_rms=ire * VOLTS_PER_IRE, seed=1)).fields[-1]
        stds.append(np.nanstd(fl.plane(0, H)[30:220, 20:-20]))
        d = np.array([a.t_scan - b.t_scan for a, b in zip(fl.lines, ref.lines)])
        jit.append(np.std(d[10:]) / TM.fs * 1e9)
    assert stds[0] == pytest.approx(gain, rel=0.1)
    assert stds[1] / stds[0] == pytest.approx(5.0, rel=0.05)
    assert jit[0] < 3.0 and jit[1] / jit[0] == pytest.approx(5.0, rel=0.3)  # ns


# ---------------------------------------------------------------- 受像機: 色


def test_color_killer_and_unlock(bars):
    """VCXO が引き込み範囲の外 (400 ppm): キラーが色を消す。キラーがなければ色相がフィールドの中で回る (色の流れ)。"""
    fl = run(bars, 3, xtal_ppm=400.0).fields[-1]
    U, V = fl.plane(1, H), fl.plane(2, H)
    assert not any(ln.chroma.color_on for ln in fl.lines)
    assert np.nanmax(np.abs(U)) == 0.0 and np.nanmax(np.abs(V)) == 0.0
    fl = run(bars, 3, xtal_ppm=400.0, killer=False).fields[-1]
    U, V = fl.plane(1, H)[:, 100:130], fl.plane(2, H)[:, 100:130]
    ang = np.unwrap(np.arctan2(np.nanmean(V, axis=1), np.nanmean(U, axis=1)))
    assert abs(ang[-1] - ang[0]) > 2 * np.pi


def test_dot_crawl_240p_static_480i_moving():
    """色の境目のクロスルミナンス (ドット): 240p は副搬送波の位相がフィールドごとに同じなので止まり、
    480i はフレームごとに反転するので動く (ドットクロール)。"""
    tm = ntsc_480i()
    img = color_bars(W, tm.height)
    f240 = [f for f in run(color_bars(W, H), 3).fields if f.synced]
    d240 = np.nanmax(np.abs(f240[1].plane(0, H) - f240[0].plane(0, H)))
    cfg_h = tm.height // 2
    f480 = [f for f in run(img, 3, timing=tm).fields if f.synced and len(f.rows) == cfg_h]
    a, b = f480[0], f480[2]  # 同じ偶奇のフィールド (1 フレーム後)
    assert a.rows[0] % 2 == b.rows[0] % 2
    d480 = np.nanmax(np.abs(b.plane(0, cfg_h) - a.plane(0, cfg_h)))
    adj = np.nanmax(np.abs(np.diff(a.plane(0, cfg_h)[20:-20], axis=0)))  # 隣のライン (反転) との差 = ドットの 2 倍
    assert d240 < 1.0
    assert d480 > 10.0 and d480 == pytest.approx(adj, rel=0.1)


def test_rainbow_trap_vs_comb():
    """輝度の細かい模様 (3〜4.2 MHz) は、トラップ分離では色として復調される (レインボー)。くし形分離では消える (縦に一様な模様)。"""
    _, pw = picture_window(TM, None, None)
    mb = multiburst(1024, H, pw)
    out = {}
    for yc in ("trap", "comb"):
        fl = run(mb, 2, yc=yc).fields[-1]
        U, V = fl.plane(1, H)[40:200], fl.plane(2, H)[40:200]
        c = np.sqrt(np.nanmean(U**2 + V**2, axis=0))
        out[yc] = (c[: W // 3].mean(), c[W // 2 + 16 :].mean())  # (1 MHz 以下, 3 MHz 以上)
    assert out["trap"][1] > 15.0 and out["trap"][0] < 3.0
    assert out["comb"][1] < 0.1


# ---------------------------------------------------------------- 過渡


def _lock_line(lines, key, tol, n=20):
    for i in range(len(lines) - n):
        if all(abs(key(m)) < tol for m in lines[i : i + n]):
            return lines[i].index
    return None


def _check_v_oscillator(rx):
    """V の帰線の規則: 自走なら間隔は自走の周期、同期なら窓 (v_window) の中のトリガで、自走の周期より早い。"""
    T_free = rx.fs / rx.config.v_free
    t = [t for t, s in rx.retraces]
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        if rx.retraces[i][1]:
            assert rx.config.v_window * T_free <= dt < T_free
        else:
            assert dt == pytest.approx(T_free, abs=1e-6)


@pytest.mark.parametrize("seed", [0, 1])
def test_power_on_acquisition(bars, seed):
    """電源投入: H・V・副搬送波の位相がばらばらの状態から、H も色も 200 ライン以内に引き込む。
    V はトリガが窓に入るまで (位相によっては十数フィールド) 自走で流れる。"""
    rng = np.random.default_rng(seed)
    r = run(bars, 4, h_phase0=rng.uniform(), v_phase0=rng.uniform(), sc_phase0=rng.uniform(0, 2 * np.pi))
    lines = r.receiver.lines
    assert _lock_line(lines, lambda m: m.afc_error, 0.5) < 200
    assert _lock_line(lines, lambda m: m.chroma.error, 0.02) < 200
    _check_v_oscillator(r.receiver)


def test_input_switch_vertical_roll(bars):
    """位相のそろっていない信号源への切り替え: H と色は数十ラインで引き込み直す。V はトリガが窓の前に来るあいだ自走で流れ、
    トリガの位相がフィールドごとに (T_free − T_field)/T_free ずつ戻って窓に入ったところで引き込む。"""
    src = switch_source(l0_frames(TM, bars, 2), l0_frames(TM, bars, 6, start=7), skip=331721)
    r = run_chain(src, TM.fs, None, ReceiverConfig.for_timing(TM, width=W))
    rx = r.receiver
    n_sw = 2 * TM.samples_per_frame
    after = [ln for ln in rx.lines if ln.t_ref > n_sw]
    assert _lock_line(after, lambda m: m.afc_error, 0.5) - after[0].index < 120
    assert _lock_line(after, lambda m: m.chroma.error, 0.02) - after[0].index < 120
    t = np.array([t for t, s in rx.retraces])
    synced = [s for t, s in rx.retraces]
    T_free = TM.fs / rx.config.v_free
    i_cap = next(i for i in range(2, len(synced)) if synced[i])  # 切り替えの後、最初に引き込んだ帰線
    assert i_cap >= 3 and not any(synced[1:i_cap])  # 何フィールドか流れる
    assert np.allclose(np.diff(t[: i_cap]), T_free, atol=1e-6)
    assert rx.config.v_window * T_free <= t[i_cap] - t[i_cap - 1] < T_free  # 窓の中のトリガで帰線
    assert np.allclose(np.diff(t[i_cap:]), TM.samples_per_frame, atol=1.0)  # 以後は同期
    _check_v_oscillator(rx)
