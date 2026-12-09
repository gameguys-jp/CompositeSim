"""OBS のフィルタ (native/obs) を libobs の中で回す (GUI なし、native/obs/test/obs_smoke.c。PLAN §13)。

入っている OBS (C:\\Program Files\\obs-studio、環境変数 CSRT_OBS_DIR) と libobs のヘッダ (native/obs/deps。build.ps1 が取る) が
なければスキップ。build.ps1 でプラグインと確認用のホストを作り、広い DAC の Ref-1 のモード L のバンドルを書いて回す。
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OBS = Path(os.environ.get("CSRT_OBS_DIR", r"C:\Program Files\obs-studio"))
OBSD = ROOT / "native" / "obs"

pytestmark = pytest.mark.skipif(
    sys.platform != "win32" or not (OBS / "bin" / "64bit" / "obs.dll").exists() or not (OBSD / "deps" / "obs-studio" / "libobs" / "obs-module.h").exists(),
    reason="OBS か libobs のヘッダ (native/obs/deps) がない",
)  # fmt: skip

#: 75 % のカラーバー (灰、黄、シアン、緑、マゼンタ、赤、青)
BARS = np.array([(191, 191, 191), (191, 191, 0), (0, 191, 191), (0, 191, 0), (191, 0, 191), (191, 0, 0), (0, 0, 191)])


def _uv(rgb):
    rgb = np.asarray(rgb, dtype=float)
    y = rgb @ [0.299, 0.587, 0.114]
    return y, 0.492 * (rgb[..., 2] - y), 0.877 * (rgb[..., 0] - y)


@pytest.fixture(scope="module")
def plugin(tmp_path_factory):
    """プラグインの形 (bin/64bit、data/locale、data/bundles/t = 広い DAC の Ref-1 のモード L、240p) と、カラーバーの画像。"""
    from PIL import Image

    from compositesim.circuit.ref1_light import build_light
    from compositesim.circuit.ref1_sim import Ref1Model, oscillator_grid, path_delays, wide_digital
    from compositesim.receiver import ReceiverConfig
    from compositesim.runtime.export import export_chain
    from compositesim.timing import ntsc_240p

    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(OBSD / "build.ps1"), "-Obs", str(OBS)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")  # fmt: skip
    if r.returncode:
        pytest.fail("build.ps1:\n" + r.stdout[-3000:] + r.stderr[-3000:])
    tmp = tmp_path_factory.mktemp("obs")
    pkg = tmp / "compositesim"
    (pkg / "bin" / "64bit").mkdir(parents=True)
    shutil.copy(OBSD / "build" / "compositesim.dll", pkg / "bin" / "64bit")
    shutil.copy(ROOT / "native" / "runtime" / "target" / "release" / "compositesim_rt.dll", pkg / "bin" / "64bit")
    shutil.copytree(OBSD / "data" / "locale", pkg / "data" / "locale")

    tm = ntsc_240p()
    T, _ = oscillator_grid()
    model = Ref1Model(tm, T, digital=wide_digital())
    lm = build_light(model, ds=11)
    fsc = 1.0 / (8 * T)
    vt = model.gen.video_timing(fsc)
    ps, pw = model.gen.picture_window(fsc)
    pd = path_delays(model.ref)  # 表示の窓を輝度の遅れだけずらす (プリセットの `runtime --align-picture` と同じ)
    rcfg = ReceiverConfig.for_timing(vt, width=960, picture=(ps + pd["luma"] - pd["sync"], pw), yc="comb")
    codes = np.zeros((lm.height, lm.width, 3), dtype=np.int64)
    export_chain(pkg / "data" / "bundles" / "t", 1.0 / T, vt.samples_per_frame, receiver=rcfg, ref1=lm, ref1_codes=codes, light_rx=True,
                 adjustable=True)  # fmt: skip

    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for i, c in enumerate(BARS):
        img[:, i * 1920 // 7 : (i + 1) * 1920 // 7] = c
    Image.fromarray(img).save(tmp / "bars.png")
    return pkg, tmp / "bars.png", img


def _smoke(plugin, prefix, preset, seconds, *kv):
    from PIL import Image

    pkg, png, _ = plugin
    env = dict(os.environ, PATH=str(OBS / "bin" / "64bit") + os.pathsep + os.environ.get("PATH", ""))
    r = subprocess.run([str(OBSD / "build" / "obs_smoke.exe"), str(OBS), str(pkg), str(png), str(prefix), preset, str(seconds), *kv],
                       capture_output=True, text=True, env=env, cwd=OBS / "bin" / "64bit", timeout=120)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout, [np.asarray(Image.open(f"{prefix}_{s}.ppm")).astype(float) for s in "ab"]


def test_obs_passthrough(plugin, tmp_path):
    """鎖がない (回路の選択肢にない) ときは元の映像をそのまま出す (ビット単位で同じ)。"""
    _, (a, _) = _smoke(plugin, tmp_path / "p", "none", 2)
    assert np.array_equal(a, plugin[2].astype(float))


XS = [int((i + 0.5) * 1920 / 7) for i in range(7)]
BAND = slice(300, 800)


def _bar_uv(img):
    return _uv([img[BAND, x - 40 : x + 40].mean(axis=(0, 1)) for x in XS])


def _assert_changed(a, b):
    """途中で色相 +90° と雑音 30 mV にした: 色が回って揺れる。"""
    _, ua, va = _bar_uv(a)
    _, ub, vb = _bar_uv(b)
    # 回した色の一部は RGB の範囲を出て切られるので、角度はバーごとに 75〜107° になる (向きは受像機の色相の規約)
    rot = np.abs(np.degrees(np.angle((ub[1:] + 1j * vb[1:]) / (ua[1:] + 1j * va[1:]))))
    assert abs(np.median(rot) - 90) < 5 and np.all(np.abs(rot - 90) < 25)
    assert b[BAND].std(axis=0).mean() > a[BAND].std(axis=0).mean() + 1  # 雑音


def test_obs_filter_bars(plugin, tmp_path):
    """フィルタの出力: 回路の選択肢と UI の項目、カラーバーの色 (色相 5° 以内、色の濃さ 15 % 以内、輝度 8/255 以内)、
    途中で色相 +90° と雑音を足すと色が回って揺れる。"""
    out, (a, b) = _smoke(plugin, tmp_path / "f", "t", 8)
    assert 'presets: t="t"' in out and "properties 9" in out and "chain: pixels 768x240 (8 bit), display 960x480, 240p" in out
    assert "OSC:" not in out  # 既定は受けない
    ya, ua, va = _bar_uv(a)
    y0, u0, v0 = _uv(BARS)
    assert np.abs(ya - y0).max() < 8
    sat = np.hypot(u0, v0)[1:]
    assert np.all(np.abs(np.hypot(ua, va)[1:] / sat - 1) < 0.15)
    dh = np.angle((ua[1:] + 1j * va[1:]) / (u0[1:] + 1j * v0[1:]))
    assert np.degrees(np.abs(dh)).max() < 5
    _assert_changed(a, b)
    assert "settings hue=90.0 noise=30.0 brightness=0.0 killer=1" in out
    # バーの境 (青の成分が 191 ↔ 0 で切り替わる) の位置は元の画像と 8 px 以内 (表示の窓が生成回路の遅れにそろっている)
    v = a[BAND, :, 2].mean(axis=0)
    for i in range(1, 7):
        e = i * 1920 // 7
        seg = v[e - 30 : e + 30]
        mid = (seg[:8].mean() + seg[-8:].mean()) / 2
        k = np.nonzero(np.diff(np.sign(seg - mid)))[0]
        assert len(k) and abs(e - 30 + k[0] + 0.5 - e) < 8, (i, k)


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_obs_osc(plugin, tmp_path):
    """OSC (UDP) で途中から色相 +90° と雑音 30 mV にする: 束の中の順に、フィルタの名前の宛先と 0〜1 の norm、ソースの
    名前の宛先 (明るさ 0.5)。ほかの宛先・ない名前 (色相 0)・ない項目は無視する。受けた値はフィルタの設定に残る。"""
    port = _free_port()
    out, (a, b) = _smoke(plugin, tmp_path / "o", "t", 8, "osc=true", f"osc_port={port}")
    assert f"OSC: listening on 127.0.0.1:{port}" in out and f"OSC: stopped 127.0.0.1:{port}" in out
    assert "osc status: Listening\n" in out
    assert "OSC: ignored /compositesim/bogus (unknown setting)" in out
    assert "settings hue=90.0 noise=30.0 brightness=0.5 killer=1" in out
    _assert_changed(a, b)


def test_obs_osc_port_busy(plugin, tmp_path):
    """ポートをほかが使っていると開けず、プロパティの画面に出す (記録は 1 回)。空けば 2 秒ほどで開き直し、その後の OSC が効く。"""
    port = _free_port()
    out, (a, b) = _smoke(plugin, tmp_path / "busy", "t", 10, "osc=true", f"osc_port={port}", "osc_block=true")
    st = [s for s in out.splitlines() if s.startswith("osc status:")]
    assert len(st) == 2 and st[0].startswith("osc status: Cannot listen on this port"), st
    assert st[1].startswith("osc status: Listening (after "), st
    assert out.count(f"OSC: cannot listen on 127.0.0.1:{port}") == 1
    assert f"OSC: listening on 127.0.0.1:{port}" in out
    assert "settings hue=90.0 noise=30.0 brightness=0.5 killer=1" in out
    _assert_changed(a, b)


def test_obs_crop_low_latency(plugin, tmp_path):
    """4:3 に切り出すと出力は 1440 × 1080 (中央のバーが広がる)。低遅延 (step) でも色は同じ。"""
    out, (a, _) = _smoke(plugin, tmp_path / "c", "t", 4, "aspect=1", "low_latency=true")
    assert "1440x1080" in out
    # 4:3 に中央を切り出す: 元の x = 240..1680 → 出力 0..1440。中央の緑のバー (元 823..1097) は出力 583..857 あたり
    y, u, v = _uv(a[300:800, 650:790].mean(axis=(0, 1)))
    y0, u0, v0 = _uv(BARS[3])
    assert abs(y - y0) < 8 and np.degrees(abs(np.angle((u + 1j * v) / (u0 + 1j * v0)))) < 5
    assert a[:, 1460:].max() == 0  # 4:3 の外 (確認用の画面 1920 の右) は何も描かない
