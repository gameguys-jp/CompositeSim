"""受像機の色の系 (ライン単位の遅いパス): バースト PLL (VCXO)、ACC、カラーキラー。

VCXO の位相 φ(t) は、各ラインのバーストの比較の時刻 t_j から次の比較まで一定の角速度で進む (区分的に一次)。
    φ(t) = φ_j + ω_j (t − t_j)   (t_j ≤ t < t_{j+1})
これを速いパスの復調に渡す (`CarrierTrack`)。

位相比較 (掛け算型): バーストゲートの中で、ACC 後の色信号に sin φ、cos φ を掛けて平均する (ゲートの重みはハン窓)。
バーストは −U 軸 (C = −B sin θ) なので、φ = θ − ε のとき
    A_s = ⟨2 c sin φ⟩ ≈ −B cos ε、 A_c = ⟨2 c cos φ⟩ ≈ −B sin ε
となる。比較の出力 (ACC で振幅をそろえた後) は ê = −A_c / B_target ≈ sin ε、ロックの検出は −A_s / B_target ≈ cos ε。

ループ (ライン単位): 位相のキック α ê、周波数 ν (rad/サンプル) は ν ← λν + β ê (λ < 1 で 1 形のラグ・リード。
周波数のずれ δ に対して定常の位相誤差 ε = δ / K_dc が残る = 色相のずれ)。ν は VCXO の可変範囲に制限する。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ChromaLine:
    t: float  # 比較の時刻 (バーストゲートの終わり)
    phi: float  # 時刻 t の VCXO の位相 (キックの後)
    omega: float  # t からの角速度 (rad/サンプル)
    gain: float  # ACC の利得 (t から次の比較まで)
    color_on: bool  # キラー (t から次の比較まで)
    error: float  # 比較の出力 ê
    lock: float  # ロックの検出 (平滑化した cos ε)
    burst_amp: float  # 測ったバーストの振幅 (ACC 後、片振幅、IRE)


class BurstPll:
    def __init__(self, omega0: float, alpha: float, beta: float, lam: float, nu_max: float,
                 b_target: float, acc: bool, acc_rate: float, acc_range: tuple[float, float],
                 killer: bool, kill_rate: float, kill_on: float, kill_off: float, phi0: float = 0.0, t0: float = 0.0,
                 acc_min: float = 0.2):  # fmt: skip
        self.omega0 = float(omega0)
        self.alpha, self.beta, self.lam = float(alpha), float(beta), float(lam)
        self.nu_max = float(nu_max)
        self.nu = 0.0
        self.b_target = float(b_target)
        self.acc, self.acc_rate, self.acc_range, self.acc_min = acc, float(acc_rate), acc_range, float(acc_min)
        self.gain = 1.0
        self.killer, self.kill_rate, self.kill_on, self.kill_off = killer, float(kill_rate), float(kill_on), float(kill_off)
        self.lock = 0.0
        self.color_on = not killer
        self.t = float(t0)
        self.phi = float(phi0)

    @property
    def omega(self) -> float:
        return self.omega0 + self.nu

    def phase_at(self, t: np.ndarray) -> np.ndarray:
        return self.phi + self.omega * (np.asarray(t, dtype=float) - self.t)

    def step(self, t_samples: np.ndarray, c: np.ndarray, t_end: float, present: bool) -> ChromaLine:
        """ゲートの中の色信号 c (IRE、ACC の前) とその時刻で比較し、t_end (ゲートの終わり) で更新する。

        present = False (ゲートが取れない) のときは比較をせず、そのまま進める。
        """
        phi_t = self.phase_at(t_samples) if len(t_samples) else np.zeros(0)
        err = 0.0
        amp = 0.0
        if present and len(c) >= 4:
            g = self.gain
            # ゲートの重み (ハン窓): 2fsc の成分と、窓の端 (同期のエッジの BPF のリンギングなど) の影響を抑える
            w = np.sin(np.pi * (np.arange(len(c)) + 0.5) / len(c)) ** 2
            w /= w.sum()
            a_s = 2.0 * g * float(np.sum(w * c * np.sin(phi_t)))
            a_c = 2.0 * g * float(np.sum(w * c * np.cos(phi_t)))
            amp = float(np.hypot(a_s, a_c))
            err = -a_c / self.b_target
            if self.acc and amp > self.acc_min * self.b_target:
                # バーストがない (垂直帰線、白黒の信号) ときは利得を保つ (検波の出力が出ないので制御電圧が動かない)
                self.gain = float(np.clip(g * (self.b_target / amp) ** self.acc_rate, *self.acc_range))
            lock_now = -a_s / self.b_target
        else:
            lock_now = 0.0
        # 位相を t_end まで進めてからキック
        phi_end = float(self.phase_at(t_end))
        self.nu = float(np.clip(self.lam * self.nu + self.beta * err, -self.nu_max, self.nu_max))
        self.phi = phi_end + self.alpha * err
        self.t = float(t_end)
        if self.killer:
            self.lock += self.kill_rate * (lock_now - self.lock)
            if self.color_on and self.lock < self.kill_off:
                self.color_on = False
            elif not self.color_on and self.lock > self.kill_on:
                self.color_on = True
        return ChromaLine(self.t, self.phi, self.omega, self.gain, self.color_on, err, self.lock, amp)


class CarrierTrack:
    """ライン単位の VCXO の記録から、各サンプルの位相・ACC の利得・キラーを引く。"""

    def __init__(self, t0: float, phi0: float, omega0: float, gain0: float, on0: bool):
        self.t = [t0]
        self.phi = [phi0]
        self.omega = [omega0]
        self.gain = [gain0]
        self.on = [1.0 if on0 else 0.0]

    def add(self, line: ChromaLine) -> None:
        self.t.append(line.t)
        self.phi.append(line.phi)
        self.omega.append(line.omega)
        self.gain.append(line.gain)
        self.on.append(1.0 if line.color_on else 0.0)

    def lookup(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tt = np.asarray(self.t)
        j = np.clip(np.searchsorted(tt, t, side="right") - 1, 0, len(tt) - 1)
        phi = np.asarray(self.phi)[j] + np.asarray(self.omega)[j] * (t - tt[j])
        return phi, np.asarray(self.gain)[j], np.asarray(self.on)[j]

    def trim(self, before: float) -> None:
        tt = np.asarray(self.t)
        j = int(np.searchsorted(tt, before, side="right")) - 1
        if j > 0:
            for name in ("t", "phi", "omega", "gain", "on"):
                setattr(self, name, getattr(self, name)[j:])
