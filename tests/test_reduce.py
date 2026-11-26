"""平衡化と特異摂動による線形ブロックの縮約 (`lti.reduce_balanced`、モード C) の試験。"""

import numpy as np
import scipy.linalg

from compositesim.runtime.lti import TapSystem, reduce_balanced


def _rot(r: float, th: float) -> np.ndarray:
    return r * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def _system(seed: int = 0) -> TapSystem:
    """Ref-1 の線形ブロックに似た系: |λ| ≈ 1 の遅いモード、縮退に近い共役対、0 付近に重なった速いモード、悪い基底。"""
    rng = np.random.default_rng(seed)
    blocks = [np.array([[0.999999]]), np.array([[0.9999]]), _rot(0.86, 0.3), _rot(0.645, 1.1), _rot(0.645, 1.1 + 1e-6), _rot(0.3, 2.0)]
    blocks += [np.array([[0.03]])] * 4 + [np.array([[2.6e-8]])] * 6
    Ad = scipy.linalg.block_diag(*blocks)
    d = len(Ad)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    T = Q * np.logspace(0, 1.5, d)
    A = T @ Ad @ np.linalg.inv(T)
    m, p = 5, 3
    # 遅いモードは弱く駆動する (結合コンデンサなど: 直流の利得 c b / (1 − λ) が O(1))
    Bm = rng.standard_normal((d, m))
    Bm[:2] *= (1 - np.diag(Ad)[:2, None]) * 10
    B = T @ Bm
    C = rng.standard_normal((p, d))
    D = rng.standard_normal((p, m))
    return TapSystem(A, B, C, D, [(i, 0) for i in range(m)])


def _freq(s: TapSystem, w: np.ndarray) -> np.ndarray:
    eye = np.eye(s.d)
    return np.array([s.C @ np.linalg.solve(np.exp(1j * o) * eye - s.A, s.B) + s.D for o in w])


def test_reduce_error_within_bound():
    """周波数応答の誤差 (入力に重み) が上限 2Σσ 以下、直流は元と同じ、安定、次数は許容に従って減る。"""
    sys = _system()
    scale = np.array([1.0, 2.0, 0.5, 1e-3, 1e-9])
    w = np.concatenate([[0.0], np.logspace(-8, np.log10(np.pi), 400)])
    G = _freq(sys, w)
    rho = np.abs(np.linalg.eigvals(sys.A)).max()
    prev = 0
    for tol in [1e-2, 1e-4, 1e-6, 1e-9]:
        r = reduce_balanced(sys, scale, tol)
        assert r.bound <= tol
        assert prev <= r.sys.d < sys.d  # 許容を小さくすると次数は増える
        prev = r.sys.d
        E = _freq(r.sys, w) - G
        err = max(np.linalg.norm(Ei * scale, 2) for Ei in E)
        # 丸めの床: |λ| ≈ 1 のモードで float64 の丸めが 1 / (1 − λ) 倍になる (相対 1e-9 程度)
        assert err <= 1.01 * r.bound + 1e-9 * np.abs(G).max(), (tol, err, r.bound)
        assert np.abs(E[0]).max() <= 1e-9 * np.abs(G[0]).max()
        assert np.abs(np.linalg.eigvals(r.sys.A)).max() <= rho * (1 + 1e-9)


def test_reduce_order_and_state_map():
    """order で次数を指定できる。Ti は元の定常状態を縮めた系の定常状態に写す (特異摂動は直流で厳密)。"""
    sys = _system(1)
    r = reduce_balanced(sys, 1.0, 0.0, order=6)
    assert r.sys.d == 6 and r.Ti.shape == (6, sys.d)
    v0 = np.random.default_rng(2).standard_normal(sys.B.shape[1])
    x = sys.steady_state(v0)
    xr = r.sys.steady_state(v0)
    assert np.abs(r.Ti @ x - xr).max() <= 1e-8 * np.abs(xr).max()
    y, yr = sys.C @ x + sys.D @ v0, r.sys.C @ xr + r.sys.D @ v0
    assert np.abs(y - yr).max() <= 1e-9 * np.abs(y).max()


def test_reduce_time_domain():
    """時間領域 (ランダムな入力) の誤差も上限より小さい (2 ノルムの上限は振幅の上限にもなっている)。"""
    sys = _system(3)
    rng = np.random.default_rng(4)
    n = 4000
    V = rng.uniform(-1, 1, (n, sys.B.shape[1]))
    r = reduce_balanced(sys, 1.0, 1e-5)

    def sim(s: TapSystem) -> np.ndarray:
        x = s.steady_state(V[0])
        out = np.empty((n, s.C.shape[0]))
        for k in range(n):
            out[k] = s.C @ x + s.D @ V[k]
            x = s.A @ x + s.B @ V[k]
        return out

    e = np.abs(sim(r.sys) - sim(sys)).max()
    assert e <= r.bound


def test_l1_gain_with_slow_tail():
    """L1 ノルム (`l1_gain`): 遅いモードの尾も等比級数で押さえ、長く足した値と一致する (尾の上限は下回らない)。"""
    from compositesim.runtime.export import l1_gain

    rng = np.random.default_rng(3)
    lam = np.array([0.9995, -0.7, 0.3])
    V = rng.normal(size=(3, 3))
    A = V @ np.diag(lam) @ np.linalg.inv(V)
    B = rng.normal(size=(3, 2))
    C = rng.normal(size=(2, 3))
    D = rng.normal(size=(2, 2))
    sys = TapSystem(A, B, C, D, [(0, 0), (1, 0)])
    h = np.zeros((60000, 2, 2))
    h[0] = D
    x = B.copy()
    for k in range(1, len(h)):
        h[k] = C @ x
        x = A @ x
    exact = np.abs(h).sum(0)
    got = l1_gain(sys, K=256)
    assert np.all(got >= exact * (1 - 1e-12))
    assert np.all(got <= exact * 1.05 + 1e-12)
