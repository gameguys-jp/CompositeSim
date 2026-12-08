"""OBS のフィルタのプリセット (バンドル) を作る (PLAN §13)。

    python native/obs/make_bundles.py [--out native/obs/build/bundles] [--only 240p,480i]

リポジトリ直下で実行する。各プリセットは `python -m compositesim runtime --native ...` で書き出し (GPU の時間も表示する)、
バンドルだけを --out/<名前> に写す。どれも広い DAC (横 768 ドット、各色 8 ビット)・調整できる伝送路・くし形の受像機で、
表示は 960 × 480。名前は build.ps1 が data/bundles に写した後、フィルタの「回路」の選択肢になる (表示名は data/locale の Preset.<名前>)。
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

#: 表示の窓は生成回路の輝度の遅れだけずらす (--align-picture。ずらさないと絵が 0.34 µs 右に寄り、左端に黒い筋が出る)
COMMON = ["--native", "--adjustable", "--wide", "--align-picture", "--yc", "comb", "--out-width", "960", "--frames", "4"]
PRESETS = {
    "240p": ["--source", "ref1", "--timing", "240p", "--reduce"],
    "240p-light": ["--source", "ref1", "--timing", "240p", "--light"],
    "480i": ["--source", "ref1", "--timing", "480i", "--reduce"],
    "240p-ic": ["--source", "ref3", "--timing", "240p", "--reduce"],
}


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=root / "native" / "obs" / "build" / "bundles")
    ap.add_argument("--only", default="", help="作るプリセット (カンマ区切り。既定はすべて: " + ", ".join(PRESETS) + ")")
    args = ap.parse_args()
    names = [s for s in args.only.split(",") if s] or list(PRESETS)
    for nm in names:
        if nm not in PRESETS:
            raise SystemExit(f"プリセット {nm} はありません ({', '.join(PRESETS)})")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for nm in names:
            out = Path(tmp) / nm
            cmd = [sys.executable, "-m", "compositesim", "runtime", *COMMON, *PRESETS[nm], "--out", str(out)]
            print(f"== {nm}: {' '.join(cmd[3:])}", flush=True)
            subprocess.run(cmd, check=True, cwd=root)
            dst = args.out / nm
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(out / "bundle", dst)
            size = sum(p.stat().st_size for p in dst.iterdir()) / 1e6
            print(f"   → {dst} ({size:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
