"""Download GDRNPP pretrained single-object T-LESS models (PBR-only `tlessPbrSO`, PBR+real `tlessSO`) for the study
subset from ModelScope, using parallel HTTP range requests with stall detection (single streams stall at ~1 MB/s).

Usage (from Final/code/gdrnpp): python download_weights.py [--objs 1 4 5 18 20 21] [--sets tlessPbrSO tlessSO]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "https://www.modelscope.cn/models/wangg12/GDRNPP/resolve/master/gdrn"
CFG = "convnext_AugCosyAAEGray_DMask_amodalClipBox_tless"
CHUNK = 4 * 1024 * 1024  # small chunks: some CDN segments are slow, so spread them over many connections


def size_of(url: str) -> int:
    """Total size from the Content-Range header of a 1-byte range request (HEAD carries no length here)."""
    for _ in range(5):
        out = subprocess.run(["curl", "-sSL", "-r", "0-0", "-D", "-", "-o", "NUL", "--max-time", "60", url],
                             capture_output=True, text=True).stdout
        rng = [l for l in out.splitlines() if l.lower().startswith("content-range")]
        if rng:
            return int(rng[-1].rsplit("/", 1)[1])
    raise RuntimeError(f"no Content-Range for {url}")


def fetch_chunk(url: str, part: Path, lo: int, hi: int) -> None:
    want = hi - lo + 1
    while True:  # no retry cap: slow segments eventually complete; each attempt resumes the partial file
        have = part.stat().st_size if part.exists() else 0
        if have >= want:
            return
        # abort the transfer if it drops below 20 kB/s for 20 s, then resume from the partial file
        subprocess.run(["curl", "-sSL", "--speed-limit", "20000", "--speed-time", "20", "-r",
                        f"{lo + have}-{hi}", "-o", "-", url], stdout=open(part, "ab"), stderr=subprocess.DEVNULL)


def download(url: str, out: Path, workers: int = 24) -> None:
    total = size_of(url)
    if out.exists() and out.stat().st_size == total:
        print("ok  ", out, flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = []
        for k, lo in enumerate(range(0, total, CHUNK)):
            part = out.parent / f".{out.name}.c4m.part{k:04d}"
            parts.append(part)
            futs.append(ex.submit(fetch_chunk, url, part, lo, min(lo + CHUNK, total) - 1))
        for f in futs:
            f.result()
    with open(out, "wb") as dst:
        for part in parts:
            dst.write(part.read_bytes())
            part.unlink()
    assert out.stat().st_size == total, (out, out.stat().st_size, total)
    print("done", out, total, flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--objs", type=int, nargs="*", default=[1, 4, 5, 18, 20, 21])
    p.add_argument("--sets", nargs="*", default=["tlessPbrSO", "tlessSO"])
    a = p.parse_args()
    for s in a.sets:
        for o in a.objs:
            out = HERE / "weights" / s / f"obj{o}" / "model_final_wo_optim.pth"
            if out.exists() and out.stat().st_size < 400_000_000:
                out.unlink()  # partial file from the old single-stream script
            download(f"{BASE}/{s}/{CFG}/{o}/model_final_wo_optim.pth", out)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
