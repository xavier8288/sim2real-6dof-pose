"""Run the full single-run pipeline (cache builds -> training -> evaluation) with per-stage timing and GPU
telemetry, to establish the compute cost of one experiment.

Every stage runs as a subprocess. A background thread samples `nvidia-smi` every --interval seconds
(utilisation, memory, power). Per stage the script reports:
  wall_s           wall-clock duration
  gpu_busy_s       integral of utilisation over time (utilisation-weighted GPU-seconds)
  energy_wh        integral of board power over time
  mean/peak util, peak memory

Outputs (results/compute/<name>/): timing.json, gpu_trace.csv, stage logs (*.log, git-ignored).

Usage (from Final/code):
  python scripts/timed_pipeline.py --name baseline_pm_sym_s0 [--skip-cache] [--set loss.rot=pm_sym ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from posebench.config import FINAL_DIR, load_config  # noqa: E402

PY = sys.executable


class GpuSampler(threading.Thread):
    QUERY = "utilization.gpu,memory.used,power.draw"

    def __init__(self, interval: float):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[tuple[float, float, float, float]] = []  # (t, util %, mem MiB, power W)
        self._stop = threading.Event()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", f"--query-gpu={self.QUERY}", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
                u, m, p = (float(x) for x in out.split(","))
                self.samples.append((time.time(), u, m, p))
            except Exception:  # noqa: BLE001 - telemetry must never kill the pipeline
                pass
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()

    def summarize(self, t0: float, t1: float) -> dict:
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if len(s) < 2:
            return {"gpu_busy_s": None, "energy_wh": None, "mean_util": None, "peak_util": None,
                    "peak_mem_mib": None, "n_samples": len(s)}
        busy = energy = 0.0
        for a, b in zip(s, s[1:]):
            dt = b[0] - a[0]
            busy += dt * (a[1] + b[1]) / 200.0
            energy += dt * (a[3] + b[3]) / 2.0
        return {"gpu_busy_s": round(busy, 1), "energy_wh": round(energy / 3600.0, 2),
                "mean_util": round(sum(x[1] for x in s) / len(s), 1), "peak_util": max(x[1] for x in s),
                "peak_mem_mib": max(x[2] for x in s), "n_samples": len(s)}


class TimedPipeline:
    def __init__(self, name: str, overrides: list[str], skip_cache: bool, interval: float):
        self.name = name
        self.cfg = load_config(None, overrides + [f"name={name}"])
        self.overrides = overrides
        self.skip_cache = skip_cache
        self.out = FINAL_DIR / "results" / "compute" / name
        self.out.mkdir(parents=True, exist_ok=True)
        self.sampler = GpuSampler(interval)
        self.stages: list[dict] = []

    def stages_to_run(self) -> list[tuple[str, list[str]]]:
        objs = [str(o) for o in self.cfg["objects"]]
        cache = [PY, "-m", "posebench.data.cache", "--objects", *objs]
        run_dir = f"../results/runs/{self.name}"
        stages = []
        if not self.skip_cache:
            stages += [
                ("cache_test_real", cache + ["--split", "test_primesense", "--bop19", "--workers", "8"]),
                ("cache_fewshot_real", cache + ["--split", "train_primesense", "--max-per-obj", "300", "--jitter",
                                                "--workers", "8"]),
                ("cache_val_sim", cache + ["--split", "train_pbr", "--max-per-obj", "350", "--scenes", "45-49",
                                           "--out", "../data/cache/val_pbr", "--workers", "12"]),
                ("cache_train_sim", cache + ["--split", "train_pbr", "--max-per-obj", "25000", "--jitter",
                                             "--scenes", "0-44", "--workers", "14"]),
            ]
        stages += [
            ("train", [PY, "-m", "posebench.train", "--no-eval", "--set", f"name={self.name}", *self.overrides]),
            ("eval_real_test", [PY, "-m", "posebench.evaluate", "--run", run_dir]),
            ("eval_sim_val", [PY, "-m", "posebench.evaluate", "--run", run_dir, "--cache",
                              self.cfg["data"]["sim_val_cache"], "--tag", "sim"]),
        ]
        return stages

    def run(self) -> dict:
        self.sampler.start()
        t_all = time.time()
        for name, cmd in self.stages_to_run():
            print(f"=== {name}: {' '.join(cmd[1:])}", flush=True)
            t0 = time.time()
            with open(self.out / f"{name}.log", "w", encoding="utf-8") as log:
                rc = subprocess.run(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT).returncode
            t1 = time.time()
            rec = {"stage": name, "wall_s": round(t1 - t0, 1), "returncode": rc, **self.sampler.summarize(t0, t1)}
            self.stages.append(rec)
            print(json.dumps(rec), flush=True)
            if rc != 0:
                print(f"stage {name} failed; see {self.out / (name + '.log')}", flush=True)
                break
        self.sampler.stop()
        total = time.time() - t_all
        result = {"name": self.name, "objects": self.cfg["objects"], "overrides": self.overrides,
                  "total_wall_s": round(total, 1), "stages": self.stages,
                  "gpu": self._gpu_name()}
        with open(self.out / "timing.json", "w") as f:
            json.dump(result, f, indent=1)
        with open(self.out / "gpu_trace.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_rel_s", "util_pct", "mem_mib", "power_w"])
            for t, u, m, p in self.sampler.samples:
                w.writerow([round(t - t_all, 1), u, m, p])
        return result

    @staticmethod
    def _gpu_name() -> str:
        try:
            return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                  text=True).stdout.strip()
        except Exception:  # noqa: BLE001
            return "unknown"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--skip-cache", action="store_true")
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--set", nargs="*", default=[], dest="overrides")
    a = p.parse_args()
    res = TimedPipeline(a.name, a.overrides, a.skip_cache, a.interval).run()
    print(json.dumps({k: v for k, v in res.items() if k != "stages"}, indent=1))


if __name__ == "__main__":
    main()
