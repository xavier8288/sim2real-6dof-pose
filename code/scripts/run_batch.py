"""Deadline-aware, resumable batch runner.

A batch is a YAML file with a list of jobs; each job is either a training run or a shell-free command:
  jobs:
    - {name: rq1_geodesic_s0, set: [seed=0, loss.rot=geodesic]}                # posebench.train (+ eval)
    - {name: cache_all30_test, cmd: [-m, posebench.data.cache, ...], est_min: 5}  # any python module/script

Rules:
  * A job starts only if (now + estimated duration) <= deadline. Training-run estimates are the mean duration of
    training runs already finished in this batch (initial guess: --run-est-min).
  * A training job whose run directory already contains metrics.json and metrics_sim.json is skipped (resumable).
  * If results/batches/STOP exists, the batch stops after the current job.
  * Everything is logged to results/batches/<batch>/: batch_log.jsonl (one record per job) and <job>.log.

Usage (from Final/code):
  python scripts/run_batch.py --batch configs/batches/batch01.yaml --hours 8
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import yaml

# make `import posebench` work when this file is run as a script from any working directory
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from posebench.config import FINAL_DIR  # noqa: E402

PY = sys.executable  # jobs run with the same Python (venv) as this runner


class BatchRunner:
    """Runs the jobs of one batch file in order, one subprocess per job."""

    def __init__(self, batch_file: Path, hours: float, run_est_min: float):
        self.spec = yaml.safe_load(open(batch_file))
        self.batch = batch_file.stem
        self.deadline = datetime.now() + timedelta(hours=hours)
        self.run_est_s = run_est_min * 60
        self.durations: list[float] = []
        self.out = FINAL_DIR / "results" / "batches" / self.batch
        self.out.mkdir(parents=True, exist_ok=True)
        self.stop_file = FINAL_DIR / "results" / "batches" / "STOP"

    def _log(self, rec: dict) -> None:
        rec["time"] = datetime.now().isoformat(timespec="seconds")
        with open(self.out / "batch_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    @staticmethod
    def _done(name: str) -> bool:
        """A training run is complete once both its real-test and synthetic-val metrics exist."""
        d = FINAL_DIR / "results" / "runs" / name
        return (d / "metrics.json").is_file() and (d / "metrics_sim.json").is_file()

    def _estimate(self, job: dict) -> float:
        """Expected job duration in seconds (used for the deadline check)."""
        if "cmd" in job:
            return float(job.get("est_min", 30)) * 60
        return (sum(self.durations) / len(self.durations)) if self.durations else self.run_est_s

    def run(self) -> None:
        self._log({"event": "batch_start", "batch": self.batch, "deadline": self.deadline.isoformat(timespec="seconds"),
                   "n_jobs": len(self.spec["jobs"])})
        for job in self.spec["jobs"]:
            name = job["name"]
            if self.stop_file.exists():
                self._log({"event": "stop_file", "next_job": name})
                break
            if "cmd" not in job and self._done(name):
                self._log({"event": "skip_done", "job": name})
                continue
            est = self._estimate(job)
            if datetime.now() + timedelta(seconds=est) > self.deadline:
                self._log({"event": "skip_deadline", "job": name, "est_min": round(est / 60, 1)})
                continue
            # a training job becomes: python -m posebench.train --set name=<job> <overrides...>
            cmd = [PY, *job["cmd"]] if "cmd" in job else \
                [PY, "-m", "posebench.train", "--set", f"name={name}", *job.get("set", [])]
            self._log({"event": "start", "job": name, "est_min": round(est / 60, 1), "cmd": " ".join(cmd[1:])})
            t0 = time.time()
            with open(self.out / f"{name}.log", "w", encoding="utf-8") as log:
                rc = subprocess.run(cmd, cwd=CODE, stdout=log, stderr=subprocess.STDOUT).returncode
            dt = time.time() - t0
            if "cmd" not in job and rc == 0:
                self.durations.append(dt)
            rec = {"event": "end", "job": name, "returncode": rc, "minutes": round(dt / 60, 1)}
            if "cmd" not in job and rc == 0:
                m = json.load(open(FINAL_DIR / "results" / "runs" / name / "metrics.json"))["overall"]
                s = json.load(open(FINAL_DIR / "results" / "runs" / name / "metrics_sim.json"))["overall"]
                rec.update(real_AR=round(m["AR"], 4), sim_AR=round(s["AR"], 4))
            self._log(rec)
        self._log({"event": "batch_end", "finished_runs": len(self.durations)})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--hours", type=float, required=True)
    p.add_argument("--run-est-min", type=float, default=38.0)
    a = p.parse_args()
    BatchRunner(a.batch, a.hours, a.run_est_min).run()


if __name__ == "__main__":
    main()
