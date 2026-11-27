"""Build Final/code_upload from Final/code: paper-related files only, organised by paper section.

Re-run after any change in code/ (code_upload/ is deleted and rebuilt; it is git-ignored).
Usage (from Final/code): python scripts/build_code_upload.py
"""
import re
import shutil
from pathlib import Path

FINAL = Path(__file__).resolve().parents[2]
SRC, DST = FINAL / "code", FINAL / "code_upload"

# (source relative to code/, destination relative to code_upload/, extra directory depth vs. the source)
MAP = [
    ("requirements.txt", "requirements.txt", 0),
    ("configs", "configs", 0),
    ("posebench", "posebench", 0),
    ("tests", "tests", 0),
    ("scripts/run_batch.py", "experiments/run_batch.py", 0),
    ("scripts/make_rq2_batches.py", "experiments/make_rq3_fewshot_batches.py", 0),
    ("scripts/rq2_pilot.py", "experiments/rq3_fewshot_pilot.py", 0),
    ("analysis/eda_tless.py", "analysis/s3_data/eda_tless.py", 1),
    ("analysis/rq1_analysis.py", "analysis/s4_2_rq1_loss/rq1_loss_analysis.py", 1),
    ("analysis/rq3_analysis.py", "analysis/s4_3_rq2_depth_noise/rq2_depth_noise_analysis.py", 1),
    ("analysis/rq2_analysis.py", "analysis/s4_4_rq3_fewshot/rq3_fewshot_analysis.py", 1),
    ("analysis/domain_shift.py", "analysis/s4_5_domain_shift/domain_shift.py", 1),
    ("analysis/icp_study.py", "analysis/s4_6_icp/icp_study.py", 1),
    ("analysis/six_vs_thirty.py", "analysis/s4_7_deployment/six_vs_thirty.py", 1),
    ("analysis/fig_pipeline.py", "analysis/figures/fig_pipeline.py", 1),
    ("analysis/fig_noise_examples.py", "analysis/figures/fig_noise_examples.py", 1),
    ("gdrnpp/gdrn_infer.py", "reference_gdrnpp/gdrn_infer.py", 0),
    ("gdrnpp/download_weights.py", "reference_gdrnpp/download_weights.py", 0),
]

# usage strings inside docstrings: old script path -> new script path
USAGE = {f"analysis/{Path(s).name}": d for s, d, _ in MAP if s.startswith("analysis/")}
USAGE.update({"scripts/run_batch.py": "experiments/run_batch.py",
              "scripts/make_rq2_batches.py": "experiments/make_rq3_fewshot_batches.py",
              "scripts/rq2_pilot.py": "experiments/rq3_fewshot_pilot.py"})


def ignore(_dir, names):
    return [n for n in names if n in ("__pycache__", ".pytest_cache") or n.endswith(".pyc")]


def fix_text(text: str, depth: int) -> str:
    if depth:  # one folder deeper: every parents[k] of __file__ becomes parents[k + depth]
        text = re.sub(r"Path\(__file__\)\.resolve\(\)\.parents\[(\d)\]",
                      lambda m: f"Path(__file__).resolve().parents[{int(m.group(1)) + depth}]", text)
    for old, new in USAGE.items():
        text = text.replace(old, new)
    return text.replace("Usage (from Final/code)", "Usage (from Final/code_upload)").replace(
        "(from Final/code/gdrnpp)", "(from Final/code_upload/reference_gdrnpp)")


if DST.exists():
    shutil.rmtree(DST)
for src, dst, depth in MAP:
    s, d = SRC / src, DST / dst
    if s.is_dir():
        shutil.copytree(s, d, ignore=ignore)
        continue
    d.parent.mkdir(parents=True, exist_ok=True)
    if s.suffix == ".py":
        d.write_bytes(fix_text(s.read_bytes().decode("utf-8"), depth).encode("utf-8"))
    else:
        shutil.copy2(s, d)

# config.py: base.yaml must come from the folder the package lives in (code_upload/configs), not from Final/code
cfg = DST / "posebench" / "config.py"
t = cfg.read_bytes().decode("utf-8")
old = 'CODE_DIR = FINAL_DIR / "code"'
assert t.count(old) == 1
t = t.replace(old, '# folder that contains posebench/ and configs/ (code/ or code_upload/)\n'
                   'CODE_DIR = Path(__file__).resolve().parents[1]')
cfg.write_bytes(t.encode("utf-8"))

# gdrn_infer.py expects the cloned official repo and the weights next to it (not uploaded)
gi = DST / "reference_gdrnpp" / "gdrn_infer.py"
t = gi.read_bytes().decode("utf-8")
old = 'sys.path.insert(0, str(FINAL / "code"))'
assert t.count(old) == 1 and "gdrnpp_bop2022" in t
t = t.replace(old, 'sys.path.insert(0, str(HERE.parent))  # code_upload/, so `import posebench` uses this copy')
gi.write_bytes(t.encode("utf-8"))
shutil.copy2(Path(__file__).with_name("code_upload_README.md"), DST / "README.md")
print("built", DST)
for p in sorted(DST.rglob("*")):
    if p.is_file():
        print("  ", p.relative_to(DST).as_posix())
