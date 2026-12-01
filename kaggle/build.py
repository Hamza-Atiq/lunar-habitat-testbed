"""Build the private Kaggle code dataset and one private script kernel per Q1 batch.

PYTHONPATH=. python kaggle/build.py <n_batches> <kaggle_batches e.g. 2,3,4>
Only our own code goes up (no paper PDF or page images: those are IEEE-copyrighted and stay local).
"""
import json
import pathlib
import shutil
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
USER = "hamzaatique"
DS_SLUG = "lunar-testbed-code"
FILES = (sorted((ROOT / "engine1").glob("*.py")) + [ROOT / "engine1/reference_inputs.json", ROOT / "des/__init__.py"]
         + sorted((ROOT / "des/claude").glob("*.py"))
         + [ROOT / "des/claude/warm_W.json", ROOT / "des/claude/validation_habitat.txt"]
         + sorted((ROOT / "experiments").glob("*.py"))
         + [ROOT / "results/q1/stage1_table.json"])              # session 5: input for the short Q1 (our own result)
FORBIDDEN = ("pages", ".pdf", "IEEE")

RUN = '''import os, pathlib, shutil, subprocess, sys, zipfile
import threading, time
MEM = {{"min_avail_mb": None, "max_used_mb": 0}}
def _sample():
    while True:
        try:
            info = dict(l.split(":", 1) for l in open("/proc/meminfo"))
            tot, av = int(info["MemTotal"].split()[0]) // 1024, int(info["MemAvailable"].split()[0]) // 1024
            MEM["max_used_mb"] = max(MEM["max_used_mb"], tot - av)
            MEM["min_avail_mb"] = av if MEM["min_avail_mb"] is None else min(MEM["min_avail_mb"], av)
            MEM["total_mb"] = tot
        except Exception:
            pass
        time.sleep(15)
threading.Thread(target=_sample, daemon=True).start()
I, N, R = {i}, {n}, {R}
# Kaggle may auto-extract dataset zips, and the dataset also holds the Codex package (its own engine1/):
# take the testbed zip, or the extracted tree that has BOTH engine1/ and experiments/.
INP = pathlib.Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
src = None
for p in sorted(INP.rglob("*")):
    if p.name == "testbed_code.zip" or (p.is_dir() and p.name == "engine1" and (p.parent / "experiments").is_dir()):
        src = p
        break
if src is None:
    sys.exit("testbed code not found under " + str(INP))
proj = pathlib.Path(os.environ.get("KAGGLE_PROJ_DIR", "/kaggle/working/proj"))
proj.mkdir(parents=True, exist_ok=True)
if src.name == "testbed_code.zip":
    zipfile.ZipFile(src).extractall(proj)
else:
    shutil.copytree(src.parent, proj, dirs_exist_ok=True)
print("code from", src, flush=True)
if os.environ.get("KERNEL_DRY_RUN"):
    sys.exit(0)
env = dict(os.environ, PYTHONPATH=".", TESTBED_MANIFEST="results/manifest_{tag}.json")
print("cpus", os.cpu_count(), flush=True)
rc = subprocess.call([sys.executable] + {cmd}, cwd=proj, env=env)
shutil.make_archive(f"/kaggle/working/results_{tag}", "zip", proj / "results")
print("exit", rc)
import resource
print("peak child RSS MB", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024, flush=True)
print("system memory (sampled every 15 s): max used MB", MEM["max_used_mb"], "min available MB", MEM["min_avail_mb"], "of", MEM.get("total_mb"), flush=True)
'''


def build_dataset():
    out = ROOT / "kaggle"
    ds = out / "dataset"
    ds.mkdir(parents=True, exist_ok=True)
    for f in ds.iterdir():
        f.unlink()
    with zipfile.ZipFile(ds / "testbed_code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            rel = f.relative_to(ROOT).as_posix()
            assert not any(x in rel for x in FORBIDDEN), rel
            z.write(f, rel)
    (ds / "dataset-metadata.json").write_text(json.dumps(
        {"title": "lunar testbed code", "id": f"{USER}/{DS_SLUG}", "licenses": [{"name": "other"}]}, indent=1))
    print("files in code zip:", len(FILES))
    # Codex's blind DES in its own workspace layout (des/codex/), unchanged, for the cross-check re-run
    with zipfile.ZipFile(ds / "codex_code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f, rel in CODEX_FILES:
            assert not any(x in rel for x in FORBIDDEN), rel
            z.write(f, rel)
    print("files in codex zip:", len(CODEX_FILES))


CODEX_FILES = ([(f, f.relative_to(ROOT).as_posix()) for f in sorted((ROOT / "engine1").glob("*.py"))]
               + [(ROOT / "engine1/reference_inputs.json", "engine1/reference_inputs.json"),
                  (ROOT / "des/__init__.py", "des/__init__.py"),
                  (ROOT / "des/crosscheck_cases.json", "des/crosscheck_cases.json")]
               + [(f, "des/codex/" + f.name) for f in sorted((ROOT / "des/codex_habitat").glob("*.py"))])

CODEX_RUN = '''import os, pathlib, shutil, subprocess, sys, zipfile
import threading, time
MEM = {"min_avail_mb": None, "max_used_mb": 0}
def _sample():
    while True:
        try:
            info = dict(l.split(":", 1) for l in open("/proc/meminfo"))
            tot, av = int(info["MemTotal"].split()[0]) // 1024, int(info["MemAvailable"].split()[0]) // 1024
            MEM["max_used_mb"] = max(MEM["max_used_mb"], tot - av)
            MEM["min_avail_mb"] = av if MEM["min_avail_mb"] is None else min(MEM["min_avail_mb"], av)
            MEM["total_mb"] = tot
        except Exception:
            pass
        time.sleep(15)
threading.Thread(target=_sample, daemon=True).start()
# Kaggle may auto-extract codex_code.zip: take the zip, or the extracted tree that has des/codex/ and engine1/
INP = pathlib.Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
src = None
for p in sorted(INP.rglob("*")):
    if p.name == "codex_code.zip" or (p.is_dir() and p.name == "codex" and p.parent.name == "des"
                                      and (p.parent.parent / "engine1").is_dir()
                                      and not (p.parent.parent / "experiments").is_dir()):
        src = p
        break
if src is None:
    sys.exit("codex code not found under " + str(INP))
proj = pathlib.Path(os.environ.get("KAGGLE_PROJ_DIR", "/kaggle/working/proj"))
proj.mkdir(parents=True, exist_ok=True)
if src.name == "codex_code.zip":
    zipfile.ZipFile(src).extractall(proj)
else:
    shutil.copytree(src.parent.parent, proj, dirs_exist_ok=True)
print("code from", src, flush=True)
if os.environ.get("KERNEL_DRY_RUN"):
    sys.exit(0)
env = dict(os.environ, PYTHONPATH=".")
print("cpus", os.cpu_count(), flush=True)
for name, cmd in [("validate", ["validate"]),
                  ("cases", ["cases", "des/crosscheck_cases.json", "/kaggle/working/out_codex.json"])]:
    with open(f"/kaggle/working/codex_{name}.txt", "w") as fh:
        rc = subprocess.call([sys.executable, "des/codex/run_habitat.py"] + cmd, cwd=proj, env=env,
                             stdout=fh, stderr=subprocess.STDOUT)
    print(name, "exit", rc, flush=True)
import resource
print("peak child RSS MB", resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024, flush=True)
print("system memory (sampled every 15 s): max used MB", MEM["max_used_mb"], "min available MB", MEM["min_avail_mb"], "of", MEM.get("total_mb"), flush=True)
'''


def kernel(tag, cmd, i=0, n=0, R=0):
    kd = ROOT / "kaggle" / f"kernel_{tag}"
    kd.mkdir(parents=True, exist_ok=True)
    (kd / "run.py").write_text(RUN.format(i=i, n=n, R=R, tag=tag, cmd=repr(cmd)))
    (kd / "kernel-metadata.json").write_text(json.dumps(dict(
        id=f"{USER}/lunar-testbed-{tag.replace('_', '-')}", title=f"lunar testbed {tag.replace('_', ' ')}",
        code_file="run.py", language="python", kernel_type="script", is_private=True, enable_gpu=False,
        enable_tpu=False, enable_internet=False, dataset_sources=[f"{USER}/{DS_SLUG}"], competition_sources=[],
        kernel_sources=[]), indent=1))
    return kd


Q2_KERNELS = {"q2_head": "9", "q2_a": "0,1,2,3,4", "q2_b": "5,6,7,8,10,11,12"}

if __name__ == "__main__":
    what = sys.argv[1]
    if what == "dataset":
        build_dataset()
    elif what == "codex":
        kd = kernel("codex_xcheck", [])
        (kd / "run.py").write_text(CODEX_RUN)
        print(kd)
    elif what == "q2head":                                       # session 4: chunked re-run of the headline
        print(kernel("q2_head2", ["experiments/q2.py", "main", "2000", "32000", "--groups=9"]))
    elif what == "q1short":                                     # session 5: short Q1 stage 2 only (stage 3 sized after, 12 h Kaggle limit)
        print(kernel("q1_short", ["experiments/q1.py", "stage2", "--short=8"]))
    elif what == "q2":
        for tag, g in Q2_KERNELS.items():
            print(kernel(tag, ["experiments/q2.py", "main", "2000", "32000", f"--groups={g}"]))
