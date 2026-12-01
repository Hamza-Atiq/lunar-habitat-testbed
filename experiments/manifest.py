"""Provenance manifest: every result file gets an entry with SHA-256 of output, code and inputs (plan Task 10)."""
import datetime
import hashlib
import json
import pathlib

import os
DEFAULT = os.environ.get("TESTBED_MANIFEST", "results/manifest.json")   # per-batch manifests on Kaggle


def _keyconv(obj):
    if isinstance(obj, dict):
        return {(f"{k[0]},{k[1]}" if isinstance(k, tuple) else str(k)): _keyconv(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_keyconv(v) for v in obj]
    if isinstance(obj, float):
        return float(repr(float(obj)))          # float() first: numpy 2 reprs np.float64 as 'np.float64(x)'
    return obj


def canonical(obj):
    return json.dumps(_keyconv(obj), sort_keys=True)


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _load(mp):
    p = pathlib.Path(mp)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


class _Lock:
    """Cross-process lock via an exclusively created lock file (Windows and Linux)."""

    def __init__(self, path):
        self.path = str(path) + ".lock"

    def __enter__(self):
        import time
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except (FileExistsError, PermissionError):     # Windows: PermissionError while being deleted
                time.sleep(0.01)

    def __exit__(self, *a):
        os.close(self.fd)
        os.remove(self.path)


def record(out_path, params, code_files, input_files, seeds, effective_R, manifest_path=None):
    manifest_path = manifest_path or DEFAULT
    pathlib.Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
    with _Lock(manifest_path):
        return _record(out_path, params, code_files, input_files, seeds, effective_R, manifest_path)


def _record(out_path, params, code_files, input_files, seeds, effective_R, manifest_path):
    entries = _load(manifest_path)
    canon = canonical(params)
    e = dict(id=f"m{len(entries):05d}", out=str(out_path), out_sha256=sha(out_path),
             code={str(c): sha(c) for c in code_files}, inputs={str(i): sha(i) for i in input_files},
             params_sha256=hashlib.sha256(canon.encode()).hexdigest(), params=json.loads(canon),
             seeds=list(seeds), effective_R=effective_R,
             created=datetime.datetime.now().isoformat(timespec="seconds"))
    entries.append(e)
    pathlib.Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(manifest_path).write_text(json.dumps(entries, indent=1), encoding="utf-8")
    return e["id"]


def verify(entry_id, manifest_path=None):
    manifest_path = manifest_path or DEFAULT
    e = [x for x in _load(manifest_path) if x["id"] == entry_id]
    if not e:
        return False
    e = e[0]
    try:
        return (sha(e["out"]) == e["out_sha256"] and all(sha(p) == h for p, h in e["code"].items())
                and all(sha(p) == h for p, h in e["inputs"].items()))
    except FileNotFoundError:
        return False
