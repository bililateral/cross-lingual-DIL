"""Retire the two named, completed 2026-11-26 benchmark weight sets."""
import hashlib
import io
import json
import os
import re
import shutil
import stat
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import psutil

ROOT = Path("/home/yongpeng/cross-lingual")
DOCS = ROOT / "reports/documentation"
CN = DOCS / "20261118/h_history_benchmark/campaign"
EN = DOCS / "20261119/vendorlink_shared_ffn/formal/campaign"
DEST = ROOT / "reports/maintenance/20261126/completed_benchmark_weights"
EN_STAGE = EN / "stages/H_SEQ"
WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".pkl", ".onnx", ".h5"}
GUARDS = {
    CN.parent / "formal_gate.json": "4fd8bd8ecd9b3dad90d6b03cff86f60b53335b82aa8ac51b528f2619c97767fa",
    CN / "training_complete.json": "341fc365b74e4c5deac8c0da99f6458447d2837ab97ff69c2bc637b01a60271d",
    CN / "completion.json": "f96b40d4e552f6ff0e9d73615f42db1adbc0c6d42b7920bc0eff82d2acac1cc5",
    CN / "analysis/result.json": "c297c642d5ee870ea012afe13f60158ff957838166a10875baf1d1006c1bce85",
    CN / "budget.json": "692c00754005a285626743b7694be07f1a499489737ca1e69c2a748bb0c8db0b",
    EN_STAGE / "analysis/result/decision.json": "0a81a3722e824ffa77cbe57c31c6682c442a3406c91af69c821837eaf89feb82",
}
EVIDENCE = tuple(GUARDS) + (
    CN / "generation/result.json", CN / "confirmation/all_blind_complete.json",
    CN / "confirmation/result.json", CN / "evaluation_access.json", CN / "dispatch.json",
    EN.parent / "formal_gate.json", EN / "completion.json", EN / "dispatch.json", EN / "budget.json",
    EN / "waiter_deleted.json", EN_STAGE / "training_complete.json", EN_STAGE / "scoring_complete.json",
    EN_STAGE / "closed.json", EN_STAGE / "analysis/result/results.json", EN_STAGE / "analysis/result/metrics.json",
)


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evidence():
    return {str(path): {"bytes": path.stat().st_size, "sha256": sha(path)} for path in EVIDENCE}


def inode(path):
    value = path.lstat()
    return (value.st_dev, value.st_ino, value.st_uid, value.st_gid, value.st_nlink,
            value.st_mode, value.st_size, value.st_mtime_ns, value.st_ctime_ns, value.st_blocks)


def files(root):
    return {Path(parent) / name for parent, _, names in os.walk(root, followlinks=False) for name in names}


def idle():
    roots = (str(CN.parent), str(EN.parent))
    owner = psutil.Process().username()
    ancestors = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
    related = []
    inaccessible = []
    for p in psutil.process_iter(["username", "cmdline"], ad_value=None):
        if p.info["username"] != owner or p.pid in ancestors:
            continue
        cmd = p.info["cmdline"] or []
        if any(root in arg for root in roots for arg in cmd):
            related.append(p.pid)
            continue
        try:
            paths = [p.cwd(), *(f.path for f in p.open_files())]
            if any(root in path for root in roots for path in paths):
                related.append(p.pid)
        except (psutil.NoSuchProcess, FileNotFoundError):
            pass
        except psutil.AccessDenied:
            inaccessible.append(p.pid)
    for root, expected in ((CN, "ALL_FORMAL_ACTIONS_COMPLETE"), (EN, "STOP_LEARNING")):
        ctl = read(root / "controller.json")
        dsp = read(root / "dispatch.json")
        require(read(root / "completion.json")["status"] == expected and dsp["status"] == "COMPLETE"
                and not any(dsp[k] for k in ("active", "pending", "failures"))
                and not (root / "failure.json").exists()
                and not psutil.pid_exists(ctl["pid"]), f"Campaign still active or state changed: {root}")
    require(not related, f"Processes associated with the selected batches: {related}")
    gpu = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid",
                                  "--format=csv,noheader,nounits"], text=True).split()
    return {"observed": now(), "related_pids": related, "inaccessible_same_owner_pids": inaccessible,
            "gpu_pids": [int(p) for p in gpu]}


def bound(binding, path, *, relative_to=None):
    name = path.relative_to(relative_to).as_posix() if relative_to else str(path)
    require(binding["path"] == name and binding["bytes"] == path.stat().st_size,
            f"Bound file or byte count differs: {path}")
    return binding["sha256"]


def select_models():
    selected = {}
    routes = {}
    empty_archives = {}
    winners = read(CN / "training_complete.json")["winners"]
    require(set(winners) == {r["id"] for r in read(CN.parent / "formal_gate.json")["runs"]}
            and len(winners) == 54, "Chinese winner set differs")
    for task, win in sorted(winners.items()):
        require(win["attempt"] == 1, "Unexpected Chinese attempt")
        run = CN / "training" / task / "attempt-1/run"
        done = run / "completion.json"
        require(sha(done) == bound(win["completion"], done), f"Chinese completion changed: {task}")
        points = read(done)["points"]
        require(set(points) == {"1", "2", "3"}, f"Chinese stage set differs: {task}")
        for stage, point in points.items():
            rec = point["model"]
            path = run / rec["path"]
            require(path.parent == run / "models" and
                    re.fullmatch(fr"stage{stage}(?:_[0-9a-f]{{32}})?\.pt", path.name),
                    f"Unexpected Chinese model path: {path}")
            selected[path] = ("chinese_inference", bound(rec, path, relative_to=run))
    end = read(EN / "completion.json")
    require(set(end["stages"]) == {"H_SEQ"} and end["confirm_open"] is False, "English stage set differs")
    closed = EN_STAGE / "closed.json"
    require(sha(closed) == bound(end["stages"]["H_SEQ"], closed), "English stage closure changed")
    tw = read(EN_STAGE / "training_complete.json")["winners"]
    require(set(tw) == {"H_SEQ_s51", "H_SEQ_s52", "H_SEQ_s53"}, "English winner set differs")
    for task, win in sorted(tw.items()):
        require(win["attempt"] == 1, "Unexpected English attempt")
        run = EN / "training" / task / "attempt-1/run"
        done = run / "completion.json"
        require(sha(done) == bound(win["completion"], done), f"English completion changed: {task}")
        endpoints = read(done)["endpoints"]
        require(set(endpoints) == {"0", "1", "2", "3"}, f"English stage set differs: {task}")
        for stage, rec in endpoints.items():
            path = run / f"stage{stage}.pt"
            selected[path] = ("english_endpoint", bound(rec, path))
        selected[run / "shared_encoder.pt"] = ("english_encoder", None)
        for stage in (1, 2, 3):
            path = run / f"market_state_{stage}.zip"
            with ZipFile(path) as archive:
                require(archive.namelist() == ["route.json", "adapters.pt"],
                        f"Unexpected members in English SEQ state: {path}")
                route = archive.read("route.json")
                require(json.loads(route)["stage"] == stage, f"English route stage differs: {path}")
                with ZipFile(io.BytesIO(archive.read("adapters.pt"))) as inner:
                    tensors = sum(bool(re.search(r"/data/\d+$", key)) for key in inner.namelist())
            require(tensors == {1: 0, 2: 16, 3: 32}[stage], f"English parameter layout differs: {path}")
            if not tensors:
                empty_archives[path] = sha(path)
            else:
                selected[path] = ("english_packed_adapter", None)
                routes[path] = (run / f"market_route_{stage}.json", route)
    return selected, routes, empty_archives


def safe_path(path, owner):
    require(path.resolve() == path and (path.is_relative_to(CN / "training")
                                       or path.is_relative_to(EN / "training")),
            f"Path escapes selected training roots: {path}")
    ident = inode(path)
    require(stat.S_ISREG(ident[5]) and ident[2] == owner and ident[4] == 1,
            f"File ownership, type or hard links differ: {path}")
    return ident


def record(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def main():
    started = time.monotonic()
    require(DEST.resolve() == DEST and not DEST.exists(), "Retirement directory already exists")
    precheck = idle()
    bindings = evidence()
    require(all(bindings[str(path)]["sha256"] == expected for path, expected in GUARDS.items()),
            "Frozen evidence does not match the verified prior observation")
    selected, routes, empty = select_models()
    candidate_counts = Counter(category for category, _ in selected.values())
    require(candidate_counts == {"chinese_inference": 162, "english_endpoint": 12,
                                 "english_encoder": 3, "english_packed_adapter": 6}
            and len(empty) == 3, "Expected target inventory differs")
    originals = files(CN) | files(EN)
    actual = {p for p in originals if p.suffix.lower() in WEIGHT_SUFFIXES
              or (p.is_relative_to(EN / "training") and p.suffix == ".zip")}
    require(actual == set(selected) | set(empty), "Additional or missing weight candidates")
    require(all(not path.exists() and not path.is_symlink() for path, _ in routes.values()),
            "Route metadata destination collision")
    protected = {path: inode(path) for path in originals - set(selected)}
    inventory = []
    identities = {}
    owner = os.geteuid()
    for number, (path, (category, expected)) in enumerate(selected.items(), 1):
        before = safe_path(path, owner)
        digest = sha(path)
        require(safe_path(path, owner) == before and (not expected or digest == expected),
                f"Weight bytes or identity changed: {path}")
        identities[path] = before
        row = {"path": str(path), "category": category, "bytes": before[6], "sha256": digest,
               "inode": before[1], "device": before[0], "uid": owner, "links": before[4],
               "allocated_bytes": 512 * before[-1], "matches_frozen_sha256": digest == expected if expected else None}
        if path in routes:
            dest, route = routes[path]
            row["retained_route"] = {"path": str(dest), "bytes": len(route),
                                     "sha256": hashlib.sha256(route).hexdigest()}
        inventory.append(row)
        if number % 24 == 0 or number == len(selected):
            print(f"HASHED {number}/{len(selected)}", flush=True)
    checked = idle()
    require(files(CN) | files(EN) == originals and evidence() == bindings
            and all(inode(path) == before for path, before in protected.items())
            and all(safe_path(path, owner) == before for path, before in identities.items()),
            "Something changed during verification")
    require(DEST.parent.resolve() == DEST.parent, "Unexpected receipt parent")
    DEST.mkdir(parents=True, exist_ok=False)
    journal = DEST / "progress.jsonl"
    record(DEST / "inventory.json", {"at": now(), "scope": [str(CN), str(EN)], "precheck": precheck,
                                   "last_activity_check": checked, "original_evidence": bindings,
                                   "empty_adapter_archives": {str(p): v for p, v in empty.items()},
                                   "files": inventory})
    before_free = shutil.disk_usage(CN).free
    removed = []
    with journal.open("x", encoding="utf-8") as log:
        for dest, text in routes.values():
            with dest.open("xb") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            require(dest.read_bytes() == text, f"Route metadata verification failed: {dest}")
        idle()
        for path, original in identities.items():
            require(safe_path(path, owner) == original, f"Target changed before unlink: {path}")
            path.unlink()
            removed.append(str(path))
            log.write(json.dumps({"removed": str(path)}) + "\n")
            log.flush()
            os.fsync(log.fileno())
    new_routes = {dest for dest, _ in routes.values()}
    post_files = files(CN) | files(EN)
    require(post_files == set(protected) | new_routes
            and all(inode(path) == before for path, before in protected.items())
            and evidence() == bindings
            and all(not (Path(path).exists() or Path(path).is_symlink()) for path in removed),
            "Post-deletion verification differs")
    require(all(dest.read_bytes() == data for dest, data in routes.values()), "Preserved route changed")
    after_free = shutil.disk_usage(CN).free
    receipt = {"finished": now(), "status": "COMPLETE", "counts": dict(candidate_counts),
               "removed_paths": removed, "original_bytes_removed": sum(r["bytes"] for r in inventory),
               "retained_route_bytes": sum(len(v) for _, v in routes.values()),
               "allocated_bytes_removed": sum(r["allocated_bytes"] for r in inventory),
               "before_free_bytes": before_free, "after_free_bytes": after_free,
               "free_bytes_difference": after_free - before_free, "preserved_non_target_paths": len(protected),
               "preserved_chinese_memory_files": sum(p.is_relative_to(CN) and p.parent.name == "memory"
                                                     and p.suffix == ".bin" for p in protected),
               "preserved_empty_adapter_archives": len(empty), "preserved_english_routes": len(routes),
               "inventory_sha256": sha(DEST / "inventory.json"), "original_evidence_unchanged": True,
               "post_metadata_all_preserved": True, "remaining_weight_candidates": [],
               "maintenance_elapsed_seconds": round(time.monotonic() - started, 2)}
    record(DEST / "receipt.json", receipt)
    journal.unlink()
    print("COMPLETE", receipt["finished"], receipt["original_bytes_removed"], receipt["free_bytes_difference"])
    for name in ("inventory.json", "receipt.json"):
        path = DEST / name
        print("MANIFEST", path.relative_to(ROOT), path.stat().st_size, sha(path))


if __name__ == "__main__":
    main()
