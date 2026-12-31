"""Load, soak and recovery test for a Docker installation (day 8 of docs/finish_plan.md).

    python scripts/soak_docker.py load     --key $KEY --images "app/samples/*.jpg"   # 4 lanes, 1 read / 5 s each
    python scripts/soak_docker.py soak     --key $KEY --images "app/samples/*.jpg" --reads 2880
    python scripts/soak_docker.py recovery --key $KEY --images "app/samples/*.jpg"   # kills the api container!

`soak` sends as many reads as one hour of `load`, back to back. That finds memory that grows per read;
it does not find problems that need hours of wall-clock time. Results are merged into --out.
Run it from the folder with docker-compose.yml, on a test installation only. Set PLATE_RATE_LIMIT_PER_MIN=0 for `soak`.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_docker import call, read_plate  # noqa: E402


def compose(*args: str) -> str:
    r = subprocess.run(["docker", "compose", *args], capture_output=True, text=True, encoding="utf-8", timeout=90)
    if r.returncode:
        raise RuntimeError(r.stderr.strip()[-500:])
    return r.stdout


def in_api(code: str) -> str:
    return compose("exec", "-T", "api", "python", "-c", code).strip()


def memory_mb() -> float:
    """Resident memory of the API process itself; `docker stats` would add the file cache."""
    return int(re.search(r"VmRSS:\s+(\d+)", in_api("print(open('/proc/1/status').read())"))[1]) / 1024


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def wait_ready(api: str, timeout: float = 60) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if call("GET", f"{api}/readyz")[0] == 200:
                return time.time() - t0
        except OSError:
            pass
        time.sleep(0.25)
    raise RuntimeError("the API did not become ready")


def drive(a, images: list[Path], total: int, lanes: int, period: float) -> dict:
    lat: list[float] = []
    errors: list[str] = []
    lock = threading.Lock()
    start = time.perf_counter()

    def one(i: int) -> None:
        if period:
            time.sleep(max(0.0, start + (i // lanes + (i % lanes) / lanes) * period - time.perf_counter()))
        t0 = time.perf_counter()
        try:
            status, body = read_plate(a.api, a.key, [images[i % len(images)]], lane=f"lane{i % lanes}")
            err = "" if status == 200 else f"{status} {body}"
        except Exception as e:  # count it, keep the load running
            err = repr(e)
        with lock:
            lat.append((time.perf_counter() - t0) * 1000)
            if err:
                errors.append(err[:200])

    one_batch = max(1, total // 8)
    mem = [round(memory_mb(), 1)]
    with ThreadPoolExecutor(lanes) as pool:
        for lo in range(0, total, one_batch):
            list(pool.map(one, range(lo, min(total, lo + one_batch))))
            mem.append(round(memory_mb(), 1))
            print(f"{min(total, lo + one_batch)}/{total} reads, {mem[-1]} MB, {len(errors)} errors", flush=True)
    secs = time.perf_counter() - start
    return {"reads": total, "lanes": lanes, "seconds": round(secs), "reads_per_s": round(total / secs, 2),
            "errors": len(errors), "first_errors": errors[:3], "p50_ms": round(pct(lat, .5)),
            "p95_ms": round(pct(lat, .95)), "max_ms": round(max(lat)), "api_rss_mb": mem}


def recovery(a, images: list[Path]) -> dict:
    """Kill the API while reads are running; no acknowledged event may be lost, and the database must be intact."""
    acknowledged: list[int] = []
    pending: list[int] = []
    stop = threading.Event()

    def hammer(k: int) -> None:
        while not stop.is_set():
            try:
                status, r = read_plate(a.api, a.key, [images[(k + len(acknowledged)) % len(images)]], lane="kill")
                if status == 200:
                    acknowledged.append(r["event_id"])
                    if r["decision"] == "REVIEW":
                        pending.append(r["event_id"])
            except (OSError, ValueError):
                time.sleep(0.1)

    threads = [threading.Thread(target=hammer, args=(k,)) for k in range(4)]
    [t.start() for t in threads]
    time.sleep(8)
    kills, restart = 3, []
    for _ in range(kills):
        compose("kill", "-s", "SIGKILL", "api")
        compose("up", "-d", "--no-build", "api")
        restart.append(round(wait_ready(a.api), 1))
        time.sleep(3)
    stop.set()
    [t.join() for t in threads]
    integrity = in_api("import sqlite3; print(sqlite3.connect('/data/plate_events.sqlite3')"
                       ".execute('PRAGMA integrity_check').fetchone()[0])")
    lost = [i for i in acknowledged if call("GET", f"{a.api}/v1/events/{i}", a.key)[0] != 200]
    queue = {e["id"] for e in json.loads(call("GET", f"{a.api}/v1/reviews?limit=1000", a.key)[1])}
    return {"kills": kills, "acknowledged_reads": len(acknowledged), "acknowledged_reads_lost": len(lost),
            "reviews_before": len(pending), "reviews_lost": len(set(pending) - queue),
            "integrity_check": integrity, "ready_again_s": restart}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["load", "soak", "recovery"])
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--key", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--reads", type=int, help="default: 48 (one minute) for load, 2880 for soak")
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    images = [Path(p).resolve() for pattern in a.images for p in sorted(glob.glob(pattern))]
    if not images:
        ap.error("no image matches --images")
    if a.mode == "recovery":
        res = recovery(a, images)
        ok = not res["acknowledged_reads_lost"] and not res["reviews_lost"] and res["integrity_check"] == "ok"
    else:
        res = drive(a, images, a.reads or (48 if a.mode == "load" else 2880), a.lanes, 5.0 if a.mode == "load" else 0.0)
        ok = res["errors"] == 0
    print(json.dumps(res, indent=2))
    if a.out:
        data = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {}
        data[a.mode] = res
        a.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
