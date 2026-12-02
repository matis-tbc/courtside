import csv
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SNAP_DIR = ROOT / "data" / "snapshots"
LOG_PATH = ROOT / "data" / "pulls_log.csv"
KEY_FILE = Path.home() / ".config" / "courtside" / "seatgeek.env"
API = "https://api.apify.com/v2"
GAP_HOURS = 36
LOG_FIELDS = ["attempt_time", "run_id", "status", "records", "error"]

REDACT = [
    re.compile(r"apify_api_[A-Za-z0-9]+"),
    re.compile(r"[0-9a-fA-F]{32,}"),
]


def redact(text):
    text = str(text)
    for pat in REDACT:
        text = pat.sub("[redacted]", text)
    return text


def load_keys(path=KEY_FILE):
    keys = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        keys[name.strip()] = value.strip()
    return keys


def get_json(url, token):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def parse_time(stamp):
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def snapshot_name(run):
    started = parse_time(run["startedAt"]).astimezone(timezone.utc)
    return f"{started:%Y-%m-%dT%H%M}Z_run-{run['id']}.json"


def saved_run_ids(snap_dir=SNAP_DIR):
    ids = set()
    for p in snap_dir.glob("*_run-*.json"):
        ids.add(p.stem.split("_run-", 1)[1])
    return ids


def log_attempt(rows, path=LOG_PATH):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        for row in rows:
            w.writerow(row)


def logged(path=LOG_PATH):
    if not path.exists():
        return set()
    with path.open(newline="") as f:
        return {(r["run_id"], r["status"]) for r in csv.DictReader(f)}


def find_gaps(start_times, hours=GAP_HOURS):
    times = sorted(start_times)
    return [(a, b) for a, b in zip(times, times[1:]) if (b - a).total_seconds() > hours * 3600]


def list_runs(token, task_id):
    runs, offset = [], 0
    while True:
        page = get_json(f"{API}/actor-tasks/{task_id}/runs?desc=1&limit=100&offset={offset}", token)
        items = page["data"]["items"]
        runs.extend(items)
        if len(items) < 100:
            return runs
        offset += 100


def main():
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        keys = load_keys()
        token, task_id = keys["APIFY_TOKEN"], keys["APIFY_TASK_ID"]
    except (OSError, KeyError) as e:
        print(f"missing apify setting in the key file: {redact(e)}")
        return 1
    try:
        runs = list_runs(token, task_id)
    except (urllib.error.URLError, OSError, ValueError) as e:
        log_attempt([{"attempt_time": now, "run_id": "", "status": "list_failed", "records": 0, "error": redact(e)}])
        print(f"could not list runs: {redact(e)}")
        return 1

    have = saved_run_ids()
    seen = logged()
    rows, new_files = [], 0

    def note(rid, status, records=0, error=""):
        if (rid, status) not in seen:
            rows.append({"attempt_time": now, "run_id": rid, "status": status, "records": records, "error": error})

    for run in sorted(runs, key=lambda r: r["startedAt"]):
        rid = run["id"]
        if rid in have:
            continue
        if run["status"] != "SUCCEEDED":
            if run["status"] not in ("READY", "RUNNING"):
                note(rid, run["status"].lower())
            continue
        try:
            items = get_json(f"{API}/datasets/{run['defaultDatasetId']}/items?format=json", token)
        except (urllib.error.URLError, OSError, ValueError) as e:
            rows.append({"attempt_time": now, "run_id": rid, "status": "download_failed", "records": 0, "error": redact(e)})
            print(f"run {rid}: download failed: {redact(e)}")
            continue
        if not items:
            # an expired run comes back empty, keep trying instead of saving nothing
            note(rid, "empty")
            print(f"run {rid}: no records")
            continue
        out = SNAP_DIR / snapshot_name(run)
        out.write_text(json.dumps(items))
        rows.append({"attempt_time": now, "run_id": rid, "status": "saved", "records": len(items), "error": ""})
        print(f"saved {out.name} ({len(items)} records)")
        new_files += 1
    if not rows:
        rows.append({"attempt_time": now, "run_id": "", "status": "nothing_new", "records": 0, "error": ""})
    log_attempt(rows)

    ok_times = [parse_time(r["startedAt"]) for r in runs if r["status"] == "SUCCEEDED"]
    for p in SNAP_DIR.glob("*_run-*.json"):
        ok_times.append(datetime.strptime(p.name[:16], "%Y-%m-%dT%H%MZ").replace(tzinfo=timezone.utc))
    ok_times = sorted(set(t.replace(second=0, microsecond=0) for t in ok_times))
    print(f"{new_files} new snapshot(s); {len(list(SNAP_DIR.glob('*_run-*.json')))} on disk; {len(runs)} runs listed")
    for a, b in find_gaps(ok_times):
        print(f"gap over {GAP_HOURS} h: {a:%Y-%m-%d %H:%M}Z to {b:%Y-%m-%d %H:%M}Z")
    return 0


if __name__ == "__main__":
    sys.exit(main())
