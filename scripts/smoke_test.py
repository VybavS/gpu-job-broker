"""Checks a running service from the outside: python scripts/smoke_test.py [url]

It submits a job and moves simulated time, so do not use it on a service whose
data matters. It needs only Python, no libraries.
"""

import json
import sys
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"


def call(path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        URL + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def check(name: str, passed: bool) -> None:
    print("ok    " if passed else "FAILED", name)
    if not passed:
        sys.exit(1)


new_job = {"team": "smoke", "gpus": 2, "estimated_minutes": 30, "client_key": "smoke-1"}
check("service is healthy", call("/healthz")["healthy"])
job = call("/jobs", new_job)
check("repeating a submission returns the same job", call("/jobs", new_job)["id"] == job["id"])
call("/time/advance", {"minutes": 10})
check("job runs within 10 minutes", call(f"/jobs/{job['id']}")["state"] == "running")
check("its team is charged", call("/costs")["teams"]["smoke"]["total_cost"] > 0)
