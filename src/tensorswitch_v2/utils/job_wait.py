"""
Wait for submitted LSF jobs and say whether they worked (the ``--sync`` of ``--submit``).

A caller that watches only the job it started (the Fileglancer app) sees that job end when its
command exits. So with ``--sync`` the command stays alive until the jobs it submitted have ended,
and exits non-zero when one of them failed.

``bwait -w 'ended(...)'`` alone is not enough: ``ended`` is also true for a job that failed, and a
pyramid coordinator submits its level jobs itself, with no dependency, so a failing level does not
change the coordinator's state. After the wait the finished jobs, and the jobs that belong to them
(the level jobs of a coordinator), are therefore read back with the same chain tracking as
``check_job_status``.
"""

import subprocess
from typing import Any, Callable, Dict, Iterable, List, Optional

from .job_status import ACTIVE, job_report

MAX_ROUNDS = 12     # waits for jobs that were still running after the first wait (a late level job)


def _wait(ids: List[str], runner: Callable) -> int:
    """Block until every job in ids has ended. Returns bwait's exit code (127 if it cannot be run)."""
    condition = " && ".join(f"ended({i})" for i in ids)
    try:
        return runner(["bwait", "-w", condition], capture_output=True, text=True).returncode
    except OSError:
        return 127


def _chain_jobs(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    for entry in report.get("jobs", []):
        if entry.get("status") == "NOT_FOUND":
            jobs.append({"job_id": entry["job_id"], "job_name": "", "status": "NOT_FOUND", "flags": []})
        else:
            jobs += (entry.get("chain") or {}).get("jobs") or [entry]
    return jobs


def wait_for_jobs(job_ids: Iterable[Any], runner: Optional[Callable] = None,
                  printer: Callable[[str], None] = print) -> Dict[str, Any]:
    """Wait for the jobs and the jobs that belong to them, then report.

    Returns ``{"ok": bool, "state": "done"|"failed"|"unknown", "problems": [str], "job_ids": [str]}``.
    ``ok`` is False when any job of the chain failed (EXIT) or finished suspiciously (flagged, e.g.
    "never ran"). A job LSF no longer knows is reported as ``unknown`` and is not counted as a failure.
    """
    runner = runner or subprocess.run
    ids = [str(j) for j in job_ids if j and str(j).isdigit() and str(j) != "0"]
    if not ids:
        return {"ok": True, "state": "done", "problems": [], "job_ids": []}

    asked = list(ids)
    waiting_on = list(ids)
    jobs: List[Dict[str, Any]] = []
    for _ in range(MAX_ROUNDS):
        code = _wait(waiting_on, runner)
        if code == 127:
            printer("Warning: bwait could not be run, so the jobs are not waited for.")
        jobs = _chain_jobs(job_report(asked, follow_dependents=True, runner=runner))
        waiting_on = sorted({j["job_id"] for j in jobs if j["status"] in ACTIVE})
        if not waiting_on or code == 127:
            break

    problems: List[str] = []
    for job in jobs:
        if job["status"] == "EXIT" or job["flags"]:
            what = f"job {job['job_id']}" + (f" ({job['job_name']})" if job["job_name"] else "")
            problems.append(f"{what}: " + ("; ".join(job["flags"]) or "failed"))
    still = [j["job_id"] for j in jobs if j["status"] in ACTIVE]
    if still:
        problems.append(f"still running after waiting: {', '.join(still)}")
    missing = [j["job_id"] for j in jobs if j["status"] == "NOT_FOUND"]

    if problems:
        state = "failed"
    elif missing and len(missing) == len(jobs):
        state = "unknown"
    else:
        state = "done"

    if problems:
        printer("FAILED: " + " | ".join(problems))
    elif state == "unknown":
        printer(f"Warning: LSF has no record of job(s) {', '.join(missing)}; cannot tell whether they succeeded.")
    else:
        printer(f"All {len(jobs)} job(s) finished successfully.")
    return {"ok": not problems, "state": state, "problems": problems, "job_ids": [j["job_id"] for j in jobs]}
