"""--sync: the command stays alive until the submitted jobs and the jobs they start have ended, and exits 1 on a failure.

The waiting itself (bwait + reading the final job states back) is tested with a fake LSF; the call sites in the CLI are
tested with a mocked bsub and a recorded wait.
"""
import gc
import contextlib
import grp
import io
import os
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import tifffile

from tensorswitch_v2.utils import job_wait
from tensorswitch_v2.utils.job_status import FIELDS

# ---------------------------------------------------------------- the wait itself, with a fake LSF


def row(job_id, name, stat, dependency="-", cpu="50 second(s)", exit_code="-"):
    return "|".join([str(job_id), name, stat, exit_code, "100 second(s)", cpu, "100 Mbytes", "-", "-", dependency])


class FakeLsf:
    """bwait and bjobs; `states` is a list of tables (one per bwait call) of job rows."""

    def __init__(self, *tables, bwait_error=None):
        self.tables = list(tables)
        self.calls = []
        self.waits = 0
        self.bwait_error = bwait_error

    def __call__(self, cmd, *a, **k):
        self.calls.append(cmd)
        if cmd[0] == "bwait":
            self.waits += 1
            if self.bwait_error:
                raise self.bwait_error
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        table = self.tables[min(max(self.waits - 1, 0), len(self.tables) - 1)]
        wanted = cmd[len(FIELDS.split()) * 0 + 5:]            # job ids after the -o <fields> argument
        lines = [r for r in table if not wanted or r.split("|")[0] in wanted]
        return SimpleNamespace(returncode=0, stdout="\n".join(lines), stderr="")

    def waited(self):
        return [c[2] for c in self.calls if c[0] == "bwait"]


def run(fake, ids=("1",)):
    said = []
    outcome = job_wait.wait_for_jobs(list(ids), runner=fake, printer=said.append)
    return outcome, said


COORDINATOR = row(1, "tsv2_pyramid_coordinator_x", "DONE")
LEVEL_OK = [row(2, "tsv2_pyramid_x_s1", "DONE", "done(1)"), row(3, "tsv2_pyramid_x_s2", "DONE", "done(1)")]


def test_all_done_is_ok_and_waits_on_the_job_asked_for():
    fake = FakeLsf([COORDINATOR, *LEVEL_OK])
    outcome, said = run(fake)
    assert outcome["ok"] and outcome["state"] == "done" and fake.waited() == ["ended(1)"]
    assert "3 job(s) finished successfully" in said[-1]


def test_a_level_that_failed_makes_the_whole_chain_fail_although_the_coordinator_is_done():
    fake = FakeLsf([COORDINATOR, LEVEL_OK[0], row(3, "tsv2_pyramid_x_s2", "EXIT", "done(1)", exit_code="1")])
    outcome, said = run(fake)
    assert not outcome["ok"] and outcome["state"] == "failed"
    assert "job 3" in outcome["problems"][0] and "failed" in outcome["problems"][0]
    assert said[-1].startswith("FAILED")


def test_a_job_that_never_ran_is_a_failure():
    fake = FakeLsf([COORDINATOR, row(2, "tsv2_pyramid_x_s1", "DONE", "done(1)", cpu="0 second(s)")])
    outcome, _ = run(fake)
    assert not outcome["ok"] and "never ran" in outcome["problems"][0]


def test_the_coordinator_itself_failing_is_a_failure():
    fake = FakeLsf([row(1, "tsv2_pyramid_coordinator_x", "EXIT", exit_code="2")])
    assert not run(fake)[0]["ok"]


def test_a_job_still_running_after_the_first_wait_is_waited_for_again():
    running = [COORDINATOR, row(2, "tsv2_pyramid_x_s1", "RUN", "done(1)")]
    fake = FakeLsf(running, [COORDINATOR, LEVEL_OK[0]])
    outcome, _ = run(fake)
    assert outcome["ok"] and fake.waited() == ["ended(1)", "ended(2)"]


def test_several_jobs_are_waited_for_together():
    fake = FakeLsf([row(10, "tsv2_a", "DONE"), row(11, "tsv2_b", "DONE")])
    outcome, _ = run(fake, ids=["10", "11"])
    assert outcome["ok"] and fake.waited() == ["ended(10) && ended(11)"]


def test_a_job_lsf_no_longer_knows_is_reported_not_failed():
    fake = FakeLsf([])
    outcome, said = run(fake)
    assert outcome["ok"] and outcome["state"] == "unknown" and "no record" in said[-1]


def test_a_missing_bwait_does_not_hang_and_says_so():
    fake = FakeLsf([COORDINATOR], bwait_error=FileNotFoundError("bwait"))
    outcome, said = run(fake)
    assert any("bwait could not be run" in s for s in said) and fake.waits == 1


@pytest.mark.parametrize("ids", [[], [None], ["0"], ["DRY_RUN"]])
def test_nothing_to_wait_for(ids):
    fake = FakeLsf([])
    assert job_wait.wait_for_jobs(ids, runner=fake)["ok"] and fake.calls == []


# ---------------------------------------------------------------- the call sites in the CLI

GROUP = grp.getgrgid(os.getgid()).gr_name


@pytest.fixture
def work():
    path = tempfile.mkdtemp(dir=os.path.expanduser("~"), prefix=".ts_sync_")
    yield path
    gc.collect()                                   # NFS keeps a hidden .nfs file in the folder while a file the test opened is still open; free it first
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def tif(work):
    path = os.path.join(work, "in.tif")
    tifffile.imwrite(path, np.zeros((4, 8, 8), dtype=np.uint8), metadata={"axes": "ZYX"})
    return path


class Recorder:
    def __init__(self, ok=True):
        self.ok, self.calls = ok, []

    def __call__(self, ids, **k):
        self.calls.append(list(ids))
        return {"ok": self.ok, "state": "done" if self.ok else "failed", "problems": [] if self.ok else ["x"], "job_ids": list(ids)}


def cli(argv, recorder):
    from tensorswitch_v2.__main__ import main

    counter = iter(range(2001, 2100))

    def fake_run(cmd, *a, **k):
        if cmd and cmd[0] == "bsub":
            return subprocess.CompletedProcess(cmd, 0, stdout=f"Job <{next(counter)}> is submitted.", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with mock.patch("subprocess.run", side_effect=fake_run), \
            mock.patch("tensorswitch_v2.utils.job_wait.wait_for_jobs", recorder), \
            contextlib.redirect_stdout(io.StringIO()):
        main(argv)


BASE = ["--submit", "-P", GROUP, "--voxel_size", "1,2,3", "--memory", "15", "--wall_time", "0:10", "--cores", "1", "--quiet"]


def test_standard_conversion_waits_for_its_job_only_with_sync(tif, work):
    rec = Recorder()
    cli(["-i", tif, "-o", os.path.join(work, "o.zarr"), *BASE], rec)
    assert rec.calls == []
    cli(["-i", tif, "-o", os.path.join(work, "o2.zarr"), *BASE, "--sync"], rec)
    assert rec.calls == [["2001"]]


def test_a_failed_job_makes_the_command_exit_1(tif, work):
    with pytest.raises(SystemExit) as stop:
        cli(["-i", tif, "-o", os.path.join(work, "o.zarr"), *BASE, "--sync"], Recorder(ok=False))
    assert stop.value.code == 1


def test_convert_with_a_pyramid_waits_for_the_coordinator_not_the_conversion(tif, work):
    rec = Recorder()
    cli(["-i", tif, "-o", os.path.join(work, "o.zarr"), *BASE, "--auto_multiscale", "--sync"], rec)
    assert rec.calls == [["2002"]]           # 2001 is the conversion job, 2002 the pyramid coordinator that waits for it


def test_upsample_waits_for_its_job(work):
    from tensorswitch_v2.__main__ import main

    src = os.path.join(work, "a.tif")
    tifffile.imwrite(src, np.zeros((4, 16, 16), dtype=np.uint8), metadata={"axes": "ZYX"})
    container = os.path.join(work, "a.zarr")
    with contextlib.redirect_stdout(io.StringIO()):
        main(["-i", src, "-o", container, "--voxel_size", "8,8,32", "--voxel_unit", "nanometer", "--quiet"])
    rec = Recorder()
    cli(["--upsample", "-i", os.path.join(container, "raw", "s0"), "-o", os.path.join(work, "iso.zarr"),
         "-P", GROUP, "--submit", "--sync", "--memory", "15", "--wall_time", "0:10", "--cores", "1", "--quiet"], rec)
    assert len(rec.calls) == 1 and rec.calls[0] == ["2001"]
    rec2 = Recorder()
    cli(["--upsample", "-i", os.path.join(container, "raw", "s0"), "-o", os.path.join(work, "iso2.zarr"),
         "-P", GROUP, "--submit", "--memory", "15", "--wall_time", "0:10", "--cores", "1", "--quiet"], rec2)
    assert rec2.calls == []


def test_batch_directory_waits_for_all_submitted_jobs(work):
    from tensorswitch_v2.core import batch as batch_module

    folder = os.path.join(work, "many")
    os.makedirs(folder)
    for i in range(2):
        tifffile.imwrite(os.path.join(folder, f"f{i}.tif"), np.zeros((4, 8, 8), dtype=np.uint8), metadata={"axes": "ZYX"})
    rec = Recorder()
    fake_result = SimpleNamespace(job_ids=["777"])
    with mock.patch.object(batch_module.BatchConverter, "submit_lsf", return_value=fake_result):
        cli(["-i", folder, "-o", os.path.join(work, "outs"), "--submit", "-P", GROUP, "--voxel_size", "1,2,3",
             "--memory", "15", "--wall_time", "0:10", "--cores", "1", "--sync", "--quiet"], rec)
    assert rec.calls == [["777"]]


def test_dry_run_does_not_wait(work):
    from tensorswitch_v2.core import batch as batch_module

    folder = os.path.join(work, "many")
    os.makedirs(folder)
    tifffile.imwrite(os.path.join(folder, "f.tif"), np.zeros((4, 8, 8), dtype=np.uint8), metadata={"axes": "ZYX"})
    rec = Recorder()
    with mock.patch.object(batch_module.BatchConverter, "submit_lsf", return_value=SimpleNamespace(job_ids=["DRY_RUN"])):
        cli(["-i", folder, "-o", os.path.join(work, "outs"), "--submit", "-P", GROUP, "--voxel_size", "1,2,3",
             "--memory", "15", "--wall_time", "0:10", "--cores", "1", "--sync", "--dry_run", "--quiet"], rec)
    assert rec.calls == []


def test_pyramid_only_waits_for_the_coordinator(work):
    from tensorswitch_v2.__main__ import main

    src = os.path.join(work, "p.tif")
    tifffile.imwrite(src, np.zeros((64, 512, 512), dtype=np.uint8), metadata={"axes": "ZYX"})
    container = os.path.join(work, "p.zarr")
    with contextlib.redirect_stdout(io.StringIO()):
        main(["-i", src, "-o", container, "--voxel_size", "8,8,8", "--voxel_unit", "nanometer", "--quiet"])
    rec = Recorder()
    cli(["--input", container, "-o", container, "--auto_multiscale", "-P", GROUP, "--submit", "--sync",
         "--memory", "15", "--wall_time", "0:10", "--cores", "1", "--quiet"], rec)
    assert len(rec.calls) == 1 and len(rec.calls[0]) == 1 and rec.calls[0][0].isdigit()
    rec2 = Recorder()
    cli(["--input", container, "-o", container, "--auto_multiscale", "-P", GROUP, "--submit",
         "--memory", "15", "--wall_time", "0:10", "--cores", "1", "--quiet"], rec2)
    assert rec2.calls == []
