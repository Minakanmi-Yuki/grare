from __future__ import annotations

import os
from pathlib import Path

import pytest

from grare.utils import cpu
from grare.utils.cpu import cgroup_cpu_quota, effective_cpu_count


@pytest.fixture
def cgroup(tmp_path, monkeypatch):
    def local_path(name):
        return tmp_path / Path(name).relative_to("/sys/fs/cgroup")

    monkeypatch.setattr(cpu, "Path", local_path)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    return tmp_path


@pytest.mark.parametrize(("contents", "quota", "workers"), [
    ("250000 100000", 2.5, 2),
    ("50000 100000", 0.5, 1),
    ("900000 100000", 9.0, 8),
    ("max 100000", None, 8),
    ("", None, 8),
    ("not-a-quota", None, 8),
    ("inf 100000", None, 8),
    ("250000 0", None, 8),
])
def test_cgroup_v2(cgroup, contents, quota, workers):
    (cgroup / "cpu.max").write_text(contents)
    assert cgroup_cpu_quota() == quota
    assert effective_cpu_count() == workers


@pytest.mark.parametrize(("quota", "period", "expected"), [
    ("250000", "100000", 2.5), ("-1", "100000", None), ("bad", "100000", None),
    ("250000", "0", None),
])
def test_cgroup_v1(cgroup, quota, period, expected):
    cpu_dir = cgroup / "cpu"
    cpu_dir.mkdir()
    (cpu_dir / "cpu.cfs_quota_us").write_text(quota)
    (cpu_dir / "cpu.cfs_period_us").write_text(period)
    assert cgroup_cpu_quota() == expected


@pytest.mark.parametrize(("host", "expected"), [(5, 5), (None, 1)])
def test_missing_quota_and_affinity_use_host_count(cgroup, monkeypatch, host, expected):
    monkeypatch.delattr(os, "sched_getaffinity")
    monkeypatch.setattr(os, "cpu_count", lambda: host)
    assert effective_cpu_count() == expected


def test_evaluate_default_proc_is_bounded_by_usable_cores() -> None:
    from grare.cli.evaluate import _default_proc

    assert 1 <= _default_proc() <= max(1, effective_cpu_count())


def test_dump_default_workers_is_bounded_by_usable_cores() -> None:
    from grare.cli.dump import _default_workers

    assert 1 <= _default_workers() <= max(1, min(6, effective_cpu_count()))
