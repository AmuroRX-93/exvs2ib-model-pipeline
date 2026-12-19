"""EXVS2IB standard pipeline - core contracts.

Every stage:
  - reads only from Context (never re-scans raw bytes by magic/regex),
  - writes its products back into Context,
  - returns a StageReport from verify() with hard pass/fail checks.

A stage that is not implemented yet raises NotImplementedError from run();
the pipeline records it as PENDING and stops (no silent fallback, no guessing).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

ARCHIVE = os.environ.get("EXVS2_ARCHIVE", "")
DATA_DIR = os.environ.get("EXVS2_DATA_DIR", "")
TOOLS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OFFSETS_JSON = os.environ.get("EXVS2_OFFSETS_JSON", os.path.join(TOOLS_DIR, "exvs2ib_offsets.json"))
WORK_ROOT = os.environ.get("EXVS2_WORK_DIR", os.path.join(TOOLS_DIR, "work"))  # per-MS intermediate products + reports


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass
class StageReport:
    stage: str
    status: str  # PASS | FAIL | PENDING | ERROR
    checks: List[Check] = field(default_factory=list)
    note: str = ""
    seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "status": self.status,
            "note": self.note,
            "seconds": round(self.seconds, 3),
            "checks": [c.__dict__ for c in self.checks],
        }


@dataclass
class Context:
    """All products flow through here. Keys are documented per stage in README.md."""

    ms_code: str                      # e.g. 033gndage_001gnage1_001
    package_path: str                 # e.g. data/x64/dplcache_release/0x0391FE72.fhm2d
    anim_package_paths: List[str] = field(default_factory=list)
    work_dir: str = ""
    # S1
    raw_package: bytes = b""
    blob: bytes = b""
    directory: Optional[Any] = None   # container.Directory
    # S2
    files: Dict[str, bytes] = field(default_factory=dict)   # logical path -> bytes
    # S3
    meshes: Dict[str, Any] = field(default_factory=dict)    # model name -> mesh.ModelGeometry
    textures: Dict[str, str] = field(default_factory=dict)  # texture name -> png path
    # S4
    materials: Dict[str, Any] = field(default_factory=dict) # model name -> [material.RuntimeMaterial]
    # S5
    assembly: Optional[Any] = None    # assembly.PosedAssembly
    # S6
    export_path: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.work_dir:
            self.work_dir = os.path.join(WORK_ROOT, self.ms_code)
        os.makedirs(self.work_dir, exist_ok=True)


class Stage:
    name = "S?"
    title = ""

    def run(self, ctx: Context) -> None:
        raise NotImplementedError

    def verify(self, ctx: Context) -> StageReport:
        raise NotImplementedError


def run_stages(ctx: Context, stages: List[Stage]) -> List[StageReport]:
    reports: List[StageReport] = []
    for st in stages:
        t0 = time.time()
        try:
            st.run(ctx)
            rep = st.verify(ctx)
        except NotImplementedError as e:
            rep = StageReport(st.name, "PENDING", note=str(e) or "not implemented")
        except Exception as e:  # noqa: BLE001 - report, never hide
            rep = StageReport(st.name, "ERROR", note=f"{type(e).__name__}: {e}")
        rep.seconds = time.time() - t0
        reports.append(rep)
        if rep.status != "PASS":
            break  # hard gate: later stages never run on unverified input
    with open(os.path.join(ctx.work_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump({"ms": ctx.ms_code, "package": ctx.package_path,
                   "reports": [r.to_dict() for r in reports]}, f, ensure_ascii=False, indent=2)
    return reports


def read_archive_member(path: str) -> bytes:
    """Read a member relative path (e.g. 'data/x64/dplcache_release/0x0391FE72.fhm2d').

    Resolution order:
      1. Unpacked directory pointed to by EXVS2_DATA_DIR (or direct filesystem path).
      2. Direct-seek into an uncompressed (Method=Copy, Solid=-) .7z via EXVS2_ARCHIVE + EXVS2_OFFSETS_JSON.
    """
    if DATA_DIR:
        fp = os.path.join(DATA_DIR, path)
        if os.path.isfile(fp):
            with open(fp, "rb") as f:
                return f.read()
    if os.path.isfile(path):
        with open(path, "rb") as f:
            return f.read()
    if ARCHIVE and os.path.isfile(ARCHIVE) and os.path.isfile(OFFSETS_JSON):
        offs = json.load(open(OFFSETS_JSON))
        off, size = offs[path]
        with open(ARCHIVE, "rb") as f:
            f.seek(off)
            return f.read(size)
    raise FileNotFoundError(
        f"Cannot locate '{path}'. Set EXVS2_DATA_DIR to your unpacked EXVS2IB root directory "
        f"(containing data/x64/dplcache_release/*.fhm2d), or set EXVS2_ARCHIVE + EXVS2_OFFSETS_JSON."
    )
