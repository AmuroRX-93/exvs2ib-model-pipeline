"""S6 - acceptance by THEORETICAL VERIFICATION (user decision 2026-12-19: no original-game capture).

"Identical to original" is proven at the data level instead of by pixels. A MS passes only if ALL hold:
  T1 byte coverage   : every byte of the package is owned by a parsed directory entry
                       (directory + data + physics sections, no unexplained gaps)
  T2 full parse      : every file of a known type parsed by a strict reader; unknown fields = 0
  T3 no patching     : no input byte was modified before parsing (raw hash == parsed-from hash)
  T4 refs resolve    : every material texture ref / mesh->material / LDOM->HSEM/LEKS link resolves
                       through the directory (never by chunk order)
  T5 traceable parts : every displayed sub-model has a source clip + Visibility track for the pose preset;
                       every hidden one is hidden by a clip (or has no clip for that action)
  T6 shader params   : every runtime-MATL parameter of vsngCharaBasic is either consumed by the Godot
                       shader or explicitly listed as unused-with-reason
  T7 round trip      : re-serialising the parsed structures reproduces the original bytes (where a writer exists)
Optional human review: render_<view>.png per MS is written for eyeballing; a SIGNED_OFF file records
that the user looked at it. It never replaces T1-T7.
"""
from __future__ import annotations

import os
from typing import Callable, Dict

from .core import Check, Context, Stage, StageReport

# Each theory check reads products from ctx.extra["theory"][<id>] written by the earlier stages:
#   {"ok": bool, "detail": str}. A missing entry means the producing stage did not prove it -> FAIL.
THEORY_CHECKS: Dict[str, str] = {
    "T1_byte_coverage": "S1",
    "T2_full_parse": "S2/S3/S4",
    "T3_no_patching": "S2/S3",
    "T4_refs_resolve": "S2/S4",
    "T5_traceable_parts": "S5",
    "T6_shader_params": "S4",
    "T7_round_trip": "S2",
}


class AcceptanceStage(Stage):
    name, title = "S6", "theoretical verification"

    def run(self, ctx: Context) -> None:
        theory = ctx.extra.get("theory", {})
        missing = [k for k in THEORY_CHECKS if k not in theory]
        if len(missing) == len(THEORY_CHECKS):
            raise NotImplementedError("S6: no stage has produced theory evidence yet")

    def verify(self, ctx: Context) -> StageReport:
        theory = ctx.extra.get("theory", {})
        checks = []
        for key, producer in THEORY_CHECKS.items():
            ev = theory.get(key)
            checks.append(Check(key, bool(ev and ev.get("ok")),
                                (ev or {}).get("detail", f"no evidence from {producer}")))
        review = os.path.join(ctx.work_dir, "SIGNED_OFF")
        note = "human review signed off" if os.path.exists(review) else "human review optional, not signed"
        return StageReport(self.name, "PASS" if all(c.ok for c in checks) else "FAIL", checks, note=note)
