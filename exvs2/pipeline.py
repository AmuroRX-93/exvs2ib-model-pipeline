"""CLI: run the gated pipeline for one MS or the 10-MS sample set.

  python3 -m exvs2.pipeline --sample          # run all 10 sample MS, print stage table
  python3 -m exvs2.pipeline --ms 033gndage_001gnage1_001

Batch conversion is deliberately NOT offered until every sample MS passes S6.
"""
from __future__ import annotations

import argparse
import json
import os

from .acceptance import AcceptanceStage
from .assembly import AssemblyStage
from .container import ContainerStage
from .core import TOOLS_DIR, Context, run_stages
from .geometry import GeometryStage, RestoreFilesStage
from .material import MaterialStage

STAGES = [ContainerStage(), RestoreFilesStage(), GeometryStage(), MaterialStage(), AssemblyStage(), AcceptanceStage()]

# 10 sample MS covering every failure class seen so far (package = main body package).
SAMPLES = {
    "033gndage_001gnage1_001": "data/x64/dplcache_release/0x0391FE72.fhm2d",   # standard gundam, BC3
    "033gndage_006farsia_001": "data/x64/dplcache_release/0xF564E1BF.fhm2d",   # female frame, float base
    "067hathmv_002mpnewg_001": "data/x64/dplcache_release/0x17A9A668.fhm2d",   # Alyzeus: purge parts, damage tex
    "027gn00aw_001quanta_001": "data/x64/dplcache_release/0x3802C66C.fhm2d",   # bits, burst body
    "020gnseed_008pstrik_001": "data/x64/dplcache_release/0xCBD42268.fhm2d",   # many stowed weapons
    "018ggundm_002dragon_001": "data/x64/dplcache_release/0xAE64B8FC.fhm2d",   # gold hyper-mode textures
    "034extgun_001execli_001": "data/x64/dplcache_release/0x5D455345.fhm2d",   # big wings
    "654gexvs2_001glshot_001": "data/x64/dplcache_release/0xE3011915.fhm2d",   # heavy armour, colcon materials
    "757buildd_001jeganb_001": "data/x64/dplcache_release/0x607DDD80.fhm2d",   # emicolcon single material
    "059nextgn_003nextgv_001": "data/x64/dplcache_release/0x987886EF.fhm2d",   # dragon body variant
}


def run_one(ms: str, pkg: str):
    ctx = Context(ms_code=ms, package_path=pkg)
    return run_stages(ctx, STAGES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms")
    ap.add_argument("--sample", action="store_true")
    a = ap.parse_args()
    todo = SAMPLES.items() if a.sample else [(a.ms, SAMPLES[a.ms])]
    for ms, pkg in todo:
        reps = run_one(ms, pkg)
        line = "  ".join(f"{r.stage}:{r.status}" for r in reps)
        last = reps[-1]
        print(f"{ms:28s} {line}   <- {last.note or ''}")


if __name__ == "__main__":
    main()
