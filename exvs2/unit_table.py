"""EXVS2IB native master unit resource table (VGT1 @ 0x036B9E67.fhm2d).

Maps every unit's MODEL package hash (e.g. 0x0391FE72) to its exact arcade-native
resource bundle:
    [NUS3_audio, VGT2_param, MSCE_script, MINA_anim, MODEL_pack, EFX_pack]

Eliminates heuristic animation-package scanning for all 1,004 units indexed in VGT1.
"""
from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from typing import Dict, Optional

from . import container
from .core import read_archive_member

VGT1_MEMBER = "data/x64/dplcache_release/0x036B9E67.fhm2d"
VGT1_MAGIC = b"\xa9\xb8\xab\xce"  # 'VGT1' XOR 0xFF


@dataclass(frozen=True)
class UnitResources:
    model_hash: int
    efx_hash: int
    nus3_hash: int
    vgt2_hash: int
    msce_hash: int
    mina_hash: int

    @property
    def mina_path(self) -> str:
        return f"data/x64/dplcache_release/0x{self.mina_hash:08X}.fhm2d"

    @property
    def msce_path(self) -> str:
        return f"data/x64/dplcache_release/0x{self.msce_hash:08X}.fhm2d"

    @property
    def vgt2_path(self) -> str:
        return f"data/x64/dplcache_release/0x{self.vgt2_hash:08X}.fhm2d"


_CACHE: Optional[Dict[int, UnitResources]] = None


def load_unit_table() -> Dict[int, UnitResources]:
    """Parse VGT1 once and return {model_hash: UnitResources}."""
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    table: Dict[int, UnitResources] = {}
    try:
        blob = container.unpack_fhm2(read_archive_member(VGT1_MEMBER))
        voff = blob.find(VGT1_MAGIC)
        if voff >= 0 and voff + 0x20 <= len(blob):
            _magic, _u1, sz, _u2, count, stride = struct.unpack_from("<6I", blob, voff)
            # VGT1 payload (sz bytes) stores playable/base units (count=1004) followed
            # seamlessly by 167 assist/extra unit records of the same 24-byte layout
            # up to voff + sz ((sz - 0x28) // 24 = 1,171 total records).
            full_count = max(count, (sz - 0x28) // stride) if stride == 24 and sz >= 0x28 else count
            if stride == 24 and full_count > 0:
                base = voff + 0x28
                for i in range(full_count):
                    off = base + i * 24
                    if off + 24 > min(len(blob), voff + sz):
                        break
                    rec = struct.unpack_from("<6I", blob, off)
                    if rec[0] != 0:
                        table[rec[0]] = UnitResources(*rec)
    except Exception:
        pass
    _CACHE = table
    return table


def lookup_by_model_path(package_path: str) -> Optional[UnitResources]:
    """Resolve a MODEL .fhm2d path (e.g. '.../0x0391FE72.fhm2d') via VGT1."""
    if not package_path:
        return None
    m = re.search(r"0x([0-9A-Fa-f]{8})\.fhm2d", os.path.basename(package_path))
    if not m:
        return None
    h = int(m.group(1), 16)
    return load_unit_table().get(h)
