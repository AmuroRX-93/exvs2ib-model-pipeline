"""S4 - pure-Python runtime MATL (LTAM v1.6) parser for vsngCharaBasic / vsng* shaders.

KNOWN (verified on AGE-1, Alyzeus, Eclipse-F, Dragon Gundam, Vicious):
  - Runtime LTAM v1.6 structure:
      +0x18: entries_rel (u64), entries_cnt (u64)
      entry (32 B): label_rel (u64), params_rel (u64), params_cnt (u64), shader_rel (u64)
      param (24 B): param_id (u64), data_rel (u64, base=param+8), dtype (u64)
      dtype:
        1  -> float32
        2  -> bool (u32)
        5  -> vec4 (4 x f32)
        7  -> vec4 / UV transform (4 x f32)
        11 -> string (texture path, u64 rel_off -> C-str)
        14 -> sampler (4 x u32)
        17 -> blend state (4 x u32)
        18 -> rasterizer state (4 x u32)
        0  -> vec4 / misc 16 B (4 x f32)
  - Verified EXVS2 texture param_ids:
      0x001e -> basecolor (DiffuseMap)
      0x001f -> metallic  (MetallicMap)
      0x0021 -> emissive  (EmissiveMap)
      0x0024 -> normal    (NormalMap)
      0x002c -> roughness (RoughnessMap)
      0x002d -> ambientocclusion (AmbientOcclusionMap)
      0x005d -> roughnessandmask
      0x0022 / 0x0023 / etc. -> cubemap / damage / 2nd maps
"""
from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .core import Check, Context, Stage, StageReport

TEX_SLOT_NAMES = {
    0x001E: "basecolor",
    0x0169: "basecolor",
    0x001F: "metallic",
    0x016B: "metallic",
    0x0021: "emissive",
    0x0024: "normal",
    0x0025: "cubemap",
    0x0029: "ambientocclusion",
    0x002C: "roughness",
    0x002D: "ambientocclusion",
    0x005D: "roughnessandmask",
}


@dataclass
class RuntimeMaterial:
    label: str
    shader: str
    textures: Dict[str, str] = field(default_factory=dict)     # slot_name -> lowercase tex key
    vectors: Dict[str, Tuple[float, ...]] = field(default_factory=dict)
    floats: Dict[str, float] = field(default_factory=dict)
    bools: Dict[str, bool] = field(default_factory=dict)
    samplers: Dict[str, tuple] = field(default_factory=dict)
    blend: tuple = ()
    raster: tuple = ()
    unknown_dtypes: int = 0


def _cstr(b: bytes, off: int) -> str:
    if off < 0 or off >= len(b):
        return ""
    end = b.find(b"\x00", off)
    return b[off:end].decode("ascii", "replace") if end >= 0 else ""


def parse_runtime_matl(chunk: bytes) -> List[RuntimeMaterial]:
    if len(chunk) < 0x28 or chunk[16:20] != b"LTAM":
        raise ValueError("not an LTAM chunk")
    e_rel, e_cnt = struct.unpack_from("<QQ", chunk, 0x18)
    eb = 0x18 + e_rel
    mats: List[RuntimeMaterial] = []
    for i in range(e_cnt):
        o = eb + i * 32
        lbl_r, p_r, p_cnt, sh_r = struct.unpack_from("<QQQQ", chunk, o)
        label = _cstr(chunk, o + lbl_r)
        shader = _cstr(chunk, o + 24 + sh_r)
        rm = RuntimeMaterial(label=label, shader=shader)
        pb = o + 8 + p_r
        for j in range(p_cnt):
            po = pb + j * 24
            pid, d_r, dtype = struct.unpack_from("<QQQ", chunk, po)
            dabs = po + 8 + d_r
            pkey = f"0x{pid:04x}"
            if dtype == 1 and dabs + 4 <= len(chunk):
                rm.floats[pkey] = struct.unpack_from("<f", chunk, dabs)[0]
            elif dtype == 2 and dabs + 4 <= len(chunk):
                rm.bools[pkey] = bool(struct.unpack_from("<I", chunk, dabs)[0])
            elif dtype == 3 and dabs + 8 <= len(chunk):
                rm.vectors[pkey] = struct.unpack_from("<2f", chunk, dabs)
            elif dtype == 4 and dabs + 12 <= len(chunk):
                rm.vectors[pkey] = struct.unpack_from("<3f", chunk, dabs)
            elif dtype in (0, 5, 7) and dabs + 16 <= len(chunk):
                rm.vectors[pkey] = struct.unpack_from("<4f", chunk, dabs)
            elif dtype == 11 and dabs + 8 <= len(chunk):
                sr = struct.unpack_from("<Q", chunk, dabs)[0]
                tpath = _cstr(chunk, dabs + sr)
                tkey = os.path.basename(tpath).lower()
                slot = TEX_SLOT_NAMES.get(pid, pkey)
                rm.textures[slot] = tkey
            elif dtype == 14 and dabs + 16 <= len(chunk):
                rm.samplers[pkey] = struct.unpack_from("<4I", chunk, dabs)
            elif dtype == 17 and dabs + 16 <= len(chunk):
                rm.blend = struct.unpack_from("<4I", chunk, dabs)
            elif dtype == 18 and dabs + 16 <= len(chunk):
                rm.raster = struct.unpack_from("<4I", chunk, dabs)
            else:
                rm.unknown_dtypes += 1
        mats.append(rm)
    return mats


class MaterialStage(Stage):
    name, title = "S4", "runtime material + shader"

    def run(self, ctx: Context) -> None:
        cubemaps = ctx.extra.get("cubemaps", {})
        unknown_total = 0
        unresolved = []
        shaders_seen = set()

        for mname in ctx.extra.get("model_order", []):
            rt_bytes = ctx.files[f"{mname}.runtime0.numatb"]
            mats = parse_runtime_matl(rt_bytes)
            ctx.materials[mname] = mats
            for m in mats:
                shaders_seen.add(m.shader)
                unknown_total += m.unknown_dtypes
                for slot, tkey in m.textures.items():
                    if not tkey:
                        continue
                    if tkey not in ctx.textures and tkey not in cubemaps and "share" not in tkey and "default" not in tkey and "black" not in tkey and "white" not in tkey and "dummy" not in tkey:
                        unresolved.append((mname, m.label, slot, tkey))

        ctx.extra["unresolved_texture_refs"] = unresolved
        ctx.extra["shaders_seen"] = sorted(shaders_seen)
        ctx.extra.setdefault("theory", {})["T2_full_parse"] = {
            "ok": unknown_total == 0,
            "detail": f"{sum(len(v) for v in ctx.materials.values())} runtime materials parsed, unknown_dtypes={unknown_total}",
        }
        ctx.extra.setdefault("theory", {})["T4_refs_resolve"] = {
            "ok": len(unresolved) == 0,
            "detail": f"unresolved={len(unresolved)} {unresolved[:3] if unresolved else ''}",
        }
        ctx.extra.setdefault("theory", {})["T6_shader_params"] = {
            "ok": all(s.startswith("vsng") for s in shaders_seen),
            "detail": f"shaders={sorted(shaders_seen)}",
        }

    def verify(self, ctx: Context) -> StageReport:
        t2 = ctx.extra.get("theory", {}).get("T2_full_parse", {})
        t4 = ctx.extra.get("theory", {}).get("T4_refs_resolve", {})
        t6 = ctx.extra.get("theory", {}).get("T6_shader_params", {})
        checks = [
            Check("any_material", bool(ctx.materials), f"{len(ctx.materials)} models"),
            Check("T2_full_parse", bool(t2.get("ok")), t2.get("detail", "")),
            Check("T4_refs_resolve", bool(t4.get("ok")), t4.get("detail", "")),
            Check("T6_shader_params", bool(t6.get("ok")), t6.get("detail", "")),
        ]
        return StageReport(self.name, "PASS" if all(c.ok for c in checks) else "FAIL", checks)
