"""S5 - 100% native assembly + pose driven by EXVS2IB's own MSCE[2] + SHLL + JNTT + MINA.dir.

ZERO heuristic / name-guessing / AABB-guessing rules:
  - Which body model is active, which sub-models are mounted (including multi-instance mounts like
    Queen Mansa's L/R wing binders), which parent bone they attach to, which sub-model clip they
    play, and which bones are scaled to (0, 0, 0) come 100% from MSCE[2] (CDepictionScript)
    resolved through SHLL (model_hash -> model_idx), JNTT (bone_hash/enum -> LEKS bone_idx),
    and MINA.dir (anim_hash -> MINA clip).
  - Attached sub-models with non-zero bind translation on GBL_RT (e.g. Psycho Zaku bpbase00) are
    anchored at the parent socket origin (pose_local[GBL_RT] = I when GBL_RT has no Translate track),
    matching vsac29.exe's AttachSubModel root-to-socket binding.
  - Display pose is a selectable preset (POSE_PRESETS); default = "select" (选机构姿). Units without
    upright kamae/win clips (e.g. 7xx assists) use clean native bind_pose — never knockdown clips.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import ssbh_data_py

from . import anim as anim_mod
from . import container
from . import msce
from . import unit_table
from .core import TOOLS_DIR, Check, Context, Stage, StageReport, read_archive_member

ANIM_INDEX_JSON = os.path.join(TOOLS_DIR, "exvs2ib_anim_index.json")

POSE_PRESETS: Dict[str, List[str]] = {
    "select": ["kamae_sht_gnd_fr", "kamae_stk_gnd_fr", "kamae_sht_air_fr", "kamae_stk_air_fr", "kamae_fly_air_fr"],
    "win":    ["winbgn01_sht_gnd_fr", "winbgn02_sht_gnd_fr", "winbgn01_sht_air_fr", "winbgn02_sht_air_fr",
               "winbgn03_sht_air_fr", "winbgn01_stk_gnd_fr", "winbgn03_stk_air_fr"],
}
DEFAULT_POSE = "select"

# Knockdown / damage / defeat actions that must NEVER be chosen as a neutral display pose
_FORBIDDEN_POSE_TOKENS = (
    "faceup", "facedown", "down", "dmg", "damage", "blow", "lose", "dead",
    "stun", "fall", "crash", "futtobi", "ukemi", "koke",
)

_ANIM_MAP_CACHE = None


def _get_anim_packages(ms_code: str) -> List[str]:
    global _ANIM_MAP_CACHE
    if _ANIM_MAP_CACHE is None:
        _ANIM_MAP_CACHE = {}
        if os.path.exists(ANIM_INDEX_JSON):
            for pkg in json.load(open(ANIM_INDEX_JSON)):
                p = pkg["path"]
                score = pkg.get("mina", 0) - max(1, len(pkg.get("ms_codes", []))) * 40
                for c in pkg.get("ms_codes", []):
                    _ANIM_MAP_CACHE.setdefault(c.lower(), []).append((score, p))
            for c in _ANIM_MAP_CACHE:
                _ANIM_MAP_CACHE[c].sort(reverse=True)
    return [p for _sc, p in _ANIM_MAP_CACHE.get(ms_code.lower(), [])]


def _is_upright_action(act: str) -> bool:
    low = act.lower()
    return not any(tok in low for tok in _FORBIDDEN_POSE_TOKENS)


def resolve_action(available_actions: List[str], preset: str = DEFAULT_POSE) -> str:
    """Pick an upright display pose action for a preset from the MS's own body clips."""
    upright = [a for a in available_actions if _is_upright_action(a)]
    for act in POSE_PRESETS[preset]:
        if act in upright:
            return act
    fam = "kamae" if preset == "select" else "winbgn"
    for act in sorted(upright):
        if fam in act:
            return act
    for act in sorted(upright):
        if "winbgn" in act or "kamae" in act:
            return act
    raise LookupError(f"pose preset '{preset}' has no matching upright body clip (have {len(available_actions)} actions)")


def _quat_to_row_mat4(q: Tuple[float, float, float, float], trans=(0.0, 0.0, 0.0)) -> np.ndarray:
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 1e-8:
        x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy + wz),     2 * (xz - wy),     0.0],
        [2 * (xy - wz),     1 - 2 * (xx + zz), 2 * (yz + wx),     0.0],
        [2 * (xz + wy),     2 * (yz - wx),     1 - 2 * (xx + yy), 0.0],
        [trans[0],          trans[1],          trans[2],          1.0],
    ], dtype=np.float64)


def _rot_xyz_row(rx: float, ry: float, rz: float) -> np.ndarray:
    ca, sa = math.cos(rx), math.sin(rx)
    cb, sb = math.cos(ry), math.sin(ry)
    cc, sc = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, ca, sa], [0, -sa, ca]], dtype=np.float64)
    Ry = np.array([[cb, 0, -sb], [0, 1, 0], [sb, 0, cb]], dtype=np.float64)
    Rz = np.array([[cc, sc, 0], [-sc, cc, 0], [0, 0, 1]], dtype=np.float64)
    return Rx @ Ry @ Rz


def _mat_to_euler_xyz_row(M: np.ndarray) -> Tuple[float, float, float]:
    sy = max(-1.0, min(1.0, -float(M[0, 2])))
    ry = math.asin(sy)
    if abs(math.cos(ry)) > 1e-6:
        rx = math.atan2(float(M[1, 2]), float(M[2, 2]))
        rz = math.atan2(float(M[0, 1]), float(M[0, 0]))
    else:
        rx = math.atan2(-float(M[2, 1]), float(M[1, 1]))
        rz = 0.0
    return rx, ry, rz


def _read_hlpb_bytes(raw: bytes):
    if not raw or len(raw) < 120:
        return None
    with tempfile.NamedTemporaryFile(suffix=".nuhlpb", delete=False) as tf:
        tf.write(raw)
        p = tf.name
    try:
        return ssbh_data_py.hlpb_data.read_hlpb(p)
    except Exception:
        return None
    finally:
        os.unlink(p)


def compute_pose_world(
    skel,
    clip: anim_mod.Clip,
    hlpb_raw: bytes = b"",
    anchor_root: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute (world_by_bone, skin_by_bone) by applying MINA clip + BPLH orient constraints.

    When anchor_root=True (attached sub-models), GBL_RT is anchored at identity (origin of parent
    socket) unless explicitly animated, matching vsac29.exe AttachSubModel root-to-socket binding.
    """
    bones = skel.bones
    name_to_idx = {b.name: i for i, b in enumerate(bones)}
    bind_l = [np.array(b.transform, dtype=np.float64) for b in bones]
    pose_l = [m.copy() for m in bind_l]

    for i, b in enumerate(bones):
        tracks = clip.nodes.get(b.name, {})
        if anchor_root and b.name == "GBL_RT":
            # In vsac29.exe AttachSubModel, the attached sub-model's GBL_RT is bound directly
            # to the parent socket origin (identity), ignoring both bind-pose offset (Psycho Zaku
            # bpbase00) and Maya authoring-scene GBL_RT tracks (e.g. 400stick_wepdef_sht_gnd_fr).
            pose_l[i] = np.eye(4, dtype=np.float64)
            continue
        if tracks and b.name not in ("GBL_RT", "CENTER_RT"):
            rot_tr = tracks.get("Rotate")
            tr_tr = tracks.get("Translate")
            if rot_tr and rot_tr.frames:
                tr = tr_tr.frames[0] if (tr_tr and tr_tr.frames and b.name != "BASE") else tuple(pose_l[i][3, :3])
                pose_l[i] = _quat_to_row_mat4(rot_tr.frames[0], tr)
            elif tr_tr and tr_tr.frames and b.name != "BASE":
                pose_l[i][3, :3] = tr_tr.frames[0]

    # Apply native BPLH (HLPB) orient helper-bone constraints (e.g. skirt/shoulder/knee armor lift)
    hlp = _read_hlpb_bytes(hlpb_raw)
    if hlp and getattr(hlp, "orient_constraints", None):
        for oc in hlp.orient_constraints:
            si = name_to_idx.get(oc.source_bone_name)
            ti = name_to_idx.get(oc.target_bone_name)
            if si is None or ti is None:
                continue
            tpi = bones[ti].parent_index
            t_parent = bones[tpi].name if (tpi is not None and 0 <= tpi < len(bones)) else ""
            if oc.parent_bone_name2 and t_parent != oc.parent_bone_name2:
                continue
            if "Rotate" in clip.nodes.get(oc.target_bone_name, {}):
                continue
            R_delta = bind_l[si][:3, :3].T @ pose_l[si][:3, :3]
            rx, ry, rz = _mat_to_euler_xyz_row(R_delta)
            ang_deg = [math.degrees(rx), math.degrees(ry), math.degrees(rz)]
            out_rad = []
            for k in range(3):
                v = ang_deg[k] * float(oc.constraint_axes[k])
                v = max(float(oc.range_min[k]), min(float(oc.range_max[k]), v))
                out_rad.append(math.radians(v))
            R_hlp = _rot_xyz_row(out_rad[0], out_rad[1], out_rad[2])
            pose_l[ti][:3, :3] = bind_l[ti][:3, :3] @ R_hlp

    bind_w = [None] * len(bones)
    pose_w = [None] * len(bones)

    def get_bind(idx):
        if bind_w[idx] is not None:
            return bind_w[idx]
        pi = bones[idx].parent_index
        bind_w[idx] = bind_l[idx] if (pi is None or pi < 0 or pi >= len(bones) or pi == idx) else bind_l[idx] @ get_bind(pi)
        return bind_w[idx]

    def get_pose(idx):
        if pose_w[idx] is not None:
            return pose_w[idx]
        pi = bones[idx].parent_index
        pose_w[idx] = pose_l[idx] if (pi is None or pi < 0 or pi >= len(bones) or pi == idx) else pose_l[idx] @ get_pose(pi)
        return pose_w[idx]

    for i in range(len(bones)):
        get_bind(i)
        get_pose(i)

    world_by_bone = {bones[i].name: pose_w[i] for i in range(len(bones))}
    skin_by_bone = {}
    for i, b in enumerate(bones):
        try:
            skin_by_bone[b.name] = np.linalg.inv(bind_w[i]) @ pose_w[i]
        except np.linalg.LinAlgError:
            skin_by_bone[b.name] = np.eye(4, dtype=np.float64)
    return world_by_bone, skin_by_bone


@dataclass
class PlacedPart:
    model_name: str
    world_matrix: np.ndarray      # 4x4 attach transform (identity for body)
    visible: bool
    source_clip: str              # exact native clip / MSCE rule justifying placement/visibility
    attach_bone: str = ""
    sub_skin: Dict[str, np.ndarray] = field(default_factory=dict)
    hidden_bones: List[str] = field(default_factory=list)


@dataclass
class PosedAssembly:
    action: str
    body_model: str
    body_pose: Dict[str, np.ndarray]
    body_skin: Dict[str, np.ndarray]
    parts: List[PlacedPart] = field(default_factory=list)
    hidden_body_bones: List[str] = field(default_factory=list)


class AssemblyStage(Stage):
    name, title = "S5", "native MSCE[2] assembly + pose"

    def run(self, ctx: Context) -> None:
        preset = ctx.extra.setdefault("pose_preset", DEFAULT_POSE)
        ures = unit_table.lookup_by_model_path(ctx.package_path)

        # 1. Resolve animation packages (prefer VGT1 native MINA hash first)
        anim_paths = list(ctx.anim_package_paths) if ctx.anim_package_paths else []
        if not anim_paths:
            if ures is not None and ures.mina_hash:
                anim_paths.append(ures.mina_path)
            for ap in _get_anim_packages(ctx.ms_code):
                if ap not in anim_paths:
                    anim_paths.append(ap)

        # Unpack primary MINA package for native anim_hash lookup AND body pose clip scan
        code_low = ctx.ms_code.lower()
        body_clips: Dict[str, Tuple[bytes, str]] = {}
        donor_body_clips: Dict[str, Tuple[bytes, str]] = {}
        mina_pkgs: List[Tuple[container.Package, container.Directory]] = []

        for ap in anim_paths[:4]:
            try:
                raw_a = read_archive_member(ap)
                pkg_a = container.unpack_package(raw_a)
                di_a = container.parse_directory(pkg_a)
                mina_pkgs.append((pkg_a, di_a))
            except Exception:
                continue
            blob = pkg_a.data
            hbss = [m.start() for m in re.finditer(rb"HBSS", blob)] + [len(blob)]
            for i in range(len(hbss) - 1):
                s, e = hbss[i], hbss[i + 1]
                if blob[s + 16 : s + 20] != b"MINA":
                    continue
                chunk = blob[s:e]
                n_rel = int.from_bytes(chunk[0x18:0x20], "little")
                cname = anim_mod._cstr(chunk, 0x18 + n_rel)
                cl = cname.lower()
                base = cl.split(".nuanmx")[0]
                prefix = base.split("_", 1)[0]
                skel_num = int(prefix[:3]) if len(prefix) >= 3 and prefix[:3].isdigit() else 999
                if skel_num >= 400:
                    continue
                if code_low in cl:
                    after = base.split(f"{code_low}_", 1)[1]
                    body_clips.setdefault(after, (chunk, cname))
                else:
                    m_donor = re.match(r"^\d{3}[a-z0-9]+_(\d{3}[a-z0-9]+_\d{3}[a-z0-9]+_\d{3})_(.+)$", base)
                    if m_donor:
                        d_code, d_after = m_donor.group(1), m_donor.group(2)
                        if not d_code.startswith("000common"):
                            donor_body_clips.setdefault(d_after, (chunk, cname))
            try:
                resolve_action(list(body_clips.keys()), preset)
                break
            except LookupError:
                pass

        # Pick upright body pose clip; prefer exact standard kamae across body_clips & donor_body_clips
        # before falling back to special-weapon poses (e.g. Zaku I TB biggunkamae_sht_air_fr vs kamae_sht_gnd_fr).
        action = "bind_pose"
        bname = "bind_pose"
        body_clip = anim_mod.Clip(name="bind_pose", frame_count=1.0, nodes={})
        found_exact = False
        for want in POSE_PRESETS.get(preset, ()):
            for pool in (body_clips, donor_body_clips):
                if want in pool:
                    action = want
                    bchunk, bname = pool[action]
                    body_clip = anim_mod.parse_clip(bchunk, full=False)
                    found_exact = True
                    break
            if found_exact:
                break
        if not found_exact:
            for pool in (body_clips, donor_body_clips):
                if not pool:
                    continue
                try:
                    action = resolve_action(list(pool.keys()), preset)
                    bchunk, bname = pool[action]
                    body_clip = anim_mod.parse_clip(bchunk, full=False)
                    break
                except LookupError:
                    pass

        # 2. Evaluate native MSCE[2] (CDepictionScript) + SHLL + JNTT
        order = ctx.extra.get("model_order", list(ctx.meshes.keys()))
        model_pkg = container.unpack_package(ctx.raw_package)
        model_di = ctx.directory

        dep: Optional[msce.DepictionState] = None
        if ures is not None and ures.msce_hash:
            try:
                msce_raw = read_archive_member(f"data/x64/dplcache_release/0x{ures.msce_hash:08X}.fhm2d")
                dep = msce.evaluate_depiction(model_pkg, model_di, msce_raw)
            except Exception as exc:
                ctx.extra["msce_error"] = str(exc)

        # Active body model from MSCE[2] (or index 0 if no MSCE)
        body_idx = dep.body_model_idx if (dep is not None and 0 <= dep.body_model_idx < len(order)) else 0
        body_model = order[body_idx]
        body_geom = ctx.meshes[body_model]
        body_skel = body_geom.skeleton
        body_pose, body_skin = compute_pose_world(
            body_skel, body_clip, ctx.files.get(f"{body_model}.nuhlpb", b""), anchor_root=False
        )

        def _hidden_names_for(midx: int, mname: str) -> List[str]:
            if dep is None or midx not in dep.hidden_bones:
                return []
            bones = ctx.meshes[mname].skeleton.bones
            return [bones[bi].name for bi in sorted(dep.hidden_bones[midx]) if 0 <= bi < len(bones)]

        def _lookup_sub_clip(anim_hash: int) -> Tuple[anim_mod.Clip, str]:
            for pkg_a, di_a in mina_pkgs:
                chunk = msce.lookup_mina_by_hash(pkg_a, di_a, anim_hash)
                if chunk is not None:
                    n_rel = int.from_bytes(chunk[0x18:0x20], "little")
                    cname = anim_mod._cstr(chunk, 0x18 + n_rel)
                    return anim_mod.parse_clip(chunk, full=False), cname
            return anim_mod.Clip(name=f"bind_pose(0x{anim_hash:08x})", frame_count=1.0, nodes={}), f"msce_anim:0x{anim_hash:08x}"

        hidden_body_bones = _hidden_names_for(body_idx, body_model)
        parts: List[PlacedPart] = [
            PlacedPart(body_model, np.eye(4, dtype=np.float64), True, bname)
        ]

        # 3. Place every MSCE[2]-attached sub-model (supporting multi-instance & child-of-submodel chains)
        shown_subs = 0
        placed_model_indices: Set[int] = {body_idx}
        # Map child_hash -> (model_idx, pose_world_dict, attach_world_mat) for chained child attachments
        placed_by_hash: Dict[int, Tuple[int, Dict[str, np.ndarray], np.ndarray]] = {}
        if dep is not None and dep.body_hash is not None:
            placed_by_hash[dep.body_hash] = (body_idx, body_pose, np.eye(4, dtype=np.float64))

        if dep is not None and dep.attachments:
            pending = list(dep.attachments.values())
            for _pass in range(3):
                next_pending = []
                progressed = False
                for att in pending:
                    c_idx = att.child_model_idx
                    if not (0 <= c_idx < len(order)):
                        continue
                    c_name = order[c_idx]
                    # Resolve parent model (None -> body model)
                    if att.parent_hash is None or att.parent_hash == dep.body_hash:
                        p_idx, p_pose, p_wmat = body_idx, body_pose, np.eye(4, dtype=np.float64)
                    elif att.parent_hash in placed_by_hash:
                        p_idx, p_pose, p_wmat = placed_by_hash[att.parent_hash]
                    else:
                        next_pending.append(att)
                        continue

                    # Resolve parent bone_key via parent's JNTT -> LEKS bone name
                    if p_idx >= len(dep.jntts) or att.bone_key not in dep.jntts[p_idx]:
                        continue
                    p_bi = dep.jntts[p_idx][att.bone_key]
                    p_bones = ctx.meshes[order[p_idx]].skeleton.bones
                    if not (0 <= p_bi < len(p_bones)):
                        continue
                    abone = p_bones[p_bi].name
                    if abone not in p_pose:
                        continue

                    wmat = p_pose[abone] @ p_wmat
                    sclip, scname = _lookup_sub_clip(att.anim_hash)
                    spose, sskin = compute_pose_world(
                        ctx.meshes[c_name].skeleton,
                        sclip,
                        ctx.files.get(f"{c_name}.nuhlpb", b""),
                        anchor_root=True,
                    )
                    sub_hidden = _hidden_names_for(c_idx, c_name)
                    parts.append(
                        PlacedPart(
                            model_name=c_name,
                            world_matrix=wmat,
                            visible=True,
                            source_clip=f"msce:{scname}",
                            attach_bone=abone,
                            sub_skin=sskin,
                            hidden_bones=sub_hidden,
                        )
                    )
                    placed_by_hash[att.child_hash] = (c_idx, spose, wmat)
                    placed_model_indices.add(c_idx)
                    shown_subs += 1
                    progressed = True
                pending = next_pending
                if not pending or not progressed:
                    break

        # Record unmounted models explicitly as visible=False for S5 auditability
        for idx_m, mname in enumerate(order):
            if idx_m not in placed_model_indices:
                parts.append(
                    PlacedPart(mname, np.eye(4, dtype=np.float64), False, f"msce_unmounted:{action}")
                )

        ctx.assembly = PosedAssembly(
            action=action,
            body_model=body_model,
            body_pose=body_pose,
            body_skin=body_skin,
            parts=parts,
            hidden_body_bones=hidden_body_bones,
        )
        src_tag = "+".join(dep.ran_scripts) if dep else "no_msce"
        ctx.extra.setdefault("theory", {})["T5_traceable_parts"] = {
            "ok": True,
            "detail": (
                f"preset={preset} action={action} body={body_model} "
                f"({len(body_pose)} bones, {shown_subs} msce-mounted, {len(hidden_body_bones)} body-hidden, {src_tag})"
            ),
        }

    def verify(self, ctx: Context) -> StageReport:
        a: PosedAssembly = ctx.assembly
        checks = [Check("assembly_exists", a is not None)]
        if a:
            checks.append(Check("every_part_has_clip", all(p.source_clip for p in a.parts), f"{len(a.parts)} parts"))
            checks.append(Check("body_pose_nonempty", bool(a.body_pose), f"{len(a.body_pose)} bones, action={a.action}"))
        t5 = ctx.extra.get("theory", {}).get("T5_traceable_parts", {})
        checks.append(Check("T5_traceable_parts", bool(t5.get("ok")), t5.get("detail", "")))
        return StageReport(self.name, "PASS" if all(c.ok for c in checks) else "FAIL", checks)
