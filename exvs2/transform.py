"""EXVS2IB native MS <-> MA transformation clip builder.

Driven 100% by original arcade assets:
  - Secondary transform body LDOM/HSEM/LEKS inside the same MODEL.fhm2d
    (e.g. *_body_wave, *_body_trans, *_body_tr, *_body_tf, *_body_gabtr, *_body_dragon).
  - Exact multi-frame MINA v1.2 transform animation clip resolved from VGT1's
    native MINA package and decoded via vsac29.exe's nu::DecompressCurve::Decompress
    DCT-IV residual codec (tools/exvs2/anim.py).

Exports into the Museum's standard ac6_mechanisms.gd format:
  - Bone 0 ("MS_STATIC_ROOT"): holds the MSCE[2]-assembled body_normal + weapons in kamae stance.
    Visible (scale=1) in display_pose; hidden (scale=0) during transformation clips.
  - Bones 1..K: native LEKS skeleton of the transform body.
    Hidden (scale=0) in display_pose; animated across frames 0..N-1 in mechanism_clips.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import anim as anim_mod
from . import assembly as asm_mod
from . import container
from . import unit_table
from .core import Context, read_archive_member

TR_BODY_RE = re.compile(r"_body_(wave|trans|tr|tf|gabtr|ma|bird|flight|dragon)$", re.I)


@dataclass
class TransformPlan:
    tr_body_name: str
    clip_fwd: anim_mod.Clip
    clip_rev: Optional[anim_mod.Clip]
    max_frame_fwd: int
    max_frame_rev: int
    bone_names: List[str]
    rest_t12: List[List[float]]       # exhibit-space bind world matrices for bones 0..K (0 = MS_STATIC_ROOT)
    display_t12: List[List[float]]    # bone 0 = identity, bones 1..K = zero-scale (hidden)
    fwd_frames: List[List[List[float]]]  # [frame][bone][12 floats]
    rev_frames: List[List[List[float]]]
    label_fwd: str
    label_rev: str


def _row_mat_to_godot_t12(m: np.ndarray) -> List[float]:
    """Conjugate row-vector 4x4 matrix by R_y(180)=diag(-1,1,-1,1) into Godot Transform3D 12-float list."""
    s = (-1.0, 1.0, -1.0, 1.0)
    return [
        float(m[0, 0] * s[0] * s[0]), float(m[0, 1] * s[0] * s[1]), float(m[0, 2] * s[0] * s[2]),
        float(m[1, 0] * s[1] * s[0]), float(m[1, 1] * s[1] * s[1]), float(m[1, 2] * s[1] * s[2]),
        float(m[2, 0] * s[2] * s[0]), float(m[2, 1] * s[2] * s[1]), float(m[2, 2] * s[2] * s[2]),
        float(m[3, 0] * s[0]),        float(m[3, 1] * s[1]),        float(m[3, 2] * s[2]),
    ]


_IDENT_T12: List[float] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
_ZERO_T12: List[float] = [0.0] * 12


def _eval_skel_world_at_frame(skel, clip: anim_mod.Clip, frame_t: float) -> List[np.ndarray]:
    """Evaluate all LEKS bone world matrices at continuous frame_t using full MINA v1.2 tracks."""
    bones = skel.bones
    bind_l = [np.array(b.transform, dtype=np.float64) for b in bones]
    pose_l = [m.copy() for m in bind_l]

    for i, b in enumerate(bones):
        tracks = clip.nodes.get(b.name, {})
        if not tracks or b.name in ("GBL_RT", "CENTER_RT"):
            continue
        rot_tr = tracks.get("Rotate")
        tr_tr = tracks.get("Translate")
        sc_tr = tracks.get("Scale")

        q = anim_mod.sample_track(rot_tr, frame_t) if rot_tr else None
        t = anim_mod.sample_track(tr_tr, frame_t) if tr_tr else None
        s = anim_mod.sample_track(sc_tr, frame_t) if sc_tr else None

        if q is not None:
            trans = t if t is not None else (float(bind_l[i][3, 0]), float(bind_l[i][3, 1]), float(bind_l[i][3, 2]))
            m = asm_mod._quat_to_row_mat4(q, trans)
        else:
            m = bind_l[i].copy()
            if t is not None:
                m[3, 0], m[3, 1], m[3, 2] = t[0], t[1], t[2]
        if s is not None:
            m[0, :3] *= s[0]
            m[1, :3] *= s[1]
            m[2, :3] *= s[2]
        pose_l[i] = m

    world: List[Optional[np.ndarray]] = [None] * len(bones)

    def get_w(idx: int) -> np.ndarray:
        if world[idx] is not None:
            return world[idx]  # type: ignore[return-value]
        p = bones[idx].parent_index
        if p is None or p < 0 or p >= len(bones) or p == idx:
            world[idx] = pose_l[idx]
        else:
            world[idx] = pose_l[idx] @ get_w(p)
        return world[idx]  # type: ignore[return-value]

    return [get_w(i) for i in range(len(bones))]


def _compute_bind_world(skel) -> List[np.ndarray]:
    bones = skel.bones
    bind_l = [np.array(b.transform, dtype=np.float64) for b in bones]
    world: List[Optional[np.ndarray]] = [None] * len(bones)

    def get_w(idx: int) -> np.ndarray:
        if world[idx] is not None:
            return world[idx]  # type: ignore[return-value]
        p = bones[idx].parent_index
        if p is None or p < 0 or p >= len(bones) or p == idx:
            world[idx] = bind_l[idx]
        else:
            world[idx] = bind_l[idx] @ get_w(p)
        return world[idx]  # type: ignore[return-value]

    return [get_w(i) for i in range(len(bones))]


def _clip_max_kf(clip: anim_mod.Clip) -> int:
    mk = 0
    for trs in clip.nodes.values():
        for tr in trs.values():
            if not tr.frames:
                continue
            k = max(tr.key_frames) if tr.key_frames else (len(tr.frames) - 1)
            if k > mk:
                mk = k
    return mk


def _score_fwd_clip(name: str, max_kf: int) -> int:
    nl = name.lower()
    if max_kf < 5:
        return -1000
    score = 0
    # Prefer canonical MS -> MA forward clips (kamaesht2wav, kamaesht2gfo, kamaesht2neo, kamaesht2ma, etc.)
    if "kamaesht2" in nl or "kamae2" in nl:
        score += 200
    if any(k in nl for k in ("2wav", "2gfo", "2neo", "2ma_", "2hma", "2gma", "2mma", "2uma", "2ama", "2fly", "2dbs", "2doragon", "2strnm")):
        score += 120
    # Penalize reverse/return (*rr_, *ro_, *wrv, 2kam, 2sht) or attack/roll clips when picking forward MS -> MA
    if re.search(r"2[a-z]+(rr|ro|rv)_", nl) or any(k in nl for k in ("2kam", "2sht", "roll", "attack", "step", "kyujyosho", "tks")):
        score -= 180
    if "sht_air_fr" in nl or "stk_air_fr" in nl or "sht_gnd_fr" in nl or "fly_air_fr" in nl:
        score += 40
    if 10 <= max_kf <= 36:
        score += 30
    return score


def _score_rev_clip(name: str, max_kf: int) -> int:
    nl = name.lower()
    if max_kf < 5:
        return -1000
    if any(k in nl for k in ("2kam", "2sht", "wav2kamae", "fly2sht")):
        return 200 + (30 if 10 <= max_kf <= 40 else 0)
    return -1000


def build_transform_plan(ctx: Context) -> Optional[TransformPlan]:
    """Detect if ctx has a native EXVS2IB transform body + multi-frame MINA clip and build TransformPlan."""
    tr_bodies = [m for m in ctx.meshes if TR_BODY_RE.search(m)]
    if not tr_bodies:
        return None
    tb = tr_bodies[0]
    geom = ctx.meshes.get(tb)
    if geom is None or geom.skeleton is None or not geom.submeshes:
        return None
    skel = geom.skeleton
    sk_set = {b.name for b in skel.bones}
    if len(sk_set) < 5:
        return None

    ur = unit_table.lookup_by_model_path(ctx.package_path)
    if not ur or not ur.mina_hash:
        return None
    try:
        mpkg = container.unpack_package(read_archive_member(ur.mina_path))
    except Exception:
        return None

    best_fwd: Optional[Tuple[int, int, anim_mod.Clip]] = None
    best_rev: Optional[Tuple[int, int, anim_mod.Clip]] = None

    for _sec, off, sz in mpkg.streams:
        chunk = mpkg.data[off : off + sz]
        if len(chunk) <= 0x20 or chunk[0x10:0x14] != b"MINA":
            continue
        try:
            c0 = anim_mod.parse_clip(chunk, full=False)
        except Exception:
            continue
        ov = len(sk_set & set(c0.nodes.keys()))
        if ov < max(8, int(len(sk_set) * 0.45)):
            continue
        # Decode full frames only for matching transform-skeleton clips
        try:
            cf = anim_mod.parse_clip(chunk, full=True)
        except Exception:
            continue
        mk = _clip_max_kf(cf)
        if mk < 5:
            continue
        sf = _score_fwd_clip(cf.name, mk)
        if sf > 0 and (best_fwd is None or sf > best_fwd[0]):
            best_fwd = (sf, mk, cf)
        sr = _score_rev_clip(cf.name, mk)
        if sr > 0 and (best_rev is None or sr > best_rev[0]):
            best_rev = (sr, mk, cf)

    if best_fwd is None:
        return None

    _, mf_fwd, clip_fwd = best_fwd
    clip_rev = best_rev[2] if best_rev else None
    mf_rev = best_rev[1] if best_rev else mf_fwd

    bind_world = _compute_bind_world(skel)
    bone_names = ["MS_STATIC_ROOT"] + [b.name for b in skel.bones]
    rest_t12 = [_IDENT_T12] + [_row_mat_to_godot_t12(m) for m in bind_world]
    display_t12 = [_IDENT_T12] + [_ZERO_T12 for _ in skel.bones]

    fwd_frames: List[List[List[float]]] = []
    for fi in range(mf_fwd + 1):
        wm = _eval_skel_world_at_frame(skel, clip_fwd, float(fi))
        fwd_frames.append([_ZERO_T12] + [_row_mat_to_godot_t12(m) for m in wm])

    if clip_rev is not None:
        rev_frames: List[List[List[float]]] = []
        for fi in range(mf_rev + 1):
            wm = _eval_skel_world_at_frame(skel, clip_rev, float(fi))
            rev_frames.append([_ZERO_T12] + [_row_mat_to_godot_t12(m) for m in wm])
    else:
        rev_frames = list(reversed(fwd_frames))

    tb_low = tb.lower()
    if tb_low.endswith("_body_wave"):
        ma_label = "穿波机 (MA)"
    elif tb_low.endswith("_body_dragon"):
        ma_label = "龙形态 (MA)"
    else:
        ma_label = "MA 形态"

    return TransformPlan(
        tr_body_name=tb,
        clip_fwd=clip_fwd,
        clip_rev=clip_rev,
        max_frame_fwd=mf_fwd,
        max_frame_rev=mf_rev,
        bone_names=bone_names,
        rest_t12=rest_t12,
        display_t12=display_t12,
        fwd_frames=fwd_frames,
        rev_frames=rev_frames,
        label_fwd=f"变形：MS → {ma_label}",
        label_rev=f"变形：{ma_label} → MS",
    )
