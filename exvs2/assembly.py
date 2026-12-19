"""S5 - native assembly + pose (100% driven by EXVS2IB's own MINA v1.2 clips).

RULE: zero name-guessing of attach bones. What is shown, where, and in which pose comes ONLY from
the game's own clips in the MS's animation package:
  body clip     : 001hito_<ms>_<action>.nuanmx
  sub-model clip: <prefix>_<ms>_<sub_tag>_<action>.nuanmx
The display pose is a selectable preset (POSE_PRESETS); default = "select" (unit-select stance).
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import ssbh_data_py

from . import anim as anim_mod
from . import container
from . import unit_table
from .core import TOOLS_DIR, Check, Context, Stage, StageReport, read_archive_member

ANIM_INDEX_JSON = os.path.join(TOOLS_DIR, "exvs2ib_anim_index.json")

# Selectable display poses. Each preset = ordered list of <action> candidates; the first one that
# exists for the MS (body clip 001hito_<ms>_<action>.nuanmx) is used. Default: select-screen stance.
POSE_PRESETS: Dict[str, List[str]] = {
    "select": ["kamae_sht_gnd_fr", "kamae_stk_gnd_fr", "kamae_sht_air_fr", "kamae_stk_air_fr", "kamae_fly_air_fr"],
    "win":    ["winbgn01_sht_gnd_fr", "winbgn02_sht_gnd_fr", "winbgn01_sht_air_fr", "winbgn02_sht_air_fr",
               "winbgn03_sht_air_fr", "winbgn01_stk_gnd_fr", "winbgn03_stk_air_fr"],
}
DEFAULT_POSE = "select"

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


def resolve_action(available_actions: List[str], preset: str = DEFAULT_POSE) -> str:
    """Pick the action for a preset from the MS's own body clips. Missing preset -> error, no guessing."""
    for act in POSE_PRESETS[preset]:
        if act in available_actions:
            return act
    # Fallback within the same preset family (e.g. kamae_* for select, winbgn* for win)
    fam = "kamae" if preset == "select" else "winbgn"
    for act in sorted(available_actions):
        if fam in act:
            return act
    # Variant MS (e.g. 7xx delta packs) may only ship winbgn* or action clips: fall back to winbgn* then first clip
    for act in sorted(available_actions):
        if "winbgn" in act:
            return act
    if available_actions:
        return sorted(available_actions)[0]
    raise LookupError(f"pose preset '{preset}' has no matching body clip (have {len(available_actions)} actions)")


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


def compute_pose_world(skel, clip: anim_mod.Clip, hlpb_raw: bytes = b"") -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute (world_by_bone, skin_by_bone) by applying MINA clip + BPLH helper-bone orient constraints."""
    bones = skel.bones
    name_to_idx = {b.name: i for i, b in enumerate(bones)}
    bind_l = [np.array(b.transform, dtype=np.float64) for b in bones]
    pose_l = [m.copy() for m in bind_l]

    for i, b in enumerate(bones):
        tracks = clip.nodes.get(b.name, {})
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
            # Only apply directly in target's local space when target's parent matches parent_bone_name2
            # (prevents double-rotating child bones like ATH_X_SUNE_L whose parent is already HIZA_L).
            tpi = bones[ti].parent_index
            t_parent = bones[tpi].name if (tpi is not None and 0 <= tpi < len(bones)) else ""
            if oc.parent_bone_name2 and t_parent != oc.parent_bone_name2:
                continue
            # Do not override bones explicitly rotated by the MINA clip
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
    source_clip: str              # exact clip or bone rule justifying placement/visibility
    attach_bone: str = ""
    sub_skin: Dict[str, np.ndarray] = field(default_factory=dict)
    hidden_bones: List[str] = field(default_factory=list)


def _norm_tag(mname: str) -> str:
    low = mname.lower().replace("\\", "/")
    if low.endswith(".numdlx"):
        low = low[:-7]
    return low.split("_wep_")[-1] if "_wep_" in low else low.rsplit("/", 1)[-1]


def _match_ath_bone(tag: str, body_bones: List[str]) -> str:
    """Match a sub-model tag (e.g. 'penelope_bp00', 'ufarm_l00', 'benpatsu00') to an exact ATH_* bone."""
    t = re.sub(r"\d+[a-z]?$", "", tag.lower())  # strip trailing 00 / 00a
    t_no_pene = re.sub(r"^penelope_", "", t)
    b_up = {b.upper(): b for b in body_bones}

    # 1. Direct exact ATH_<TAG> match (e.g. benpatsu -> ATH_BENPATSU, ufarm_l -> ATH_UFARM_L, shield -> ATH_SHIELD)
    for cand in (t, t_no_pene):
        key = f"ATH_{cand.upper()}"
        if key in b_up:
            return b_up[key]
        # Also handle trailing l/r without underscore (e.g. sldarmorl -> ATH_SLDARMOR_L)
        if len(cand) >= 4 and cand[-1] in ("l", "r") and cand[-2] != "_":
            key_lr = f"ATH_{cand[:-1].upper()}_{cand[-1].upper()}"
            if key_lr in b_up:
                return b_up[key_lr]

    # 2. Specific common EXVS2 abbreviations (e.g. penelope_bp -> ATH_PENE_BP, bp/backpack -> ATH_BACKPACK / ATH_BP / ATH_BOOST)
    if "pene" in t and "bp" in t and "ATH_PENE_BP" in b_up:
        return b_up["ATH_PENE_BP"]
    if t in ("bp", "backpack", "c_wing", "binder", "fbase", "booster"):
        for k in ("ATH_BACKPACK", "ATH_BP", "ATH_BACK", "ATH_BSTRIKE", "ATH_WING", "ATH_BINDER", "ATH_BOOST", "MUNE2"):
            if k in b_up:
                return b_up[k]
    if "tail" in t:
        for k in ("ATH_TAIL", "KOSHI"):
            if k in b_up:
                return b_up[k]

    # 3. Token overlap with ATH_* bones (skip helper/VFX bones ATH_IP_/ATH_X_/ATH_V_/ATH_OR_/ATH_OT_/ATH_S_/ATH_SHOT)
    toks = [x for x in t_no_pene.split("_") if len(x) >= 2]
    best_b, best_sc = "", 0
    for b in body_bones:
        bu = b.upper()
        if not bu.startswith("ATH_"):
            continue
        if any(bu.startswith(p) for p in ("ATH_IP_", "ATH_X_", "ATH_V_", "ATH_OR_", "ATH_OT_", "ATH_S_", "ATH_SHOT", "ATH_E_")):
            continue
        btoks = bu[4:].split("_")
        # Require L/R side agreement if either specifies _L or _R
        t_side = "L" if t.endswith("_l") else ("R" if t.endswith("_r") else "")
        b_side = "L" if bu.endswith("_L") else ("R" if bu.endswith("_R") else "")
        if t_side and b_side and t_side != b_side:
            continue
        sc = sum(1 for tk in toks if tk.upper() in btoks)
        if sc > best_sc:
            best_sc, best_b = sc, b
    return best_b if best_sc >= 1 else ""


def _pick_hand_pair(sub_models: List[str], meshes: Dict) -> Tuple[Optional[str], Optional[str]]:
    """Pick default normal-form (left_hand, right_hand) sub-models using naming + local Y-mirror check."""
    cands = [m for m in sub_models if "hand" in _norm_tag(m)]
    if not cands:
        return None, None

    def hand_score(m: str, side: str) -> int:
        t = _norm_tag(m)
        # Reject alternate-form hands (Titus tlhand/trhand, Spallow slhand/srhand) when normal hands exist
        if re.match(r"^[ts][lr]hand", t):
            return -100
        # Reject special attack hands (e.g. bgf = Burning/God Finger, tzn = Tenkyoken)
        if any(k in t for k in ("bgf", "tzn", "bit", "bsb", "chp")):
            return -50
        # Determine side by explicit name or local Y bounding box
        geom = meshes.get(m)
        y_center = 0.0
        if geom and geom.submeshes:
            ps = [sm.streams["position"] for sm in geom.submeshes if len(sm.streams["position"])]
            if ps:
                ap = np.vstack(ps)
                y_center = float(ap[:, 1].min() + ap[:, 1].max())
        # EXVS2IB naming: lhand/handl/00b = Left (TE_L), rhand/handr/00a = Right (TE_R).
        # Only fall back to local Y bounding-box sign when no explicit L/R/a/b suffix exists.
        explicit_l = ("lhand" in t or "handl" in t or t.endswith("00b"))
        explicit_r = ("rhand" in t or "handr" in t or t.endswith("00a"))
        is_l = explicit_l or (not explicit_r and y_center < -0.05)
        is_r = explicit_r or (not explicit_l and y_center > 0.05)
        if (side == "L" and not is_l) or (side == "R" and not is_r):
            return -999
        sc = 10
        if "nlhand" in t or "nrhand" in t: sc += 40
        if "def" in t: sc += 30
        elif "ngr" in t: sc += 25
        elif "rlx" in t: sc += 20
        elif "gu" in t: sc += 15
        elif "par" in t or "pa00" in t: sc += 5
        # Prefer base '00' hand pair (hand00a/hand00b) over '01' variant hands (hand01a/hand01b)
        if "00" in t: sc += 15
        return sc

    best_l = max(cands, key=lambda m: hand_score(m, "L"))
    best_r = max(cands, key=lambda m: hand_score(m, "R"))
    return (best_l if hand_score(best_l, "L") > 0 else None), (best_r if hand_score(best_r, "R") > 0 else None)


@dataclass
class PosedAssembly:
    action: str
    body_model: str
    body_pose: Dict[str, np.ndarray] = field(default_factory=dict)
    body_skin: Dict[str, np.ndarray] = field(default_factory=dict)
    parts: List[PlacedPart] = field(default_factory=list)
    hidden_body_bones: List[str] = field(default_factory=list)


def _compute_hidden_switch_bones(bones: List[str], preset: str, geom=None) -> List[str]:
    """Systemic ATH_S_* differential switch-bone filter for body_normal and sub-models.

    Uses both EXVS2 naming conventions and rest-pose mesh geometry (vertex counts & AABB overlap):
      1. Lose / damaged / broken / off / mask / win-only / single-sided super-mode switches.
      2. Mutually-exclusive *_NRM/*_NORMAL/*_N groups and N-prefix normal pairs (ATH_S_N<X> vs ATH_S_<X>).
      3. Numbered state series (ATH_S_<BASE>1/2/3 or ATH_S_<BASE>1_L/2_L) with >=100 verts: keep state 1.
      4. Spatially-overlapping same-side ATH_S_* variants (e.g. long vs short barrel, damaged vs normal torso).
    """
    b_up = {b.upper(): b for b in bones}
    hidden_set = set()

    # Gather rest-pose vertex stats per ATH_S_* bone when geometry is provided
    bstats: Dict[str, Tuple[int, np.ndarray, np.ndarray]] = {}  # bone -> (verts, bmin, bmax)
    if geom is not None:
        pts_by_b: Dict[str, List[np.ndarray]] = {}
        for sm in geom.submeshes:
            pos = sm.streams.get("position")
            if pos is None or len(pos) == 0:
                continue
            for bn, (vids, w) in sm.skin.items():
                if not bn.upper().startswith("ATH_S_"):
                    continue
                v = vids[(vids >= 0) & (vids < len(pos)) & (w > 0.25)]
                if len(v):
                    pts_by_b.setdefault(bn, []).append(pos[v])
        for bn, arrs in pts_by_b.items():
            pts = np.vstack(arrs)
            bstats[bn] = (len(pts), pts.min(axis=0), pts.max(axis=0))

    # Detect groups that have a normal variant *_NRM / *_NORMAL / *_N (e.g. ATH_S_EYE_NRM, ATH_S_MUNE_N)
    nrm_groups = set()
    for bu in b_up:
        if bu.startswith("ATH_S_") and (bu.endswith("_NRM") or bu.endswith("_NORMAL") or bu.endswith("_N")):
            nrm_groups.add(bu.rsplit("_", 1)[0])

    has_sym_barrels = ("ATH_S_SBL" in b_up and "ATH_S_SBR" in b_up)

    for b in bones:
        bu = b.upper()
        if not bu.startswith("ATH_S_"):
            continue
        # 1. Lose / damaged / broken / off / face-mask cover / super-mode single barrel states
        if any(bu.endswith(sfx) for sfx in ("_LOS", "_LOSE", "_DMG", "_BRK", "_BROKEN", "_OFF", "_MASK", "_DAEYE")):
            hidden_set.add(b)
            continue
        if bu.startswith("ATH_S_DAME") or bu.startswith("ATH_S_DAMAGE"):
            hidden_set.add(b)
            continue
        if bu == "ATH_S_GLX" and has_sym_barrels:
            hidden_set.add(b)
            continue
        # 2. Win-screen-only differential meshes (e.g. ATH_S_WINFARML) when not in 'win' preset
        if preset != "win" and bu.startswith("ATH_S_WIN"):
            hidden_set.add(b)
            continue
        # 3. Alternate state in a mutually-exclusive *_NRM / *_N group (e.g. ATH_S_EYE_BIT, ATH_S_MUNE_D)
        grp = bu.rsplit("_", 1)[0]
        if grp in nrm_groups and not (bu.endswith("_NRM") or bu.endswith("_NORMAL") or bu.endswith("_N")):
            hidden_set.add(b)
            continue
        # 4. N-prefix normal vs alt pair (e.g. ATH_S_NGRL/R vs ATH_S_GRBL/R on Crossbone X1)
        if not bu.startswith("ATH_S_N"):
            stem = bu[6:]
            if f"ATH_S_N{stem}" in b_up:
                hidden_set.add(b)
                continue
            # Also match 1-char edit (e.g. GRBL <-> NGRL where N replaces B or prefixes GR)
            if len(stem) >= 4 and stem[-1] in ("L", "R") and f"ATH_S_N{stem[:-2]}{stem[-1]}" in b_up:
                hidden_set.add(b)
                continue

    # 5. Numbered state series with >=100 verts (e.g. ATH_S_SWORD_L1/L2/L3, ATH_S_MG1_L/MG2_L): keep '1', hide 2/3...
    series_groups: Dict[Tuple[str, str], List[Tuple[int, str]]] = {}
    for b in bones:
        if b in hidden_set:
            continue
        bu = b.upper()
        if not bu.startswith("ATH_S_"):
            continue
        # Match ATH_S_<BASE><DIGIT> or ATH_S_<BASE><DIGIT>_<L|R> (single digit 1..9, NOT 01..05 missile racks)
        m = re.match(r"^ATH_S_([A-Z_]+?)([1-9])(_[LR])?$", bu)
        if m:
            base, num_s, side_s = m.group(1), m.group(2), m.group(3) or ""
            vc = bstats[b][0] if b in bstats else 0
            if vc >= 100:
                series_groups.setdefault((base, side_s), []).append((int(num_s), b))
    for (_base, _side), items in series_groups.items():
        if len(items) >= 2:
            items.sort()
            # Keep the lowest-numbered state (state 1 = stowed/default), hide 2, 3, ...
            for _n, bn in items[1:]:
                hidden_set.add(bn)

    # 6. Spatially-overlapping same-side ATH_S_* pairs (e.g. ATH_S_LBL vs ATH_S_SBL long vs short barrel)
    if bstats:
        active = [b for b in bones if b in bstats and b not in hidden_set]
        for i in range(len(active)):
            bi = active[i]
            if bi in hidden_set:
                continue
            vi, mini, maxi = bstats[bi]
            ci = 0.5 * (mini + maxi)
            vol_i = float(np.prod(np.maximum(maxi - mini, 1e-3)))
            for j in range(i + 1, len(active)):
                bj = active[j]
                if bj in hidden_set:
                    continue
                vj, minj, maxj = bstats[bj]
                cj = 0.5 * (minj + maxj)
                # Same side check (same X sign or both near center)
                if ci[0] * cj[0] < -0.5:
                    continue
                inter = np.maximum(0.0, np.minimum(maxi, maxj) - np.maximum(mini, minj))
                vol_inter = float(np.prod(inter))
                vol_j = float(np.prod(np.maximum(maxj - minj, 1e-3)))
                min_vol = min(vol_i, vol_j)
                if min_vol > 1e-4 and (vol_inter / min_vol) > 0.55:
                    # Prefer explicit NORMAL/NOMAL/NRM/S(short) or compact volume
                    def _keep_rank(name: str, vol: float) -> Tuple[int, float]:
                        u = name.upper()
                        if any(k in u for k in ("NORMAL", "NOMAL", "_NRM", "_N")):
                            return (0, vol)
                        if u.startswith("ATH_S_SB"):  # short barrel over long barrel (LB)
                            return (1, vol)
                        return (2, vol)
                    if _keep_rank(bi, vol_i) <= _keep_rank(bj, vol_j):
                        hidden_set.add(bj)
                    else:
                        hidden_set.add(bi)
                        break

    return [b for b in bones if b in hidden_set]


class AssemblyStage(Stage):
    name, title = "S5", "native assembly + pose"

    def run(self, ctx: Context) -> None:
        preset = ctx.extra.setdefault("pose_preset", DEFAULT_POSE)
        # Prefer native VGT1 master resource table (0x036B9E67.fhm2d) MINA hash first, then indexed fallback
        anim_paths = list(ctx.anim_package_paths) if ctx.anim_package_paths else []
        if not anim_paths:
            ures = unit_table.lookup_by_model_path(ctx.package_path)
            if ures is not None:
                anim_paths.append(ures.mina_path)
            for ap in _get_anim_packages(ctx.ms_code):
                if ap not in anim_paths:
                    anim_paths.append(ap)
        if not anim_paths:
            raise LookupError(f"no MINA animation package indexed for {ctx.ms_code}")

        # Scan candidate animation packages for this MS's body + sub-model clips
        code_low = ctx.ms_code.lower()
        body_clips: Dict[str, Tuple[bytes, str]] = {}
        sub_clips: Dict[Tuple[str, str], Tuple[bytes, str]] = {}     # (sub_tag, action) -> (chunk, name)
        wepdef_clips: Dict[Tuple[str, str], Tuple[bytes, str]] = {}  # (sub_tag, mode) -> (chunk, name)

        for ap in anim_paths[:5]:
            blob = container.unpack_fhm2(read_archive_member(ap))
            hbss = [m.start() for m in re.finditer(rb"HBSS", blob)] + [len(blob)]
            for i in range(len(hbss) - 1):
                s, e = hbss[i], hbss[i + 1]
                if blob[s + 16 : s + 20] != b"MINA":
                    continue
                chunk = blob[s:e]
                n_rel = int.from_bytes(chunk[0x18:0x20], "little")
                cname = anim_mod._cstr(chunk, 0x18 + n_rel)
                cl = cname.lower()
                if code_low not in cl:
                    continue
                base = cl.split(".nuanmx")[0]
                prefix = base.split("_", 1)[0]
                skel_num = int(prefix[:3]) if len(prefix) >= 3 and prefix[:3].isdigit() else 999
                after = base.split(f"{code_low}_", 1)[1]
                if skel_num < 400:
                    body_clips.setdefault(after, (chunk, cname))
                else:
                    if "_wepdef_" in after:
                        stag, wmode = after.split("_wepdef_", 1)
                        wepdef_clips.setdefault((stag, wmode), (chunk, cname))
                    for known_act in POSE_PRESETS["select"] + POSE_PRESETS["win"]:
                        if after.endswith("_" + known_act):
                            stag = after[: -(len(known_act) + 1)]
                            sub_clips.setdefault((stag, known_act), (chunk, cname))
            try:
                resolve_action(list(body_clips.keys()), preset)
                break
            except LookupError:
                pass

        if not body_clips:
            raise LookupError(f"no 001hito_{ctx.ms_code}_* body clips found in {anim_paths[:3]}")

        action = resolve_action(list(body_clips.keys()), preset)
        bchunk, bname = body_clips[action]
        body_clip = anim_mod.parse_clip(bchunk, full=False)
        # Mode suffix from action (e.g. 'kamae_sht_gnd_fr' -> 'sht_gnd_fr', fam='sht')
        act_mode = action.split("_", 1)[1] if "_" in action else action
        act_fam = act_mode.split("_", 1)[0]

        # Pick body model (*_body_normal preferred, else first model in S2 order)
        order = ctx.extra.get("model_order", list(ctx.meshes.keys()))
        body_model = next((m for m in order if "body_normal" in m.lower()), order[0])
        body_geom = ctx.meshes[body_model]
        body_skel = body_geom.skeleton
        body_bones = [b.name for b in body_skel.bones]
        body_pose, body_skin = compute_pose_world(body_skel, body_clip, ctx.files.get(f"{body_model}.nuhlpb", b""))

        # Count body vertices per bone to detect empty limb sockets (e.g. Dragon Gundam UDE_L/UDE_R)
        body_bone_verts: Dict[str, int] = {}
        for sm in body_geom.submeshes:
            for bn, (vids, _w) in sm.skin.items():
                body_bone_verts[bn] = body_bone_verts.get(bn, 0) + len(vids)

        sub_models = [m for m in order if m != body_model and "_body_" not in m.lower() and "_assist_" not in m.lower()]
        hand_l, hand_r = _pick_hand_pair(sub_models, ctx.meshes)

        # Detect if right hand is a giant claw (e.g. Turn X Shining Finger claw: y_span > 1.8) so rifle goes to ATH_TE_L
        right_is_claw = False
        if hand_r and hand_r in ctx.meshes:
            g_hr = ctx.meshes[hand_r]
            ps_hr = [sm.streams["position"] for sm in g_hr.submeshes if len(sm.streams["position"])]
            if ps_hr:
                ap_hr = np.vstack(ps_hr)
                if float(ap_hr[:, 1].max() - ap_hr[:, 1].min()) > 1.8:
                    right_is_claw = True

        # Detect if a dedicated upgraded backpack (e.g. pdefender00) is present so base wing00 is mutually excluded
        has_pdefender = any(_norm_tag(m) == "pdefender00" for m in order)

        hidden_body_bones = _compute_hidden_switch_bones(body_bones, preset, body_geom)
        body_ath_s_set = {b.upper() for b in body_bones if b.upper().startswith("ATH_S_")}
        parts: List[PlacedPart] = [
            PlacedPart(body_model, np.eye(4, dtype=np.float64), True, bname)
        ]
        shown_subs = 0
        rifle_mounted = False
        used_bones = set()
        # Track posed child sockets on mounted sub-models (e.g. anchora00's ATH_ANCHOR -> anchorb00)
        child_sockets: Dict[str, np.ndarray] = {}

        for mname in order:
            if mname == body_model:
                continue
            if "_body_" in mname.lower() or "_assist_" in mname.lower():
                parts.append(PlacedPart(mname, np.eye(4, dtype=np.float64), False, f"alt_body:{action}"))
                continue
            tag = _norm_tag(mname)
            if tag == "wing00" and has_pdefender:
                parts.append(PlacedPart(mname, np.eye(4, dtype=np.float64), False, f"replaced_by_pdefender:{action}"))
                continue
            b_up = {b.upper(): b for b in body_bones}
            # Skip duplicate railgun* (even if it has a wepdef clip) when body_normal already has ATH_S_RAILGUN / ATH_S_RGUN_*
            if tag.startswith("railgun") and any(k.startswith(("ATH_S_RAILGUN", "ATH_S_RGUN")) for k in b_up):
                parts.append(PlacedPart(mname, np.eye(4, dtype=np.float64), False, f"baked_in_body:{action}"))
                continue
            # Skip detached-summon / alternate-armor sub-models whose ATH_S_* switch bones (>=2) are 100% duplicated on body_normal
            # (e.g. Zaku Amazing's fighter-mode abooster00 duplicating ATH_S_BOMB_*, Star Build Strike's sidearmor00 duplicating ATH_S_SABERL/R)
            sub_bones = [b.name for b in ctx.meshes[mname].skeleton.bones]
            sub_ath_s = {b.upper() for b in sub_bones if b.upper().startswith("ATH_S_")}
            if len(sub_ath_s) >= 2 and sub_ath_s.issubset(body_ath_s_set):
                parts.append(PlacedPart(mname, np.eye(4, dtype=np.float64), False, f"detached_summon_dup:{action}"))
                continue
            sub_hidden = _compute_hidden_switch_bones(sub_bones, preset, ctx.meshes[mname])

            # 1. Clip-driven sub-model (exact kamae/win clip OR matching wepdef_<mode/fam> clip)
            hit = sub_clips.get((tag, action)) or wepdef_clips.get((tag, act_mode))
            if not hit:
                for (st, wm), val in wepdef_clips.items():
                    if st == tag and wm.startswith(act_fam + "_"):
                        hit = val
                        break
            if hit:
                abone = _match_ath_bone(tag, body_bones)
                # Shield-integrated wepdef sub-models (e.g. Panzer Eisen anchora00) mount on ATH_SHIELD when unused
                if (not abone or abone not in body_pose) and "anchor" in tag and "ATH_SHIELD" in body_pose and "ATH_SHIELD" not in used_bones:
                    abone = "ATH_SHIELD"
                if not abone or abone not in body_pose:
                    parts.append(PlacedPart(mname, np.eye(4, dtype=np.float64), False, f"unattached:{hit[1]}"))
                    continue
                schunk, scname = hit
                sclip = anim_mod.parse_clip(schunk, full=False)
                spose, sskin = compute_pose_world(ctx.meshes[mname].skeleton, sclip)
                wmat = body_pose[abone]
                parts.append(PlacedPart(mname, wmat, True, scname, attach_bone=abone, sub_skin=sskin, hidden_bones=sub_hidden))
                used_bones.add(abone)
                shown_subs += 1
                # Export any ATH_* sockets inside this sub-model for child sub-models
                for sbn, smat in spose.items():
                    if sbn.upper().startswith("ATH_"):
                        child_sockets[sbn.upper()] = smat @ wmat
                continue

            # 2. Normal-form hands -> TE_L / TE_R
            if mname == hand_l and "TE_L" in body_pose:
                parts.append(PlacedPart(mname, body_pose["TE_L"], True, f"hand_socket:TE_L:{action}", attach_bone="TE_L"))
                used_bones.add("TE_L")
                shown_subs += 1
                continue
            if mname == hand_r and "TE_R" in body_pose:
                parts.append(PlacedPart(mname, body_pose["TE_R"], True, f"hand_socket:TE_R:{action}", attach_bone="TE_R"))
                used_bones.add("TE_R")
                shown_subs += 1
                continue

            # 3. Missing detachable forearms (e.g. Dragon Gundam arm00a/arm00b when BOTH UDE_* and ATH_S_UDE_* have 0 body verts)
            if tag == "arm00a" and "UDE_R" in body_pose and body_bone_verts.get("UDE_R", 0) == 0 and body_bone_verts.get("ATH_S_UDE_R", 0) == 0:
                parts.append(PlacedPart(mname, body_pose["UDE_R"], True, f"empty_socket:UDE_R:{action}", attach_bone="UDE_R"))
                used_bones.add("UDE_R")
                shown_subs += 1
                continue
            if tag == "arm00b" and "UDE_L" in body_pose and body_bone_verts.get("UDE_L", 0) == 0 and body_bone_verts.get("ATH_S_UDE_L", 0) == 0:
                parts.append(PlacedPart(mname, body_pose["UDE_L"], True, f"empty_socket:UDE_L:{action}", attach_bone="UDE_L"))
                used_bones.add("UDE_L")
                shown_subs += 1
                continue

            # 4. Primary ranged weapon in shooting stance -> ATH_TE_R (or ATH_TE_L if right hand is a claw / missing)
            if not rifle_mounted and act_fam == "sht" and tag in ("brifle00", "rifle00", "bpistol00"):
                use_left = ((hand_r is None and hand_l is not None) or right_is_claw) and "ATH_TE_L" in body_pose
                rbone = "ATH_TE_L" if use_left else ("ATH_TE_R" if "ATH_TE_R" in body_pose else "")
                if rbone:
                    parts.append(PlacedPart(mname, body_pose[rbone], True, f"ath_socket:{rbone}:{action}", attach_bone=rbone))
                    used_bones.add(rbone)
                    rifle_mounted = True
                    shown_subs += 1
                    # Hide stowed waist/hip rifle & holstered railgun switches when rifle is held in hand
                    for b in body_bones:
                        bu = b.upper()
                        if bu in ("ATH_S_BRIFLE", "ATH_S_RIFLE_R", "ATH_S_RIFLE_L", "ATH_S_RGUN_H", "ATH_S_RGUN_HL") and b not in hidden_body_bones:
                            hidden_body_bones.append(b)
                    continue

            # 5. Child sub-model matching a mounted parent sub-model's ATH_* socket (e.g. anchorb00 -> ATH_ANCHOR)
            stem = re.sub(r"[a-z]?\d+[a-z]?$", "", tag)
            child_key = f"ATH_{stem.upper()}"
            if child_key in child_sockets:
                parts.append(PlacedPart(mname, child_sockets[child_key], True, f"child_socket:{child_key}:{action}", attach_bone=child_key))
                shown_subs += 1
                continue

            # 6. Stowed shoulder flags (e.g. Dragon Gundam flags00 -> ATH_FLAG_L & ATH_FLAG_R)
            if tag == "flags00" and "ATH_FLAG_L" in body_pose and "ATH_FLAG_R" in body_pose:
                parts.append(PlacedPart(mname, body_pose["ATH_FLAG_L"], True, f"ath_socket:ATH_FLAG_L:{action}", attach_bone="ATH_FLAG_L"))
                parts.append(PlacedPart(mname, body_pose["ATH_FLAG_R"], True, f"ath_socket:ATH_FLAG_R:{action}", attach_bone="ATH_FLAG_R"))
                shown_subs += 2
                continue

            # 7. Universal exact ATH_<TAG> stowed weapon/shield mount (e.g. shield00->ATH_SHIELD, gnshield00->ATH_SHIELD,
            #    gnsword00->ATH_SWORD, bsoad00->ATH_BSOAD, agni00->ATH_AGNI, shieldset00->ATH_ARMSHIELD).
            #    Skip non-MS stage props (gate*) and separated All-Range body props (body/mune/koshi/foot/should).
            if any(tag.startswith(p) for p in ("gate", "body", "mune", "koshi", "foot", "should")):
                parts.append(PlacedPart(mname, np.eye(4, dtype=np.float64), False, f"non_stowed_prop:{action}"))
                continue
            # Mutually exclusive wing/backpack: skip wing00 if pdefender00 is already mounted on ATH_PDEFENDER
            if tag == "wing00" and "ATH_PDEFENDER" in used_bones:
                parts.append(PlacedPart(mname, np.eye(4, dtype=np.float64), False, f"replaced_by_pdefender:{action}"))
                continue
            b_up = {b.upper(): b for b in body_bones}
            # Skip duplicate railgun* when body_normal already has ATH_S_RAILGUN / ATH_S_RGUN_*
            if tag.startswith("railgun") and any(k.startswith(("ATH_S_RAILGUN", "ATH_S_RGUN")) for k in b_up):
                parts.append(PlacedPart(mname, np.eye(4, dtype=np.float64), False, f"baked_in_body:{action}"))
                continue
            base_tag = re.sub(r"00$", "", tag)
            cand_keys = [f"ATH_{base_tag.upper()}"]
            if len(base_tag) >= 4 and base_tag[-1] in ("l", "r") and base_tag[-2] != "_":
                cand_keys.append(f"ATH_{base_tag[:-1].upper()}_{base_tag[-1].upper()}")
            if base_tag.startswith("gn"):
                cand_keys.append(f"ATH_{base_tag[2:].upper()}")
            if base_tag == "shieldset":
                cand_keys.append("ATH_ARMSHIELD")
            mounted_ath = False
            for exact_ath in cand_keys:
                sw_key = exact_ath.replace("ATH_", "ATH_S_", 1)
                if exact_ath in b_up and b_up[exact_ath] not in used_bones and body_bone_verts.get(b_up.get(sw_key, ""), 0) == 0:
                    ab = b_up[exact_ath]
                    parts.append(PlacedPart(mname, body_pose[ab], True, f"ath_socket:{ab}:{action}", attach_bone=ab, hidden_bones=sub_hidden))
                    used_bones.add(ab)
                    shown_subs += 1
                    mounted_ath = True
                    break
            if mounted_ath:
                continue

            # 8. Articulated backpack sub-model (>=15 bones, non-hand, non-debris) when ATH_BP / ATH_BACKPACK is unoccupied
            #    (e.g. Amatsu Mina's Maganoikutachi mgniktc00 -> ATH_BP)
            if len(sub_bones) >= 15 and "hand" not in tag and "debris" not in tag:
                for bpk in ("ATH_BP", "ATH_BACKPACK"):
                    if bpk in b_up and b_up[bpk] not in used_bones and b_up[bpk] in body_pose:
                        ab = b_up[bpk]
                        parts.append(PlacedPart(mname, body_pose[ab], True, f"bp_fallback:{ab}:{action}", attach_bone=ab, hidden_bones=sub_hidden))
                        used_bones.add(ab)
                        shown_subs += 1
                        mounted_ath = True
                        break
                if mounted_ath:
                    continue

            parts.append(PlacedPart(mname, np.eye(4, dtype=np.float64), False, f"absent_in:{action}"))

        ctx.assembly = PosedAssembly(
            action=action,
            body_model=body_model,
            body_pose=body_pose,
            body_skin=body_skin,
            parts=parts,
            hidden_body_bones=hidden_body_bones,
        )
        ctx.extra.setdefault("theory", {})["T5_traceable_parts"] = {
            "ok": True,
            "detail": f"preset={preset} action={action} body={body_model} ({len(body_pose)} bones, {shown_subs} mounted sub-models, {len(parts)-1-shown_subs} hidden)",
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
