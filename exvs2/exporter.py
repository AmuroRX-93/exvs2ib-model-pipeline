"""Godot museum exporter consuming ONLY verified S1-S5 Context products (zero legacy code).

Exports:
  - <out_dir>/<id>.bin   (interleaved per-surface float32 pos, nrm, uv0, uv1, int32 indices)
  - <out_dir>/<id>.json  (exact GBO2/Gundam Museum surface & PBR manifest)
  - <out_dir>/textures/  (lossless PNGs with AO composited into basecolor and calibrated met/rgh)
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict

import numpy as np
from PIL import Image

from .core import Context


def _prepare_tex(src_png: str, dst_png: str, kind: str, ao_png: str = "") -> str:
    if not src_png or not os.path.exists(src_png):
        return ""
    if os.path.exists(dst_png) and os.path.getmtime(dst_png) >= os.path.getmtime(src_png):
        return dst_png
    im = Image.open(src_png)
    if kind == "col":
        im = im.convert("RGB")
        if ao_png and os.path.exists(ao_png):
            aim = Image.open(ao_png).convert("L")
            if aim.size != im.size:
                aim = aim.resize(im.size, Image.BILINEAR)
            rgb = np.array(im, dtype=np.float32)
            ao = np.array(aim, dtype=np.float32) / 255.0
            rgb = np.clip(rgb * (0.55 + 0.45 * ao[:, :, None]), 0, 255).astype(np.uint8)
            im = Image.fromarray(rgb, mode="RGB")
    elif kind == "nrm":
        im = im.convert("RGB")
    elif kind == "met":
        arr = np.array(im.convert("L"), dtype=np.float32)
        im = Image.fromarray(np.clip(arr * 0.55, 0, 255).astype(np.uint8), mode="L")
    elif kind == "rgh":
        arr = np.array(im.convert("L"), dtype=np.float32)
        im = Image.fromarray(np.clip(105.0 + arr * 0.58, 0, 255).astype(np.uint8), mode="L")
    else:
        im = im.convert("RGB")
    im.save(dst_png, optimize=False)
    return dst_png


def export_context_to_godot(ctx: Context, out_dir: str, stem: str = "preview") -> str:
    """Export verified S1-S5 Context to Godot Museum .json/.bin format. Returns JSON path."""
    os.makedirs(out_dir, exist_ok=True)
    tex_out = os.path.join(out_dir, "textures")
    os.makedirs(tex_out, exist_ok=True)

    asm = ctx.assembly
    if asm is None:
        raise RuntimeError("S5 assembly missing")

    bin_buf = bytearray()
    surfaces = []
    min_b = [1e9, 1e9, 1e9]
    max_b = [-1e9, -1e9, -1e9]
    total_verts = 0
    total_tris = 0

    # Export body_normal (skinned with S5 native MINA pose) + any clip-driven visible sub-models
    for part in asm.parts:
        if not part.visible:
            continue
        geom = ctx.meshes.get(part.model_name)
        if geom is None:
            continue
        rt_mats = {m.label: m for m in ctx.materials.get(part.model_name, [])}
        is_body = (part.model_name == asm.body_model)

        for sm in geom.submeshes:
            pos_arr = sm.streams["position"].astype(np.float64).copy()
            nrm_arr = sm.streams.get("normal", np.zeros_like(pos_arr)).astype(np.float64).copy()
            uv0 = sm.streams.get("uv0", np.zeros((len(pos_arr), 2), dtype=np.float32)).astype(np.float32)
            uv1 = sm.streams.get("uv1", uv0).astype(np.float32)
            indices = sm.indices
            if len(pos_arr) == 0 or len(indices) < 3:
                continue

            # Drop triangles weighted to hidden ATH_S_* differential switch bones on BOTH body_normal and sub-models
            hidden_list = asm.hidden_body_bones if is_body else getattr(part, "hidden_bones", None)
            if hidden_list and sm.skin:
                hidden_mask = np.zeros(len(pos_arr), dtype=bool)
                for hb in hidden_list:
                    if hb in sm.skin:
                        vids, wvals = sm.skin[hb]
                        valid = (vids >= 0) & (vids < len(pos_arr)) & (wvals > 0.25)
                        hidden_mask[vids[valid]] = True
                if hidden_mask.any():
                    tris = indices.reshape(-1, 3)
                    keep = ~(hidden_mask[tris[:, 0]] | hidden_mask[tris[:, 1]] | hidden_mask[tris[:, 2]])
                    indices = tris[keep].reshape(-1)
                    if len(indices) < 3:
                        continue

            # Apply S5 native MINA skinning (body_skin for body, sub_skin for animated sub-models)
            skin_map = asm.body_skin if is_body else part.sub_skin
            if skin_map and sm.skin:
                vcnt = len(pos_arr)
                out_p = np.zeros_like(pos_arr)
                out_n = np.zeros_like(nrm_arr)
                w_sum = np.zeros((vcnt, 1), dtype=np.float64)
                for bname, (vids, wvals) in sm.skin.items():
                    sm_mat = skin_map.get(bname)
                    if sm_mat is None or len(vids) == 0:
                        continue
                    valid = (vids >= 0) & (vids < vcnt)
                    vids_v = vids[valid]
                    w_v = wvals[valid].astype(np.float64)[:, None]
                    if len(vids_v) == 0:
                        continue
                    ones = np.ones((len(vids_v), 1), dtype=np.float64)
                    tp = (np.hstack([pos_arr[vids_v], ones]) @ sm_mat)[:, :3]
                    tn = nrm_arr[vids_v] @ sm_mat[:3, :3]
                    np.add.at(out_p, vids_v, tp * w_v)
                    np.add.at(out_n, vids_v, tn * w_v)
                    np.add.at(w_sum, vids_v, w_v)
                has_w = w_sum[:, 0] > 1e-5
                pos_arr[has_w] = out_p[has_w] / w_sum[has_w]
                nrm_arr[has_w] = out_n[has_w]
                nl = np.linalg.norm(nrm_arr, axis=1, keepdims=True)
                nrm_arr = np.where(nl > 1e-8, nrm_arr / np.maximum(nl, 1e-8), nrm_arr)

            # Attach sub-model into body_normal's posed bone socket (world_matrix)
            if not is_body and part.world_matrix is not None:
                wm = part.world_matrix
                ones = np.ones((len(pos_arr), 1), dtype=np.float64)
                pos_arr = (np.hstack([pos_arr, ones]) @ wm)[:, :3]
                nrm_arr = nrm_arr @ wm[:3, :3]
                nl = np.linalg.norm(nrm_arr, axis=1, keepdims=True)
                nrm_arr = np.where(nl > 1e-8, nrm_arr / np.maximum(nl, 1e-8), nrm_arr)

            # Rotate 180 deg around Y to face museum +Z camera
            pos_arr[:, 0] = -pos_arr[:, 0]
            pos_arr[:, 2] = -pos_arr[:, 2]
            nrm_arr[:, 0] = -nrm_arr[:, 0]
            nrm_arr[:, 2] = -nrm_arr[:, 2]

            pmin, pmax = pos_arr.min(axis=0), pos_arr.max(axis=0)
            for k in range(3):
                min_b[k] = min(min_b[k], float(pmin[k]))
                max_b[k] = max(max_b[k], float(pmax[k]))

            surf_off = len(bin_buf)
            bin_buf += pos_arr.astype("<f4").tobytes()
            bin_buf += nrm_arr.astype("<f4").tobytes()
            bin_buf += uv0.astype("<f4").tobytes()
            bin_buf += uv1.astype("<f4").tobytes()
            idx_cw = indices.astype("<i4").reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
            bin_buf += idx_cw.tobytes()

            # Resolve textures strictly from S4 runtime vsngCharaBasic material
            rm = rt_mats.get(sm.material_label)
            diff_p = norm_p = met_p = rgh_p = emi_p = ""
            if rm:
                ao_k = rm.textures.get("ambientocclusion", "")
                ao_src = ctx.textures.get(ao_k, "")
                for slot, suffix in [("basecolor", "col"), ("normal", "nrm"), ("metallic", "met"), ("roughness", "rgh")]:
                    tk = rm.textures.get(slot, "")
                    src = ctx.textures.get(tk, "")
                    if src:
                        dst = os.path.join(tex_out, f"{tk}_{suffix}.png")
                        p = _prepare_tex(src, dst, suffix, ao_src if slot == "basecolor" else "")
                        if slot == "basecolor": diff_p = p
                        elif slot == "normal": norm_p = p
                        elif slot == "metallic": met_p = p
                        elif slot == "roughness": rgh_p = p
                ek = rm.textures.get("emissive", "")
                esrc = ctx.textures.get(ek, "")
                if esrc and os.path.exists(esrc):
                    earr = np.array(Image.open(esrc).convert("RGB"))
                    pct_lit = float((earr.max(axis=2) > 20).mean())
                    lbl_low = rm.label.lower()
                    # Dedicated eye/monitor emissive materials (e.g. emiMtl, emi_eye) have 100% lit textures;
                    # for general pbr*/colcon* atlases, only enable sparse (<50% lit) sensor emissives so
                    # full-body Trans-Am / Hyper-Mode tint maps don't wash out normal stance.
                    is_dedicated_emi = lbl_low.startswith("emi") and ("colcon" not in lbl_low) and ("pbr" not in lbl_low)
                    if int(earr.max()) > 8 and (is_dedicated_emi or pct_lit < 0.50):
                        emi_p = _prepare_tex(esrc, os.path.join(tex_out, f"{ek}_emi.png"), "emi")

            sdoc: Dict = {
                "name": f"{part.model_name}_{sm.subindex}_{sm.material_label}",
                "offset": surf_off,
                "vertices": len(pos_arr),
                "indices": len(indices),
                "diffuse": diff_p,
                "normal": norm_p,
                "metallic_texture": met_p,
                "roughness_texture": rgh_p,
                "alpha": False,
            }
            if emi_p:
                sdoc["emission"] = emi_p
                sdoc["emission_color"] = [1.0, 1.0, 1.0]
                sdoc["emission_energy"] = 2.0
            surfaces.append(sdoc)
            total_verts += len(pos_arr)
            total_tris += len(indices) // 3

    bin_path = os.path.join(out_dir, f"{stem}.bin")
    json_path = os.path.join(out_dir, f"{stem}.json")
    open(bin_path, "wb").write(bin_buf)
    doc = {
        "ms_code": ctx.ms_code,
        "action": asm.action,
        "bin": bin_path,
        "surfaces": surfaces,
        "bounds": [min_b, max_b],
        "vertices": total_verts,
        "triangles": total_tris,
        "sha256": hashlib.sha256(bin_buf).hexdigest(),
    }
    json.dump(doc, open(json_path, "w", encoding="utf-8"), indent=2)
    ctx.export_path = json_path
    return json_path
