"""MINA v1.2 animation codec (.nuanmx / .nuanmb inside anim packages).

KNOWN (verified on Perfect Strike, Dragon Gundam, Alyzeus kamae clips):
  chunk: 'HBSS' ... +0x10 'MINA' u16 major=1 u16 minor=2
  +0x18 rel->name, +0x30 rel->nodes, +0x38 node count, +0x40 rel->track table, +0x48 track count
  node (32 B): u64 rel->bone name, u64 pad, u64 rel->tracks, u64 track count   (rel base = node+0 / node+16)
  track ref (16 B): u64 rel->track name ('Rotate'|'Translate'|'Scale'|'CompensateScale'|'Visibility'), u64 index
  table entry (16 B): u64 rel->data, u64 data size      (rel base = entry address)
  data u32 flags: 0x4003 const quat (4f at +4) | 0x3003 const vec3 (3f at +4) | 0x1013 const bool/compensate
                  0x4409 / 0x3409 compressed: 24-byte header, then frame-0 value; compressed frame stream follows
UNKNOWN: compressed frame stream (bit widths / quantization) -> decode_compressed().
Frame 0 alone is NOT acceptable for poses that start mid-motion; S5 needs the full decode.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# Precomputed DCT-IV basis tables matching vsac29.exe nu::DecompressCurve::Initialize (0x140053790):
# basis[ng - 1][i][j] = sqrt(2 / N) * cos(pi / N * (i + 0.5) * (j + 0.5)), N = 4 * ng, ng in 1..8
_DCT4_BASIS: Dict[int, List[List[float]]] = {}


def _get_dct4_basis(ng: int) -> List[List[float]]:
    tbl = _DCT4_BASIS.get(ng)
    if tbl is None:
        n = ng * 4
        coef = math.sqrt(2.0 / n)
        pi_n = math.pi / n
        tbl = [
            [coef * math.cos(pi_n * (i + 0.5) * (j + 0.5)) for j in range(n)]
            for i in range(n)
        ]
        _DCT4_BASIS[ng] = tbl
    return tbl


def _eval_dct4_residual(rem: bytes, off: int, step_scale: float, local_idx: int, dim: int, seg_len: int) -> List[float]:
    """Exact port of vsac29.exe nu::DecompressCurve residual decoder (0x140054430)."""
    if local_idx <= 0 or local_idx >= seg_len or dim <= 0 or off >= len(rem):
        return [0.0] * dim
    row_idx = local_idx - 1
    pos = off
    out: List[float] = []
    for _ in range(dim):
        if pos + 8 > len(rem):
            out.append(0.0)
            continue
        s0 = struct.unpack_from("<H", rem, pos)[0] / 65535.0 * step_scale
        s1 = struct.unpack_from("<H", rem, pos + 2)[0] / 65535.0 * s0
        s2 = rem[pos + 4] / 255.0 * s1
        b5, b6, b7 = rem[pos + 5], rem[pos + 6], rem[pos + 7]
        pos += 8
        n16, n8 = b5 >> 4, b5 & 0xF
        n4, n0 = b6 >> 4, b6 & 0xF
        k0, k1 = b7 >> 4, b7 & 0xF
        k2 = max(0, 8 - k0 - k1)
        scales = [s0] * k0 + [s1] * k1 + [s2] * k2
        ng = n16 + n8 + n4 + n0
        if ng <= 0 or ng > 8:
            out.append(0.0)
            continue
        basis_tbl = _get_dct4_basis(ng)
        if row_idx >= len(basis_tbl):
            out.append(0.0)
            continue
        brow = basis_tbl[row_idx]
        acc = 0.0
        g = 0
        for _ in range(n16):
            if pos + 8 > len(rem):
                break
            vs = struct.unpack_from("<4h", rem, pos)
            pos += 8
            sc = scales[g] / 32767.0
            b0 = g * 4
            acc += (vs[0] * brow[b0] + vs[1] * brow[b0 + 1] + vs[2] * brow[b0 + 2] + vs[3] * brow[b0 + 3]) * sc
            g += 1
        for _ in range(n8):
            if pos + 4 > len(rem):
                break
            vs = struct.unpack_from("<4b", rem, pos)
            pos += 4
            sc = scales[g] / 127.0
            b0 = g * 4
            acc += (vs[0] * brow[b0] + vs[1] * brow[b0 + 1] + vs[2] * brow[b0 + 2] + vs[3] * brow[b0 + 3]) * sc
            g += 1
        for _ in range(n4 // 2):
            if pos + 4 > len(rem):
                break
            bs = rem[pos : pos + 4]
            pos += 4
            # Order matches 0x140054839..0x14005495f: 2 groups of 4 nibbles
            nib_a = (bs[0] & 0xF, bs[0] >> 4, bs[1] & 0xF, bs[1] >> 4)
            nib_b = (bs[2] & 0xF, bs[2] >> 4, bs[3] & 0xF, bs[3] >> 4)
            for nibs in (nib_a, nib_b):
                sc = scales[g] * 0.125
                b0 = g * 4
                acc += (
                    (nibs[0] - 8.0) * brow[b0]
                    + (nibs[1] - 8.0) * brow[b0 + 1]
                    + (nibs[2] - 8.0) * brow[b0 + 2]
                    + (nibs[3] - 8.0) * brow[b0 + 3]
                ) * sc
                g += 1
        out.append(acc)
    return out


@dataclass
class Track:
    name: str
    flags: int
    frames: List[tuple] = field(default_factory=list)  # decoded values per keyframe
    key_frames: List[int] = field(default_factory=list)  # frame index for each entry in frames (empty = dense 0..N-1)


@dataclass
class Clip:
    name: str
    frame_count: float
    nodes: Dict[str, Dict[str, Track]] = field(default_factory=dict)  # bone/node -> track name -> Track


def _cstr(b: bytes, off: int) -> str:
    end = b.find(b"\x00", off)
    return b[off:end].decode("ascii", "replace") if end >= 0 else ""


def decode_compressed(data: bytes, flags: int) -> Tuple[List[tuple], List[int]]:
    """Decode ALL keyframes of a MINA v1.2 track using vsac29.exe's exact DecompressCurve (0x140053930).
    Returns (values_list, key_frame_indices)."""
    dim = (flags >> 12) & 0xF
    mode = (flags >> 8) & 0xF
    codec = flags & 0xF
    if dim not in (1, 2, 3, 4):
        return [], []
    if codec == 3:
        if 4 + dim * 4 <= len(data):
            return [struct.unpack_from(f"<{dim}f", data, 4)], [0]
        return [], []

    key_cnt = struct.unpack_from("<I", data, 4)[0]
    if key_cnt == 0:
        return [], []

    if mode == 3:
        # Sparse frame indices (u8[key_cnt] at +0x0C, padded to 4B)
        kframes = list(data[12 : 12 + key_cnt])
        payload_off = (12 + key_cnt + 3) & ~3
    else:
        # Dense frames 0..key_cnt-1
        kframes = list(range(key_cnt))
        payload_off = 12

    if codec == 0:
        # Uncompressed float32 array
        vals = []
        for i in range(key_cnt):
            o = payload_off + i * dim * 4
            if o + dim * 4 <= len(data):
                vals.append(struct.unpack_from(f"<{dim}f", data, o))
        return vals, kframes[: len(vals)]

    if codec in (8, 9):
        step_scale = struct.unpack_from("<f", data, payload_off)[0]
        if codec == 8:
            num_segs = 1
            seg_offs: List[int] = []
            ep_off = (payload_off + 7) & ~3
        else:
            num_segs = struct.unpack_from("<H", data, payload_off + 4)[0]
            if num_segs < 1:
                num_segs = 1
            seg_offs = [struct.unpack_from("<H", data, payload_off + 6 + s * 2)[0] for s in range(max(0, num_segs - 1))]
            ep_off = (payload_off + 6 + max(0, num_segs - 1) * 2 + 3) & ~3

        n_eps = num_segs + 1
        res_base = ep_off + n_eps * dim * 4
        if res_base > len(data):
            return [], []
        eps = [struct.unpack_from(f"<{dim}f", data, ep_off + i * dim * 4) for i in range(n_eps)]

        vals = []
        for ki in range(key_cnt):
            seg = ki // 33
            if seg >= num_segs:
                seg = num_segs - 1
            local_i = ki - seg * 33
            seg_len = 33 if (seg + 1 < num_segs) else max(1, (key_cnt - 1) - seg * 33)
            u = min(1.0, local_i / float(seg_len)) if seg_len > 0 else 0.0
            ep0, ep1 = eps[seg], eps[min(seg + 1, n_eps - 1)]
            if seg == 0:
                r_off = res_base
            else:
                so_w = seg_offs[seg - 1] if (seg - 1) < len(seg_offs) else 0
                r_off = (res_base + so_w * 4) if so_w > 0 else len(data)
            res = _eval_dct4_residual(data, r_off, step_scale, local_i, dim, seg_len)
            v = tuple(ep0[c] + (ep1[c] - ep0[c]) * u + res[c] for c in range(dim))
            if dim == 4:
                nrm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3])
                if nrm > 1e-6:
                    v = (v[0] / nrm, v[1] / nrm, v[2] / nrm, v[3] / nrm)
            vals.append(v)
        return vals, kframes
    return [], []


def sample_track(tr: Track, frame_t: float) -> Optional[tuple]:
    """Sample a decoded Track at continuous frame time frame_t."""
    if not tr.frames:
        return None
    if len(tr.frames) == 1:
        return tr.frames[0]
    kf = tr.key_frames if tr.key_frames else list(range(len(tr.frames)))
    if frame_t <= kf[0]:
        return tr.frames[0]
    if frame_t >= kf[-1]:
        return tr.frames[-1]
    # Find bracketing keyframes
    i0 = 0
    for i in range(len(kf) - 1):
        if kf[i] <= frame_t <= kf[i + 1]:
            i0 = i
            break
    i1 = min(i0 + 1, len(tr.frames) - 1)
    dt = kf[i1] - kf[i0]
    u = (frame_t - kf[i0]) / float(dt) if dt > 0 else 0.0
    v0, v1 = tr.frames[i0], tr.frames[i1]
    if len(v0) == 4:
        # Shortest-arc nlerp for unit quaternions
        dot = v0[0] * v1[0] + v0[1] * v1[1] + v0[2] * v1[2] + v0[3] * v1[3]
        if dot < 0.0:
            v1 = (-v1[0], -v1[1], -v1[2], -v1[3])
        q = tuple(v0[c] + (v1[c] - v0[c]) * u for c in range(4))
        nrm = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        return tuple(c / nrm for c in q) if nrm > 1e-6 else v0
    return tuple(v0[c] + (v1[c] - v0[c]) * u for c in range(len(v0)))


def parse_clip(chunk: bytes, full: bool = True) -> Clip:
    magic, major, minor = struct.unpack_from("<4sHH", chunk, 0x10)
    if magic != b"MINA" or (major, minor) != (1, 2):
        raise ValueError(f"not MINA v1.2: {magic} {major}.{minor}")
    name = _cstr(chunk, 0x18 + struct.unpack_from("<Q", chunk, 0x18)[0])
    frame_count = struct.unpack_from("<f", chunk, 0x24)[0]
    nodes_off = 0x30 + struct.unpack_from("<Q", chunk, 0x30)[0]
    n_nodes = struct.unpack_from("<Q", chunk, 0x38)[0]
    tbl_off = 0x40 + struct.unpack_from("<Q", chunk, 0x40)[0]
    clip = Clip(name, frame_count)
    for i in range(n_nodes):
        no = nodes_off + i * 32
        n_rel, _, t_rel, t_cnt = struct.unpack_from("<QQQQ", chunk, no)
        bone = _cstr(chunk, no + n_rel)
        tracks: Dict[str, Track] = {}
        for j in range(t_cnt):
            to = no + 16 + t_rel + j * 16
            tn_rel, tidx = struct.unpack_from("<QQ", chunk, to)
            tname = _cstr(chunk, to + tn_rel)
            eo = tbl_off + tidx * 16
            d_rel, d_sz = struct.unpack_from("<QQ", chunk, eo)
            data = chunk[eo + d_rel: eo + d_rel + d_sz]
            if len(data) < 4:
                continue
            flags = struct.unpack_from("<I", data, 0)[0]
            tr = Track(tname, flags)
            if full:
                tr.frames, tr.key_frames = decode_compressed(data, flags)
            elif flags == 0x4003:
                tr.frames = [struct.unpack_from("<4f", data, 4)]
            elif flags == 0x3003:
                tr.frames = [struct.unpack_from("<3f", data, 4)]
            elif flags in (0x4408, 0x3408, 0x4409, 0x3409, 0x4300, 0x3300, 0x4308, 0x4309, 0x3308, 0x3309):
                n = 4 if (flags >> 12) == 4 else 3
                mode = (flags >> 8) & 0xF
                codec = flags & 0xF
                key_cnt = struct.unpack_from("<I", data, 4)[0]
                payload_off = ((12 + key_cnt + 3) & ~3) if mode == 3 else 12
                if codec == 0:
                    val_off = payload_off
                elif codec == 8:
                    val_off = (payload_off + 7) & ~3
                else:  # codec == 9: exact vsac29.exe ep_off from num_segs
                    num_segs = struct.unpack_from("<H", data, payload_off + 4)[0] if payload_off + 6 <= len(data) else 1
                    if num_segs < 1:
                        num_segs = 1
                    val_off = (payload_off + 6 + max(0, num_segs - 1) * 2 + 3) & ~3
                if val_off + n * 4 <= len(data):
                    v = struct.unpack_from(f"<{n}f", data, val_off)
                    if n == 4:
                        nrm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3])
                        if nrm > 1e-6:
                            v = (v[0] / nrm, v[1] / nrm, v[2] / nrm, v[3] / nrm)
                    tr.frames = [v]
            tracks[tname] = tr
        clip.nodes[bone] = tracks
    return clip
