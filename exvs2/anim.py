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

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Track:
    name: str
    flags: int
    frames: List[tuple] = field(default_factory=list)  # decoded values per frame


@dataclass
class Clip:
    name: str
    frame_count: float
    nodes: Dict[str, Dict[str, Track]] = field(default_factory=dict)  # bone/node -> track name -> Track


def _cstr(b: bytes, off: int) -> str:
    end = b.find(b"\x00", off)
    return b[off:end].decode("ascii", "replace") if end >= 0 else ""


def decode_compressed(data: bytes, flags: int) -> List[tuple]:
    raise NotImplementedError(f"MINA v1.2 compressed track 0x{flags:x}: frame stream not reversed yet")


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
            flags = struct.unpack_from("<I", data, 0)[0]
            tr = Track(tname, flags)
            if flags == 0x4003:
                tr.frames = [struct.unpack_from("<4f", data, 4)]
            elif flags == 0x3003:
                tr.frames = [struct.unpack_from("<3f", data, 4)]
            elif flags in (0x4409, 0x3409):
                n = 4 if flags == 0x4409 else 3
                first = struct.unpack_from(f"<{n}f", data, 24)
                tr.frames = decode_compressed(data, flags) if full else [first]
            elif full:
                tr.frames = decode_compressed(data, flags)
            tracks[tname] = tr
        clip.nodes[bone] = tracks
    return clip
