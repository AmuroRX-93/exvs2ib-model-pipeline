"""Texture codec: 46XT (TX64) trailing-footer textures -> lossless PNG.

KNOWN (verified on AGE-1 / Eclipse-F / Alyzeus):
  footer at off: '46XT' + name[64] + u32[10] = w, h, depth, fmt, unk, mips, z0, z1, dataSize, tag('TEX ')
  pixel data sits BEFORE the footer: blob[off - dataSize : off] (mip chain, level 0 first)
  fmt table: 0x4E5/0x4E0 BC7 | 0x4A5/0x4A0 BC3 | 0x485/0x480 BC1 | 0x180 BC4 | 0x4B0/0x4B5 BC5 | 0x400/0x405 RGBA8
NOTE: _srgb vs _unorm (low nibble 5 vs 0) must be carried into the material (colour space), not dropped.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import texture2ddecoder
from PIL import Image

FORMATS = {
    0x4E5: ("bc7", True), 0x4E0: ("bc7", False),
    0x4A5: ("bc3", True), 0x4A0: ("bc3", False),
    0x485: ("bc1", True), 0x480: ("bc1", False),
    0x4B5: ("bc5", True), 0x4B0: ("bc5", False),
    0x280: ("bc5", False),
    0x180: ("bc4", False),
    0x405: ("rgba8", True), 0x400: ("rgba8", False),
}


@dataclass
class Texture46XT:
    name: str
    width: int
    height: int
    fmt: int
    mips: int
    data: bytes

    @property
    def srgb(self) -> bool:
        return FORMATS.get(self.fmt, ("?", False))[1]


def read_46xt_footer(blob: bytes, off: int) -> Texture46XT:
    name = blob[off + 4: off + 68].split(b"\x00", 1)[0].decode("ascii", "replace").strip()
    w, h, _d, fmt, _u, mips, _z0, _z1, dsz, _tag = struct.unpack_from("<10I", blob, off + 68)
    # When dsz > 0 and a 64-byte (u32[16]) mip-level size table precedes '46XT', slice [off-64-dsz : off-64].
    if dsz > 0 and off >= dsz + 64:
        data_end = off - 64
        start = data_end - dsz
    elif dsz > 0:
        data_end = off
        start = max(0, off - dsz)
    else:
        start, data_end = 0, off
    return Texture46XT(name, w, h, fmt, mips, blob[start: data_end])


def read_hbss_xet(raw: bytes) -> Texture46XT:
    """Parse an SSBH 'HBSS ...  XET' (TEX v1 TANY) headered texture entry."""
    rel_n1 = struct.unpack_from("<Q", raw, 0x20)[0]
    name = raw[0x20 + rel_n1:].split(b"\x00", 1)[0].decode("ascii", "replace").strip()
    w, h, _d, fmt = struct.unpack_from("<4I", raw, 0x30)
    rel_layers = struct.unpack_from("<Q", raw, 0x48)[0]
    layers_off = 0x48 + rel_layers
    rel_mips, mips = struct.unpack_from("<2Q", raw, layers_off)
    mips_off = layers_off + rel_mips
    rel_mip0, _mip0_sz = struct.unpack_from("<2Q", raw, mips_off)
    data_start = mips_off + rel_mip0
    return Texture46XT(name, w, h, fmt, int(mips), raw[data_start:])


def decode(t: Texture46XT) -> Image.Image:
    kind = FORMATS.get(t.fmt, (None,))[0]
    if kind is None:
        raise ValueError(f"unknown 46XT format 0x{t.fmt:x} ({t.name})")
    if kind == "rgba8":
        return Image.frombytes("RGBA", (t.width, t.height), t.data[: t.width * t.height * 4])
    fn = getattr(texture2ddecoder, f"decode_{kind}")
    img = Image.frombytes("RGBA", (t.width, t.height), fn(t.data, t.width, t.height), "raw", "BGRA")
    return img.convert("L") if kind == "bc4" else img
