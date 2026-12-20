"""S1 - FHM2 container.

KNOWN (verified on AGE-1 0x0391FE72 and Perfect Strike 0xCBD42268):
  - Raw header (u64 x6): magic b9b7b2cd | version 0x00010002 | file size | directory unpacked size |
    directory packed size | 0.   Payload starts at +0x30.
  - Section A: directory = first raw-Deflate stream (AGE-1: 6,275 -> 41,884 bytes).
  - Section B: file data = raw-Deflate streams (big files split in 65,536-byte chunks, small files
    one stream each), zero-padded between streams. Concatenation = the 'blob' offsets refer to
    (first 46XT pixel data starts right after the directory, ~41,948).
  - Section C: one 4-byte file stored raw + raw-Deflate streams = Havok physics (SDKV20160200, hkxScene,
    ragdoll_* bodies/constraints). AGE-1: 36 streams, 165,796 bytes. Old code silently dropped it.
  - Any other layout is an ERROR (never skip silently).
UNKNOWN (to implement in parse_directory):
  - The unpacked blob starts with a typed directory. Evidence from AGE-1 (0x0391FE72.fhm2d):
      u32[0]=10, u32[4]=0x5328 (second table offset)
      from 0x20, 32-byte group descriptors [count, typeId, 0, 0, 0, totalSize, 0, align=16]:
        (4, 11, size 35,555,520)  (38, 12, 75,552)  (29, 13, 114,655)  (58, 14, 5,914,904)
        (29, 15, 15,696)  (29, 19, 9,576)  (29, 23, 72)
      AGE-1 has 29 LDOM/HSEM/LEKS and 58 LTAM -> group counts match chunk counts.
      After the descriptors: 12-byte records (u32 a, u32 groupOrParent, u32 offsetOrSize),
      e.g. (0,1,56496) (0,1,36640) ... (0,2,15328) ...; a second table at 0x5328.
    2026-12-19 probe (AGE-1 + Perfect Strike), group descriptor list ends when align != 16:
      AGE-1 : (4,t11,35555520) (38,t12,75552) (29,t13,114655) (58,t14,5914904) (29,t15,15696)
              (29,t19,9576) (29,t23,72) (1,t0,165856)
      P.Str.: (4,t11,24089952) (25,t12,32536) (9,t13,38223) (18,t14,2337720) (9,t15,4720)
              (9,t19,3752) (9,t23,72) (1,t0,187344)
      -> counts of t13/t15/t19/t23 == model count (29 / 9), t14 == 2x model count (58 / 18),
         t0 size ~= physics section (+48..+60) -> physics is a directory member.
      REJECTED hypothesis: "12-byte records right after descriptors = texture start offsets in data"
         (only 1/38 and 8/25 matched). Do not build on it.
    Goal: every file -> (type id, owning model/folder, offset, size). Pairing of
    LDOM/HSEM/LEKS/LTAM/textures MUST come from here, never from chunk order.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from typing import List

from .core import Check, Context, Stage, StageReport, read_archive_member

FHM2_MAGIC = b"\xb9\xb7\xb2\xcd"


@dataclass
class Entry:
    type_id: int
    group: int                # region index (descriptor order)
    offset: int               # offset inside the 16-aligned region layout (as stored in the directory)
    size: int                 # exact byte size (from deflate stream boundaries)
    data_offset: int = -1     # position inside Package.data (packed) or Package.physics
    section: str = "B"
    record_index: int = -1
    kind: str = ""             # 'TEX' | 'LEKS' | 'LTAM' | 'HSEM' | 'LDOM' | 'BPLH' | 'ANYD' | 'HKX'
    name: str = ""


TYPE_KIND = {11: "TEX", 12: "LEKS", 13: "LTAM", 14: "HSEM", 15: "LDOM", 19: "BPLH", 23: "ANYD", 0: "HKX"}


@dataclass
class Group:
    type_id: int
    size: int
    align: int
    count: int


@dataclass
class Directory:
    version: int = 0
    tree_offset: int = 0      # second table (serialised tree: names / folder membership) - NOT decoded yet
    groups: List[Group] = field(default_factory=list)
    entries: List[Entry] = field(default_factory=list)
    coverage: dict = field(default_factory=dict)


@dataclass
class Package:
    file_size: int
    directory: bytes          # section A
    data: bytes               # section B (blob)
    physics: bytes            # section C (Havok), may be empty
    stream_count: int
    streams: list = field(default_factory=list)   # [(section, data_offset, length)] uncompressed placement


def _inflate_at(raw: bytes, pos: int):
    dec = zlib.decompressobj(-15)
    out = dec.decompress(memoryview(raw)[pos:])
    if not dec.eof:
        raise ValueError(f"truncated deflate stream at {pos}")
    return out, len(raw) - len(dec.unused_data)


def unpack_package(raw: bytes) -> Package:
    if raw[:4] != FHM2_MAGIC:
        raise ValueError("not an FHM2 package")
    _magic, ver, fsize, dir_un, dir_pk, _z = struct.unpack_from("<6Q", raw, 0)
    if ver != 0x00010002 or fsize != len(raw):
        raise ValueError(f"unexpected FHM2 header ver=0x{ver:x} size={fsize} len={len(raw)}")
    directory, pos = _inflate_at(raw, 0x30)
    if len(directory) != dir_un or pos != 0x30 + dir_pk:
        raise ValueError(f"directory size mismatch {len(directory)}/{dir_un} packed_end={pos}")
    n, data, phys, streams, section = len(raw), bytearray(), bytearray(), 1, "B"
    streams_meta = []
    while pos < n:
        if raw[pos] == 0:
            # A raw-deflate stored block can legitimately begin with byte 0x00 (BFINAL=0, BTYPE=00);
            # only treat leading 0x00 bytes as inter-section padding when inflate at pos fails.
            try:
                chunk, pos = _inflate_at(raw, pos)
                tgt = data if section == "B" else phys
                streams_meta.append((section, len(tgt), len(chunk)))
                tgt.extend(chunk)
                streams += 1
                continue
            except zlib.error:
                while pos < n and raw[pos] == 0:
                    pos += 1
                if pos >= n:
                    break
        try:
            chunk, pos = _inflate_at(raw, pos)
        except zlib.error:
            if section != "B":
                raise ValueError(f"undecodable bytes at {pos} in section {section}")
            section = "C"  # Havok section starts with a 4-byte file stored raw (directory counts it)
            streams_meta.append(("C", len(phys), 4))
            phys.extend(raw[pos:pos + 4])
            streams += 1
            chunk, pos = _inflate_at(raw, pos + 4)
        tgt = data if section == "B" else phys
        streams_meta.append((section, len(tgt), len(chunk)))
        tgt.extend(chunk)
        streams += 1
    return Package(fsize, directory, bytes(data), bytes(phys), streams, streams_meta)


def unpack_fhm2(raw: bytes) -> bytes:
    """Back-compat: directory + data, exactly the byte layout the old blob offsets used."""
    p = unpack_package(raw)
    return p.directory + p.data


def _files_from_streams(streams, section):
    """A file = consecutive streams of 65,536 bytes closed by one shorter stream."""
    out, cur = [], None
    for sec, off, ln in streams:
        if sec != section:
            continue
        if cur is None:
            cur = [off, 0]
        cur[1] += ln
        if ln != 65536:
            out.append(tuple(cur))
            cur = None
    if cur:
        out.append(tuple(cur))
    return out


def parse_directory(pkg: "Package") -> Directory:
    """Header (u32): version, 0, 0, 0, treeOffset, 0, groupCount, fileCount, ?
    then groupCount x 32-byte descriptors at 0x24: typeId, 0, 0, 0, regionSize, 0, align, count
    then fileCount x 12-byte records: group, offsetInAlignedRegion, 0.
    Records are matched to real file boundaries (deflate streams) through the aligned layout;
    any mismatch raises - no fallback."""
    d = pkg.directory
    version, _, _, _, tree_off, _, n_groups, n_files, _ = struct.unpack_from("<9I", d, 0)
    di = Directory(version=version, tree_offset=tree_off)
    o = 0x24
    for _ in range(n_groups):
        t, _a, _b, _c, size, _z, align, count = struct.unpack_from("<8I", d, o)
        di.groups.append(Group(t, size, align, count))
        o += 32
    if sum(g.count for g in di.groups) != n_files:
        raise ValueError(f"descriptor counts {sum(g.count for g in di.groups)} != file count {n_files}")
    records = []
    for i in range(n_files):
        g, off, z = struct.unpack_from("<3I", d, o + i * 12)
        if g >= n_groups or z != 0:
            raise ValueError(f"bad record {i}: group={g} z={z}")
        records.append((i, g, off))
    # real files in data order, split into regions by group order
    phys_group = next((k for k, g in enumerate(di.groups) if g.type_id == 0), None) if pkg.physics else None
    rec_offs_by_group = {k: sorted(off for _, rg, off in records if rg == k) for k in range(n_groups)}

    def _consume_group_files(stream_list, s_idx, g_recs, align):
        out = []
        n_expected = len(g_recs)
        for j in range(n_expected):
            if s_idx >= len(stream_list):
                break
            exp_aligned = (g_recs[j + 1] - g_recs[j]) if (j + 1 < n_expected) else None
            start_off, cur_len = stream_list[s_idx][0], 0
            while s_idx < len(stream_list):
                _soff, sln = stream_list[s_idx]
                cur_len += sln
                s_idx += 1
                if sln != 65536:
                    break
                # A file whose exact size is a multiple of 65536 has no shorter closing stream;
                # stop when aligned length hits the next directory record boundary.
                if exp_aligned is not None and ((cur_len + align - 1) // align * align) == exp_aligned:
                    break
            out.append((start_off, cur_len))
        return out, s_idx

    data_streams = [(off, ln) for sec, off, ln in pkg.streams if sec == "B"]
    phys_streams = [(off, ln) for sec, off, ln in pkg.streams if sec == "C"]
    d_cursor = 0
    p_cursor = 0
    lookup = {}
    for k, g in enumerate(di.groups):
        if k == phys_group:
            files, p_cursor = _consume_group_files(phys_streams, p_cursor, rec_offs_by_group[k], g.align)
        else:
            files, d_cursor = _consume_group_files(data_streams, d_cursor, rec_offs_by_group[k], g.align)
        if len(files) != g.count:
            raise ValueError(f"group {k} (type {g.type_id}) expects {g.count} files, found {len(files)}")
        a = 0
        for doff, ln in files:
            lookup[(k, a)] = (doff, ln)
            a = (a + ln + g.align - 1) // g.align * g.align
        if abs(a - g.size) >= g.align:
            raise ValueError(f"group {k} aligned size {a} != descriptor {g.size}")
    if d_cursor != len(data_streams):
        raise ValueError(f"{len(data_streams) - d_cursor} data streams not covered by any group")
    for i, g, off in records:
        if (g, off) not in lookup:
            raise ValueError(f"record {i} (group {g}, offset {off}) does not hit a file start")
        doff, ln = lookup.pop((g, off))
        t = di.groups[g].type_id
        di.entries.append(Entry(t, g, off, ln, doff, "C" if g == phys_group else "B", i, TYPE_KIND.get(t, f"T{t}")))
    if lookup:
        raise ValueError(f"{len(lookup)} files have no directory record")
    # T1: byte coverage of the data section
    covered = sum(e.size for e in di.entries if e.section == "B")
    pcov = sum(e.size for e in di.entries if e.section == "C")
    di.coverage = {"data": (covered, len(pkg.data)), "physics": (pcov, len(pkg.physics))}
    return di


class ContainerStage(Stage):
    name, title = "S1", "FHM2 container"

    def run(self, ctx: Context) -> None:
        ctx.raw_package = read_archive_member(ctx.package_path)
        pkg = unpack_package(ctx.raw_package)
        ctx.extra["package"] = {"directory": len(pkg.directory), "data": len(pkg.data),
                                "physics": len(pkg.physics), "streams": pkg.stream_count}
        ctx.extra["physics"] = pkg.physics
        ctx.blob = pkg.directory + pkg.data
        ctx.extra["pkg"] = pkg
        ctx.directory = parse_directory(pkg)
        dc, dl = ctx.directory.coverage["data"]
        pc, pl = ctx.directory.coverage["physics"]
        ctx.extra.setdefault("theory", {})["T1_byte_coverage"] = {
            "ok": dc == dl and pc == pl,
            "detail": f"data {dc}/{dl}, physics {pc}/{pl}, {len(ctx.directory.entries)} files"}

    def verify(self, ctx: Context) -> StageReport:
        d: Directory = ctx.directory
        t1 = ctx.extra["theory"]["T1_byte_coverage"]
        checks = [
            Check("blob_unpacked", len(ctx.blob) > 0, f"{len(ctx.blob)} bytes"),
            Check("directory_nonempty", bool(d and d.entries), f"{len(d.entries) if d else 0} entries"),
            Check("T1_byte_coverage", t1["ok"], t1["detail"]),
        ]
        return StageReport(self.name, "PASS" if all(c.ok for c in checks) else "FAIL", checks)
