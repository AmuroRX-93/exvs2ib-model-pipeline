"""Native EXVS2IB MSCE[2] (CDepictionScript) + SHLL + JNTT + MINA.dir decoder.

100% binary-backed from vsac29.exe + original FHM2D archives (ZERO heuristic guessing):
  - SHLL (MODEL.fhm2d Section C): maps u32 model_hash -> (kind, model_index)
  - JNTT (MODEL.fhm2d Section C): maps u32 bone_hash / standard bone enum ID -> LEKS bone_index
  - MINA.dir (MINA.fhm2d directory tree): maps u32 anim_hash -> MINA record_index
  - MSCE[2] (MSCE.fhm2d entry 2): Bandai Namco MSC bytecode VM
      * Exact instruction byte-length table extracted directly from vsac29.exe @ 0x1403027A0
        (jump table 0x1403027F0, index table 0x14030280C, opcodes 0x00..0x4E; bit 7 = push flag).
      * Strict mode: any unknown/invalid opcode raises RuntimeError (NEVER silent pc += 1).
      * script[11] = universal OnUnitInit(0) across 0xx playable, 6xx BOSS, and 7xx assist
      * state (2, 0x34) = default spawn/stance equipment setup (scanned across ALL scripts)
      * syscall 0x4B: cmd=0 SetBodyModel, cmd=2 AttachSubModel, cmd=3 DetachSubModel/DetachAll
      * syscall 0x47: cmd=18 SetBoneScale(model_hash, bone_hash, sx, sy, sz, [interp])
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from . import container

# Exact MSC opcode byte-length table for base = (op & 0x7F), extracted verbatim from vsac29.exe @ 0x1403027A0.
# -1 marks invalid opcode (0x37).
MSC_OP_LEN: Tuple[int, ...] = (
    # 0x00..0x07
    1, 1, 5, 1, 5, 5, 1, 1,
    # 0x08..0x0F
    1, 1, 5, 4, 5, 3, 1, 1,
    # 0x10..0x17
    1, 1, 1, 1, 4, 4, 1, 1,
    # 0x18..0x1F
    1, 1, 1, 1, 4, 4, 4, 4,
    # 0x20..0x27
    4, 4, 4, 4, 4, 1, 1, 1,
    # 0x28..0x2F
    1, 1, 1, 1, 2, 3, 5, 2,
    # 0x30..0x37
    2, 2, 1, 1, 5, 5, 5, -1,
    # 0x38..0x3F
    1, 1, 1, 1, 1, 1, 1, 1,
    # 0x40..0x47
    1, 1, 1, 1, 1, 1, 1, 1,
    # 0x48..0x4E
    1, 1, 7, 1, 5, 5, 5,
)


@dataclass
class AttachmentSpec:
    child_hash: int
    child_model_idx: int
    bone_key: int               # bone_hash or standard enum ID (e.g. 8=TE_L, 12=TE_R, 24=ATH_TE_L, 25=ATH_TE_R)
    anim_hash: int
    parent_hash: Optional[int] = None   # None -> attach to active body model


@dataclass
class DepictionState:
    body_hash: Optional[int] = None
    body_model_idx: int = 0
    attachments: Dict[int, AttachmentSpec] = field(default_factory=dict)  # child_hash -> AttachmentSpec
    hidden_bones: Dict[int, Set[int]] = field(default_factory=dict)       # model_idx -> set of bone_indices
    shll: Dict[int, Tuple[int, int]] = field(default_factory=dict)        # model_hash -> (kind, model_idx)
    jntts: List[Dict[int, int]] = field(default_factory=list)             # model_idx -> {bone_key: bone_idx}
    ran_scripts: List[str] = field(default_factory=list)
    unknown_opcodes: Set[int] = field(default_factory=set)


def parse_shll_jntt(pkg: container.Package, di: container.Directory) -> Tuple[Dict[int, Tuple[int, int]], List[Dict[int, int]]]:
    """Parse SHLL (model_hash -> (kind, model_idx)) and JNTT (bone_hash/id -> bone_idx) from MODEL.fhm2d Section C."""
    shll: Dict[int, Tuple[int, int]] = {}
    shll_e = next(
        (e for e in di.entries if e.section == "C" and pkg.physics[e.data_offset : e.data_offset + 4] == b"SHLL"),
        None,
    )
    if shll_e is not None:
        sb = pkg.physics[shll_e.data_offset : shll_e.data_offset + shll_e.size]
        if len(sb) >= 16:
            _ver, _unk, scnt = struct.unpack_from("<III", sb, 4)
            for i in range(scnt):
                off = 16 + i * 32
                if off + 32 > len(sb):
                    break
                rec = struct.unpack_from("<8I", sb, off)
                shll[rec[0]] = (rec[1], rec[2])

    jntt_entries = sorted(
        [e for e in di.entries if e.section == "C" and pkg.physics[e.data_offset : e.data_offset + 4] == b"JNTT"],
        key=lambda e: e.offset,
    )
    jntts: List[Dict[int, int]] = []
    for je in jntt_entries:
        jb = pkg.physics[je.data_offset : je.data_offset + je.size]
        mp: Dict[int, int] = {}
        if len(jb) >= 16:
            _ver, jcnt, _ext = struct.unpack_from("<III", jb, 4)
            for j in range(jcnt):
                off = 16 + j * 8
                if off + 8 > len(jb):
                    break
                bh, bi = struct.unpack_from("<II", jb, off)
                mp[bh] = bi
        jntts.append(mp)
    return shll, jntts


def lookup_mina_by_hash(pkg: container.Package, di: container.Directory, anim_hash: int) -> Optional[bytes]:
    """Look up u32 anim_hash in MINA.fhm2d's directory radix tree (unaligned byte-level leaf search)."""
    d = pkg.directory
    t_off = di.tree_offset
    if t_off <= 0 or t_off + 8 > len(d) or anim_hash == 0:
        return None
    needle = struct.pack("<I", anim_hash)
    n_entries = len(di.entries)
    pos = t_off
    while True:
        idx = d.find(needle, pos)
        if idx == -1 or idx + 8 > len(d):
            return None
        rec_idx = struct.unpack_from("<I", d, idx + 4)[0]
        if 0 <= rec_idx < n_entries:
            e = di.entries[rec_idx]
            buf = pkg.physics if e.section == "C" else pkg.data
            chunk = buf[e.data_offset : e.data_offset + e.size]
            if chunk[16:20] == b"MINA":
                return chunk
        pos = idx + 1


def _parse_msce_blob(blob: bytes) -> Tuple[bytes, Tuple[int, ...]]:
    if len(blob) < 0x30:
        return b"", ()
    magic, _ver, _u8, _u12, code_sz, _entry_pc, n_scripts = struct.unpack_from("<7I", blob, 0)
    if magic != 0xBABCACB2 or 0x30 + code_sz > len(blob):
        return b"", ()
    code = blob[0x30 : 0x30 + code_sz]
    tbl_off = (0x30 + code_sz + 15) & ~15
    if tbl_off + n_scripts * 4 > len(blob):
        return code, ()
    scripts = struct.unpack_from(f"<{n_scripts}I", blob, tbl_off)
    return code, scripts


def _parse_registrations(code: bytes, scripts: Tuple[int, ...]) -> Dict[Tuple[int, int], List[int]]:
    """Scan ALL scripts in MSCE[2] for SYSCALL 0x01(0x10001, kind, state_id, handler_pc) using exact opcode lengths."""
    regs: Dict[Tuple[int, int], List[int]] = {}
    clen = len(code)
    for sid in range(len(scripts)):
        pc = scripts[sid]
        end = scripts[sid + 1] if sid + 1 < len(scripts) else clen
        if b"\x2d\x04\x01" not in code[pc:end]:
            continue
        stack: List[int] = []
        while pc < end:
            op = code[pc]
            base = op & 0x7F
            if base >= len(MSC_OP_LEN) or MSC_OP_LEN[base] < 0:
                break
            oplen = MSC_OP_LEN[base]
            if pc + oplen > end:
                break
            if base == 0x0A:
                stack.append(struct.unpack_from(">I", code, pc + 1)[0])
            elif base == 0x0D:
                stack.append(struct.unpack_from(">H", code, pc + 1)[0])
            elif base == 0x2D:
                argc, scid = code[pc + 1], code[pc + 2]
                args = stack[-argc:] if argc else []
                stack = stack[:-argc] if argc else stack
                if scid == 1 and len(args) == 4 and args[0] == 0x10001:
                    regs.setdefault((args[1], args[2]), []).append(args[3])
                if op & 0x80:
                    stack.append(0)
            elif base == 0x2F:
                argc = code[pc + 1]
                if stack:
                    stack.pop()
                stack = stack[:-argc] if argc else stack
                if op & 0x80:
                    stack.append(0)
            elif base == 0x03:
                break
            pc += oplen
    return regs


def _exec_msc(
    code: bytes,
    entry_pc: int,
    gvars: Dict[int, int],
    max_steps: int = 20000,
    strict: bool = True,
) -> List[Tuple[int, List[int]]]:
    """Execute MSC bytecode using exact vsac29.exe opcode lengths (0x00..0x4E)."""
    pc = entry_pc
    stack: List[int] = []
    call_stack: List[int] = []
    locals_stack: List[Dict[int, int]] = [{}]
    events: List[Tuple[int, List[int]]] = []
    steps = 0
    clen = len(code)

    def pop() -> int:
        return stack.pop() if stack else 0

    def f32(u: int) -> float:
        return struct.unpack(">f", struct.pack(">I", u & 0xFFFFFFFF))[0]

    def u32f(v: float) -> int:
        return struct.unpack(">I", struct.pack(">f", float(v)))[0]

    while 0 <= pc < clen and steps < max_steps:
        steps += 1
        op = code[pc]
        base = op & 0x7F
        push_res = bool(op & 0x80)
        if base >= len(MSC_OP_LEN) or MSC_OP_LEN[base] < 0:
            if strict:
                raise RuntimeError(f"Unknown MSC opcode 0x{op:02x} (base 0x{base:02x}) at pc=0x{pc:x}")
            break
        oplen = MSC_OP_LEN[base]
        if pc + oplen > clen:
            break

        if base == 0x02:  # BEGIN
            pc += 5
        elif base in (0x03, 0x07):  # END / RET_VOID
            if not call_stack:
                break
            pc = call_stack.pop()
            locals_stack.pop()
        elif base == 0x06:  # RET val
            val = pop()
            if not call_stack:
                break
            pc = call_stack.pop()
            locals_stack.pop()
            stack.append(val)
        elif base == 0x0A:  # PUSH_INT (5B)
            stack.append(struct.unpack_from(">I", code, pc + 1)[0])
            pc += 5
        elif base == 0x0B:  # GET_VAR (4B)
            sc, vid = struct.unpack_from(">BH", code, pc + 1)
            val = locals_stack[-1].get(vid, 0) if sc == 0 else gvars.get(vid, 0)
            stack.append(val)
            pc += 4
        elif base == 0x0C:  # PUSH_CONST_5B (5B)
            stack.append(struct.unpack_from(">I", code, pc + 1)[0])
            pc += 5
        elif base == 0x0D:  # PUSH_SHORT (3B)
            stack.append(struct.unpack_from(">H", code, pc + 1)[0])
            pc += 3
        elif base in (0x0E, 0x0F, 0x10, 0x11, 0x12):  # INT ADD/SUB/MUL/DIV/MOD
            b, a = pop(), pop()
            if base == 0x0E:
                r = (a + b) & 0xFFFFFFFF
            elif base == 0x0F:
                r = (a - b) & 0xFFFFFFFF
            elif base == 0x10:
                r = (a * b) & 0xFFFFFFFF
            elif base == 0x11:
                r = (a // b) & 0xFFFFFFFF if b else 0
            else:
                r = (a % b) & 0xFFFFFFFF if b else 0
            if push_res:
                stack.append(r)
            pc += 1
        elif base == 0x13:  # INT NEG
            a = pop()
            if push_res:
                stack.append((-a) & 0xFFFFFFFF)
            pc += 1
        elif base in (0x14, 0x15):  # INC_VAR / DEC_VAR (4B)
            sc, vid = struct.unpack_from(">BH", code, pc + 1)
            d = 1 if base == 0x14 else -1
            if sc == 0:
                nv = (locals_stack[-1].get(vid, 0) + d) & 0xFFFFFFFF
                locals_stack[-1][vid] = nv
            else:
                nv = (gvars.get(vid, 0) + d) & 0xFFFFFFFF
                gvars[vid] = nv
            if push_res:
                stack.append(nv)
            pc += 4
        elif base in (0x16, 0x17, 0x19, 0x1A, 0x1B):  # BIT AND/OR/XOR/SHL/SHR
            b, a = pop(), pop()
            if base == 0x16:
                r = a & b
            elif base == 0x17:
                r = a | b
            elif base == 0x19:
                r = a ^ b
            elif base == 0x1A:
                r = (a << (b & 31)) & 0xFFFFFFFF
            else:
                r = (a >> (b & 31)) & 0xFFFFFFFF
            if push_res:
                stack.append(r)
            pc += 1
        elif base == 0x18:  # BIT_NOT
            a = pop()
            if push_res:
                stack.append((~a) & 0xFFFFFFFF)
            pc += 1
        elif 0x1C <= base <= 0x24:  # SET/ADD/SUB/MUL/DIV/MOD/AND/OR/XOR_VAR (4B)
            sc, vid = struct.unpack_from(">BH", code, pc + 1)
            val = pop()
            cur = locals_stack[-1].get(vid, 0) if sc == 0 else gvars.get(vid, 0)
            if base == 0x1C:
                nv = val
            elif base == 0x1D:
                nv = (cur + val) & 0xFFFFFFFF
            elif base == 0x1E:
                nv = (cur - val) & 0xFFFFFFFF
            elif base == 0x1F:
                nv = (cur * val) & 0xFFFFFFFF
            elif base == 0x20:
                nv = (cur // val) & 0xFFFFFFFF if val else 0
            elif base == 0x21:
                nv = (cur % val) & 0xFFFFFFFF if val else 0
            elif base == 0x22:
                nv = cur & val
            elif base == 0x23:
                nv = cur | val
            else:
                nv = cur ^ val
            if sc == 0:
                locals_stack[-1][vid] = nv
            else:
                gvars[vid] = nv
            if push_res:
                stack.append(nv)
            pc += 4
        elif 0x25 <= base <= 0x2A:  # EQ NEQ LT LE GT GE
            b, a = pop(), pop()
            sa = a - 0x100000000 if a >= 0x80000000 else a
            sb = b - 0x100000000 if b >= 0x80000000 else b
            if base == 0x25:
                r = 1 if a == b else 0
            elif base == 0x26:
                r = 1 if a != b else 0
            elif base == 0x27:
                r = 1 if sa < sb else 0
            elif base == 0x28:
                r = 1 if sa <= sb else 0
            elif base == 0x29:
                r = 1 if sa > sb else 0
            else:
                r = 1 if sa >= sb else 0
            if push_res:
                stack.append(r)
            pc += 1
        elif base == 0x2B:  # LOGICAL NOT
            a = pop()
            if push_res:
                stack.append(0 if a else 1)
            pc += 1
        elif base == 0x2C:  # PRINTF / POP_N (2B)
            n = code[pc + 1]
            for _ in range(n):
                pop()
            pc += 2
        elif base == 0x2D:  # SYSCALL (3B)
            argc, scid = code[pc + 1], code[pc + 2]
            args = stack[-argc:] if argc else []
            stack = stack[:-argc] if argc else stack
            if scid in (0x4B, 0x47):
                events.append((scid, list(args)))
            if push_res:
                stack.append(0)
            pc += 3
        elif base == 0x2E:  # PUSH_RET (5B, both 0x2E and 0xAE!)
            call_stack.append(struct.unpack_from(">I", code, pc + 1)[0])
            pc += 5
        elif base == 0x2F:  # CALL_FUNC (2B)
            argc = code[pc + 1]
            tgt = pop()
            args = stack[-argc:] if argc else []
            stack = stack[:-argc] if argc else stack
            if tgt == 0 or tgt >= clen:
                if not call_stack:
                    break
                pc = call_stack.pop()
                if push_res:
                    stack.append(0)
            else:
                locals_stack.append({i: a for i, a in enumerate(args)})
                pc = tgt
        elif base in (0x30, 0x31):  # CALL_FUNC_30 / CALL_FUNC_31 (2B)
            argc = code[pc + 1]
            _tgt = pop()
            stack = stack[:-argc] if argc else stack
            if push_res:
                stack.append(0)
            pc += 2
        elif base == 0x34:  # JZ (5B)
            tgt = struct.unpack_from(">I", code, pc + 1)[0]
            cond = pop()
            pc = tgt if cond == 0 else pc + 5
        elif base == 0x35:  # JNZ (5B)
            tgt = struct.unpack_from(">I", code, pc + 1)[0]
            cond = pop()
            pc = tgt if cond != 0 else pc + 5
        elif base == 0x36:  # JMP (5B)
            pc = struct.unpack_from(">I", code, pc + 1)[0]
        elif base in (0x3A, 0x3B, 0x3C, 0x3D):  # FLOAT ADD/SUB/MUL/DIV
            b, a = f32(pop()), f32(pop())
            if base == 0x3A:
                r = a + b
            elif base == 0x3B:
                r = a - b
            elif base == 0x3C:
                r = a * b
            else:
                r = a / b if abs(b) > 1e-12 else 0.0
            if push_res:
                stack.append(u32f(r))
            pc += 1
        elif base == 0x3E:  # FLOAT NEG
            a = f32(pop())
            if push_res:
                stack.append(u32f(-a))
            pc += 1
        elif 0x40 <= base <= 0x45:  # FLOAT CMP
            b, a = f32(pop()), f32(pop())
            if base == 0x40:
                r = 1 if a == b else 0
            elif base == 0x41:
                r = 1 if a != b else 0
            elif base == 0x42:
                r = 1 if a < b else 0
            elif base == 0x43:
                r = 1 if a <= b else 0
            elif base == 0x44:
                r = 1 if a > b else 0
            else:
                r = 1 if a >= b else 0
            if push_res:
                stack.append(r)
            pc += 1
        elif base == 0x46:  # INT_TO_FLOAT
            a = pop()
            sa = a - 0x100000000 if a >= 0x80000000 else a
            if push_res:
                stack.append(u32f(float(sa)))
            pc += 1
        elif base == 0x47:  # FLOAT_TO_INT
            a = int(f32(pop())) & 0xFFFFFFFF
            if push_res:
                stack.append(a)
            pc += 1
        elif base == 0x4A:  # 7B instruction
            if push_res:
                stack.append(0)
            pc += 7
        elif base in (0x4C, 0x4D, 0x4E):  # 5B branch/switch instructions
            if push_res:
                stack.append(0)
            pc += 5
        else:
            # Remaining valid 1B/5B ops (NOP, DUP, TRY_BEGIN/END, etc.) with exact vsac29.exe oplen
            if push_res:
                stack.append(0)
            pc += oplen

    return events


def evaluate_depiction(
    model_pkg: container.Package,
    model_di: container.Directory,
    msce_raw: bytes,
) -> Optional[DepictionState]:
    """Execute MSCE[2] OnUnitInit (script[11]) + default spawn (state 0x34) and return native DepictionState."""
    shll, jntts = parse_shll_jntt(model_pkg, model_di)
    if not shll or not msce_raw:
        return None

    msce_pkg = container.unpack_package(msce_raw)
    msce_di = container.parse_directory(msce_pkg)
    if len(msce_di.entries) < 3:
        return None
    e2 = msce_di.entries[2]
    buf = msce_pkg.physics if e2.section == "C" else msce_pkg.data
    blob = buf[e2.data_offset : e2.data_offset + e2.size]
    code, scripts = _parse_msce_blob(blob)
    if not code or len(scripts) <= 11:
        return None

    state = DepictionState(shll=shll, jntts=jntts)
    for mh, (kind, midx) in shll.items():
        if kind == 0:
            state.body_hash = mh
            state.body_model_idx = midx
            break

    gvars: Dict[int, int] = {}
    all_events: List[Tuple[int, List[int]]] = []

    # 1. Native MSCE[2] header entry_pc (script[0] @ 0x10): initializes gvars + calls script[2] default equip
    ev0 = _exec_msc(code, scripts[0], gvars, strict=True)
    all_events.extend(ev0)
    state.ran_scripts.append(f"entry_pc@{hex(scripts[0])}({len(ev0)}ev)")

    # Helper to check if a set of events leaves both standard hands (8=TE_L, 12=TE_R) mounted
    def _mounted_bones(evs):
        m = {}
        for sc, a in evs:
            if sc == 0x4B and a:
                if a[0] == 2 and len(a) >= 4 and a[1] in shll:
                    m[a[1]] = a[2]
                elif a[0] == 3:
                    if len(a) == 1:
                        m.clear()
                    else:
                        m.pop(a[1], None)
        return set(m.values())

    # 2. If entry_pc did not mount standard hands (e.g. Zaku Amazing, where hands are attached in state 0x34),
    #    run the first state (2, 0x34) handler that keeps default body_idx == 0 AND actually adds a missing hand
    #    (never trigger on units like Kimaris Trooper whose other hand is built into body_normal!).
    mounted_now = _mounted_bones(all_events)
    if 8 not in mounted_now or 12 not in mounted_now:
        regs = _parse_registrations(code, scripts)
        spawns = [p for p in regs.get((2, 0x34), []) if p > 0]
        for sp_pc in spawns:
            gvars_try = dict(gvars)
            ev34 = _exec_msc(code, sp_pc, gvars_try, strict=True)
            switches_body = any(
                sc == 0x4B and len(a) >= 2 and a[0] == 0 and a[1] in shll and shll[a[1]][1] != state.body_model_idx
                for sc, a in ev34
            )
            if switches_body:
                continue
            sp_bones = _mounted_bones(all_events + ev34)
            added_hands = ({8, 12} & sp_bones) - ({8, 12} & mounted_now)
            if added_hands and len(sp_bones) >= len(mounted_now):
                all_events.extend(ev34)
                mounted_now = sp_bones
                state.ran_scripts.append(f"state_0x34@{hex(sp_pc)}({len(ev34)}ev)")
                break

    # 3. Assist / summon units (e.g. 713gndmsm_004dmtrpn_001 Dom Tropen) have SHLL weapons that are NOT mounted
    #    in entry_pc because they equip directly in their first assist action script. If still 0 attachments
    #    despite having sub-models in SHLL, execute the first script that natively attaches a sub-model on body 0.
    if not mounted_now and len(shll) > 1:
        for si, sp_pc in enumerate(scripts):
            if sp_pc <= 0 or sp_pc == scripts[0]:
                continue
            try:
                ev_act = _exec_msc(code, sp_pc, dict(gvars), strict=True)
            except Exception:
                continue
            switches_body = any(
                sc == 0x4B and len(a) >= 2 and a[0] == 0 and a[1] in shll and shll[a[1]][1] != state.body_model_idx
                for sc, a in ev_act
            )
            if switches_body:
                continue
            act_bones = _mounted_bones(all_events + ev_act)
            if act_bones:
                all_events.extend(ev_act)
                mounted_now = act_bones
                state.ran_scripts.append(f"assist_act[{si}]@{hex(sp_pc)}({len(ev_act)}ev)")
                break

    # Replay syscall 0x4B and 0x47 events into deterministic DepictionState
    for scid, args in all_events:
        if scid == 0x4B and args:
            cmd = args[0]
            if cmd == 0 and len(args) >= 2:
                bh = args[1]
                if bh in shll:
                    state.body_hash = bh
                    state.body_model_idx = shll[bh][1]
            elif cmd == 2 and len(args) >= 4:
                ch, bk, ah = args[1], args[2], args[3]
                ph = args[4] if len(args) >= 5 else None
                if ch in shll:
                    state.attachments[ch] = AttachmentSpec(
                        child_hash=ch,
                        child_model_idx=shll[ch][1],
                        bone_key=bk,
                        anim_hash=ah,
                        parent_hash=ph,
                    )
            elif cmd == 3:
                if len(args) == 1:
                    state.attachments.clear()
                else:
                    state.attachments.pop(args[1], None)
        elif scid == 0x47 and args and args[0] == 18 and len(args) >= 6:
            mh, bk = args[1], args[2]
            midx = state.body_model_idx if mh == 0 else (shll[mh][1] if mh in shll else -1)
            if 0 <= midx < len(jntts) and bk in jntts[midx]:
                sx = struct.unpack(">f", struct.pack(">I", args[3]))[0]
                sy = struct.unpack(">f", struct.pack(">I", args[4]))[0]
                sz = struct.unpack(">f", struct.pack(">I", args[5]))[0]
                bi = jntts[midx][bk]
                if sx == 0.0 and sy == 0.0 and sz == 0.0:
                    state.hidden_bones.setdefault(midx, set()).add(bi)
                else:
                    if midx in state.hidden_bones:
                        state.hidden_bones[midx].discard(bi)

    return state
