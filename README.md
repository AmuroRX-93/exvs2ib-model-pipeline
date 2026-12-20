# exvs2ib-model-pipeline

A gated, reverse-engineered 3D Mobile Suit extraction, PBR material, animation, transformation, and assembly pipeline for **Mobile Suit Gundam: Extreme Vs. 2 Infinite Boost (EXVS2IB / `vsac29`)**.

Every assembly, visibility, material, and animation rule is backed directly by native game binary tables and bytecode (`vsac29.exe`, `VGT1`, `MSCE`, `SHLL`, `JNTT`, `MINA v1.2`, `LTAM`, `BPLH`) — **zero heuristic name-guessing or per-unit hardcoded hacks**.

---

## Showcase

![EXVS2IB MSCE Native Assembly Showcase](docs/showcase_ms.png)
*Native `MSCE[2]` bytecode assembly & `ATH_S_*` switch-bone visibility (Ground Gundam, Earthree Gundam, Gundam AGE-FX, Gundam 00 Sky — rendered in Godot).*

![EXVS2IB Native MS-MA Transformation Showcase](docs/showcase_transforms.png)
*Native `MINA v1.2` DCT-IV multi-frame MS ↔ MA transformations (ZZ G-Fortress, Ex-S G-Cruiser, Aegis, Gaia, Harute, Delta Plus — rendered in Godot).*

---

## Features

| Stage | Module | Description |
| :--- | :--- | :--- |
| **S1** | `exvs2/container.py` | Unpacks `FHM2` / `.fhm2d` containers and parses the internal directory tree (`LDOM`, `LEKS`, `HSEM`, `LTAM`, `BPLH`, `46XT`, `MINA`, `MSCE`, `SHLL`, `JNTT`). |
| **S2** | `exvs2/geometry.py`, `exvs2/textures.py` | Restores SSBH files (`.numdlb`, `.nusktb`, `.numshb`, `.numatb`, `.nuhlpb`) and decodes `46XT` (BC1/BC3/BC4/BC5/BC7/RGBA8) textures using the exact **64-byte `u32[16]` mip-size table** preceding the 112-byte `46XT` footer. |
| **S3** | `exvs2/geometry.py` | Parses **MESH v1.8 (`HSEM`)** geometry with per-submesh `DrawElementType` at `+0x4C` (`0 = u16`, `1 = u32`), tangent/normal/UV0/UV1 streams, and skinning weights. |
| **S4** | `exvs2/material.py`, `exvs2/exporter.py` | Parses runtime `LTAM` (`vsngCharaBasic`, `vsngCharaHSVConvert`, etc.) PBR materials (`basecolor`, `normal`, `metallic`, `roughness`, `ambientocclusion`, `emissive`) with native **`ParamId.UseEmissiveMap` (`0x0032`)** and **`EmissiveScale` (`0x000a > 0.0`)** emissive gating. |
| **S5** | `exvs2/unit_table.py`, `exvs2/msce.py`, `exvs2/anim.py`, `exvs2/assembly.py` | Resolves all 1,171 unit resource bundles from **`VGT1` (`0x036B9E67.fhm2d`)**, executes native **`MSCE[2]` MSC bytecode** using the exact 79-entry opcode length table from `vsac29.exe @ 0x1403027A0`, decodes all 12/12 **`MINA v1.2`** track flags including **DCT-IV residual multi-frame curves** (`nu::DecompressCurve::Decompress`), evaluates **`BPLH` (`OrientConstraintData`)** helper-bone constraints, and mounts weapons/backpacks/hands via native `SHLL`/`JNTT` + `MSCE` rules. |
| **S6** | `exvs2/transform.py`, `exvs2/acceptance.py`, `exvs2/exporter.py` | Builds native MS ↔ MA transformation animation clips (`transform.py`), verifies strict zero-missing-hand / zero-unknown-opcode invariants (`acceptance.py`), and exports posed multi-surface meshes + PBR + emissive maps ready for Godot / 3D viewers. |

---

## Key Reverse-Engineering Notes

- **Exact `MSCE[2]` Bytecode VM (`exvs2/msce.py`)**:
  - Uses the exact 79-entry `MSC_OP_LEN` table extracted from `vsac29.exe @ 0x1403027A0` (strict mode, **0 unknown opcodes across all 467 playable & assist units**).
  - Executes unit initialization (`entry_pc` + `state (2, 0x34)` fallback when default hands are initialized in stand state) to determine exact mounted sub-models (`SHLL`), parent sockets (`JNTT`), and hidden `ATH_S_*` switch bones.
  - Handles `syscall 0x47 (cmd=18 SetBoneScale)` with **`mh == 0 → state.body_model_idx`** so mutually exclusive head/equipment toggles on the active body (e.g., Ground Gundam GM/Gundam head swap) are faithfully resolved.
- **Full `VGT1` Master Resource Table (`0x036B9E67.fhm2d`, `exvs2/unit_table.py`)**:
  - Custom XOR-`0xFF` magic (`a9b8abce` = `VGT1`), payload size `(sz - 0x28) // 24` yielding **1,171 records** `[MODEL, EFX, NUS3, VGT2, MSCE, MINA]` (including tail-VGT1 assist units).
- **Complete `MINA v1.2` + DCT-IV Curve Decompressor (`exvs2/anim.py`)**:
  - Reverse-engineered from `vsac29.exe` `nu::DecompressCurve::Decompress` (`0x140053930` / `0x140053790`).
  - Supports all 12/12 track flags (`0x*003`, `0x*300`, `0x*400`, `0x*308`, `0x*408`, `0x*309`, `0x*409`), full DCT-IV residual reconstruction for multi-frame transform/pose curves, and unit-quaternion normalization (`norm² = 1.0000`).
- **Native MS ↔ MA Transformation Exporter (`exvs2/transform.py`)**:
  - Pairs rigged transform bodies (`body_wave`, `body_trans`, `body_tr`, `body_tf`, `body_gabtr`, `body_dragon`) with their native `MINA` transform clips (`MS_STATIC_ROOT` bone 0 + animated skeleton bones `1..K`).
- **`46XT` Texture Mip-Size Table (`exvs2/textures.py`)**:
  - 64-byte `u32[16]` mip-size array immediately precedes the 112-byte `46XT` footer (`[off - 64 - dsz : off - 64]` when `dsz > 0`), eliminating 16px/32px horizontal UV/AO/normal shifts.
- **`HSEM` (`MESH v1.8`) Mixed Index Buffers (`exvs2/geometry.py`)**:
  - Per-submesh `DrawElementType` at object header `+0x4C` (`0 = uint16`, `1 = uint32`).
- **`BPLH` Helper-Bone Constraints (`exvs2/assembly.py`)**:
  - Evaluates native `.nuhlpb` `OrientConstraintData` with `target_parent == parent_bone_name2` guard to prevent double-rotation and thigh/skirt clipping.
- **Native `LTAM` Emissive Gating (`exvs2/exporter.py`)**:
  - Enables emissive maps strictly from native shader parameters (`ParamId.UseEmissiveMap 0x0032` & `EmissiveScale 0x000a > 0.0`).

---

## Requirements

- Python 3.10+
- `numpy`
- `Pillow`
- `ssbh_data_py`

```bash
pip install -r requirements.txt
```

---

## Usage

Point `EXVS2_DATA_DIR` to your legally obtained, unpacked EXVS2IB root directory (containing `data/x64/dplcache_release/*.fhm2d`):

```bash
export EXVS2_DATA_DIR="/path/to/vsac29"

# Run the 10-MS verification sample set (S1–S6)
python3 -m exvs2.pipeline --sample

# Run a single Mobile Suit
python3 -m exvs2.pipeline --ms 033gndage_001gnage1_001
```

Alternatively, if reading directly from an uncompressed (`Method=Copy, Solid=-`) `.7z` archive with a prebuilt offset index:

```bash
export EXVS2_ARCHIVE="/path/to/vsac29.7z"
export EXVS2_OFFSETS_JSON="/path/to/exvs2ib_offsets.json"
python3 -m exvs2.pipeline --ms 033gndage_001gnage1_001
```

---

## Legal / Disclaimer

This repository contains **only original reverse-engineered format parsers and conversion code**. **No game binaries, models, textures, animations, or copyrighted Bandai Namco / Sunrise assets are included.** You must supply your own legally obtained game files.

## License

MIT License — see [LICENSE](LICENSE).
