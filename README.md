# exvs2ib-model-pipeline

A gated, reverse-engineered 3D Mobile Suit extraction, PBR material, pose, and assembly pipeline for **Mobile Suit Gundam: Extreme Vs. 2 Infinite Boost (EXVS2IB / `vsac29`)**.

一套从零逆向、严格分阶段门禁校验的《机动战士高达 EXVS2 Infinite Boost》（`vsac29`）原生 3D 机体模型、PBR 材质、骨骼站姿与武装装配管线。

---

## Features / 核心特性

Every stage (`S1`–`S6`) is strictly gated: downstream stages never run on unverified upstream output, and every fix is systemic (zero per-unit hardcoded hacks).

| Stage | Module | Description |
| :--- | :--- | :--- |
| **S1** | `exvs2/container.py` | Unpacks `FHM2` / `.fhm2d` containers and parses the internal directory tree (`LDOM`, `LEKS`, `HSEM`, `LTAM`, `BPLH`, `46XT`, `MINA`). |
| **S2** | `exvs2/geometry.py`, `exvs2/textures.py` | Restores SSBH files (`.numdlb`, `.nusktb`, `.numshb`, `.numatb`, `.nuhlpb`) and decodes `46XT` (BC1/BC3/BC4/BC5/BC7/RGBA8) textures using the exact **64-byte `u32[16]` mip-size table** preceding the 112-byte `46XT` footer. |
| **S3** | `exvs2/geometry.py` | Parses **MESH v1.8 (`HSEM`)** geometry with per-submesh `DrawElementType` at `+0x4C` (`0 = u16`, `1 = u32`), tangent/normal/UV0/UV1 streams, and skinning weights. |
| **S4** | `exvs2/material.py` | Parses runtime `LTAM` (`vsngCharaBasic`, `vsngCharaHSVConvert`, etc.) PBR materials (`basecolor`, `normal`, `metallic`, `roughness`, `ambientocclusion`, `emissive`) including `dtype=3` (`Vector2`) and `dtype=4` (`Vector3`). |
| **S5** | `exvs2/unit_table.py`, `exvs2/anim.py`, `exvs2/assembly.py` | Resolves unit resource bundles from EXVS2IB's native **`VGT1` master table (`0x036B9E67.fhm2d`)**, evaluates `MINA v1.2` poses + native **`BPLH` (`OrientConstraintData`)** helper-bone constraints, mounts weapons/backpacks/hands via `ATH_*` sockets, and deduplicates mutually-exclusive `ATH_S_*` switch bones using naming + rest-pose 3D AABB overlap & numbered state groups. |
| **S6** | `exvs2/acceptance.py`, `exvs2/exporter.py` | Verifies geometry/material/assembly invariants and exports posed multi-surface meshes + PBR + dedicated `emi`/`emiMtl` emissive maps ready for Godot / 3D viewers. |

---

## Key Reverse-Engineering Notes / 关键格式逆向记录

- **`46XT` Texture Mip-Size Table**: A 64-byte `u32[16]` mip-size array sits immediately before the 112-byte `46XT` footer (`[off - 64 - dsz : off - 64]` when `dsz > 0`), eliminating the 16px/32px horizontal UV/AO/normal shift.
- **`HSEM` (`MESH v1.8`) Mixed Index Buffers**: Per-submesh `DrawElementType` at object header `+0x4C` (`0 = uint16`, `1 = uint32`) prevents exploded triangles on high-vertex submeshes.
- **`VGT1` Master Resource Table (`0x036B9E67.fhm2d`)**: Custom XOR-`0xFF` magic (`a9b8abce` = `VGT1`), containing 24-byte (`6 × u32`) records `[MODEL, EFX, NUS3, VGT2, MSCE, MINA]` mapping every unit's model package hash to its exact animation and script packages.
- **`BPLH` Helper-Bone Constraints**: Native `.nuhlpb` `OrientConstraintData` is evaluated with `target_parent == parent_bone_name2` guard so child bones are not double-rotated, eliminating thigh/skirt clipping.
- **Systemic `ATH_S_*` Switch-Bone Filtering**: Applies to both `body_normal` and mounted sub-models (backpacks/weapons), automatically hiding damaged/lose/win-only variants, `N`-prefix alt pairs, numbered state series (`1/2/3`), spatially-overlapping barrel/armor pairs, and detached-summon sub-models whose `ATH_S_*` set duplicates `body_normal`.

---

## Requirements / 依赖

- Python 3.10+
- `numpy`
- `Pillow`
- `ssbh_data_py`

```bash
pip install -r requirements.txt
```

---

## Usage / 使用方法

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
