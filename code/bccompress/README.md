# bccompress

Sandbox for `mango::vulkan::TextureEncoder` — block-compressed texture encode from RGBA to a sampleable `VkImage`, then render.

Sibling to `gpujpeg` under `mango.extra/code/`.

## Status

- **Default: comparison grid** (gpujpeg-style) — ORIG + CPU + GPU e0..e3 for bc1/bc1a
- Tile HUD shows label + PSNR; console prints the full table + CSV rows
- Display uses CPU-decoded RGBA so eyes match PSNR (cherry-pick variants later)
- `--bench` / `--single` for one-backend metrics or classic A/B
- Formats: `bc1` … `astc_niepp` `astc_niepp2` `astc_hdr` `astc_arm` / `astc_arm_WxH` (`astc` → niepp)
- **ETC/EAC compute:** `etc1` (baseline), `etc2` / `etc2_srgb` (I/D/T/H/P), `etc2_a1` / `etc2_a1_srgb` (punch-through), `etc2_rgba` / `etc2_rgba_srgb` (EAC α + ETC2 RGB), `eac` / `eac_signed`, `eac_rg` / `eac_rg_signed`. No mango CPU encode for these beyond `etc1`; quality via mango CPU decode. sRGB names share encode shaders with UNORM siblings.
- ASTC arm: `--block WxH` (4x4…12x12), `--effort 0..3` (astcenc-style: all block modes, dual plane, 2-partition, CEM 8/9). Quality-first.
- **Display:** prefers an HDR swapchain (`SurfaceFormatIntent::HDR`) and resolves a Float16 working buffer into it (iFap-style). `--sdr` forces SDR.
- **BC6H / `astc_hdr` inputs:** native float decode (EXR / UltraHDR → FP16 or FP32 kept as-is; LDR promoted to FP16). Upload uses `R16G16B16A16_SFLOAT` or `R32G32B32A32_SFLOAT`. `astc_hdr` / `astc_hdr_4x4` → `ASTC_4x4_SFLOAT_BLOCK` (separate from LDR ASTC codecs).

## Build

```bash
cmake --preset ninja   # or local-mango
cmake --build --preset ninja
```

## Run

```bash
./build/bccompress photo.png                          # comparison grid
./build/bccompress --format bc1 photo.png
./build/bccompress --bench --backend compute --effort 1 photo.png
./build/bccompress --bench --backend compute --format bc6h scene.exr
./build/bccompress --single --backend cpu photo.png   # one tile A/B
./build/bccompress --list
```

**Grid keys:** `0` overview · `1`–`N` focus tile · `D` abs-diff×8 · `F` fullscreen · `ESC` quit  
**Single keys:** `1` compressed · `2` original · `3` diff

## Layout

| Path | Role |
|------|------|
| `src/texture_encoder.*` | Encoder façade + CPU/compute dispatch + display |
| `src/bc1_compute.*` | BC1 compute pipeline (original GLSL) |
| `src/bc4_compute.*` | BC3/4/5 compute |
| `src/bc6h_compute.*` / `bc6h_mode11.glsl` | BC6H UF mode-11 (Narkowicz) |
| `src/bc7_compute.*` / `bc7_mode6.glsl` | BC7 mode-6 (ArmorPaint/bc7enc) |
| `src/etc1_compute.*` / `etc1_mode.glsl` | ETC1 I/D baseline |
| `src/etc2_compute.*` / `etc2_rgb.glsl` | ETC2 RGB I/D/T/H/P |
| `src/etc2_a1_compute.*` / `etc2_a1.glsl` | ETC2 punch-through A1 |
| `src/etc2_rgba_compute.*` / `etc2_rgba.glsl` | ETC2 RGBA (EAC α + RGB) |
| `src/eac_compute.*` / `eac_r11.glsl` | EAC R11 unsigned/signed |
| `src/eac_rg_compute.*` / `eac_rg11.glsl` | EAC RG11 unsigned/signed |
| `src/quality.*` | PSNR / MSLE / abs-diff |
| `info/ROADMAP.md` | Phased R&D plan |
| `info/LICENSE-BC1.md` | BC1 kernel license notes |
| `info/LICENSE-BC6H.md` | BC6H kernel license notes |
| `info/LICENSE-BC7.md` | BC7 kernel license notes |
| `info/LICENSE-ETC.md` | ETC1/ETC2/EAC kernel license notes |
