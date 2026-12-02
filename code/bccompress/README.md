# bccompress

Sandbox for `mango::vulkan::TextureEncoder` — block-compressed texture encode from RGBA to a sampleable `VkImage`, then render.

Sibling to `gpujpeg` under `mango.extra/code/`.

## Status

- **Default: comparison grid** (gpujpeg-style) — ORIG + CPU + GPU e0..e3 for bc1/bc1a
- Tile HUD shows label + PSNR; console prints the full table + CSV rows
- Display uses CPU-decoded RGBA so eyes match PSNR (cherry-pick variants later)
- `--bench` / `--single` for one-backend metrics or classic A/B
- Formats: `bc1` `bc1a` `bc2` `bc3` `bc4` `bc5` `bc6h` `bc7` (compute on bc1/bc1a/bc3/bc4/bc5/bc6h UF/bc7 mode-6)
- **BC6H inputs:** native float decode (EXR / UltraHDR → FP16 or FP32 kept as-is; LDR promoted to FP16). Upload uses `R16G16B16A16_SFLOAT` or `R32G32B32A32_SFLOAT`. Result is `BC6H_UFLOAT`, not a float RGBA image.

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
| `src/quality.*` | PSNR / MSLE / abs-diff |
| `info/ROADMAP.md` | Phased R&D plan |
| `info/LICENSE-BC1.md` | BC1 kernel license notes |
| `info/LICENSE-BC6H.md` | BC6H kernel license notes |
| `info/LICENSE-BC7.md` | BC7 kernel license notes |
