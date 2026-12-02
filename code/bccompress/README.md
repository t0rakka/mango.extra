# bccompress

Sandbox for `mango::vulkan::TextureEncoder` — block-compressed texture encode from RGBA to a sampleable `VkImage`, then render.

Sibling to `gpujpeg` under `mango.extra/code/`.

## Milestone 1

- File → RGBA → **CPU** BC encode (`TextureCompression::compress`) → upload compressed `VkImage` → fullscreen quad
- Formats exposed: `bc1` `bc1a` `bc2` `bc3` `bc4` `bc5` `bc6h` `bc7`
- If the GPU cannot **sample** a format: CPU decompress + RGBA re-upload + loud warning (verification path)
- BC1 **compute** backend: stubbed (`encode_compute=n`); same API will enable it later

## Build

```bash
# against installed mango, or:
cmake --preset local-mango
cmake --build --preset local-mango
```

`local-mango` points `mango_DIR` at `../../../mango/build`.

## Run

```bash
./build/bccompress --list
./build/bccompress --format bc1 photo.png
./build/bccompress --format bc7 photo.png
```

Keys: `ESC` quit, `F` fullscreen.

## Layout

| File | Role |
|------|------|
| `src/texture_encoder.hpp/cpp` | Encoder façade + CPU path + display fallback |
| `src/bc1_compute.hpp/cpp` | Planned compute path (not wired) |
| `src/main.cpp` | Workbench window |
