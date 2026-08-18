# Sunset photo — 16x20 in canvas print masters

Rebuilt from the unedited 960x1280 phone JPEG (`1000021016.jpg`) into
print-ready files for a 16x20 in canvas.

## Files

| File | Use |
|---|---|
| `sunset_16x20_v2_300dpi.jpg` | Exact 16x20 in @ 300 DPI (4800x6000), sRGB, q97 no chroma subsampling. Upload this for a print with a border/frame. |
| `sunset_16x20_v2_gallerywrap_1.5in_300dpi.jpg` | Same image with 1.5 in mirrored bleed on every side (19x23 in total). Upload this for a stretched/gallery-wrap canvas so nothing from the picture is lost around the edges. |
| `preview_v2.jpg` | Small screen preview. |
| `stage1_grade.py` + `stage2_sr_export.py` | The processing pipeline (reproducible; needs numpy, scipy, pillow, opencv, tifffile). |

## What was done

- Worked from the **unedited** original (the edited version had crushed
  shadows and clipped color that cannot be recovered).
- Removed JPEG compression artifacts (NL-means) before any enlargement.
- Reconstructed the clipped red channel in the bright band above the horizon.
- De-banded the smooth sky gradient (8-bit gradients posterize badly at print size).
- Re-applied the dark/moody grade of the edited version with a print-safe
  curve: shadows bottom out around 10/255 instead of 0, highlights keep detail.
- Cropped 3:4 to 4:5 (76 px of empty sky trimmed from the top) for 16x20.
- Progressive Lanczos upscale to 4800x6000 with edge anti-aliasing,
  halo-clamped sharpening, fine photographic grain, and dithered 8-bit output.

## v2 changes (user feedback)

- Grade reworked to "punchy & dramatic" (variant A): deeper contrast and
  richer warm color, matching the user's own edit.
- Removed the magenta lens-flare veil over the cliff (estimated from
  silhouette pixels and subtracted; residual chroma neutralized).
- Upscale switched from Lanczos+IBP to EDSR x4 neural super-resolution
  (tiled with feathered blending), giving visibly crisper detail.
