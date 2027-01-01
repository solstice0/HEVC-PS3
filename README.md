# Movian MOD (PS3 Multi-Codec Cell SPU Video Player)

[![Platform](https://img.shields.io/badge/Platform-PlayStation%203-blue.svg)](https://en.wikipedia.org/wiki/PlayStation_3)
[![Architecture](https://img.shields.io/badge/Architecture-Cell%20B.E.%20(SPU)%20%2B%20RSX-lightgrey.svg)](https://en.wikipedia.org/wiki/Cell_(processor))
[![Codecs](https://img.shields.io/badge/SPU%20Codecs-HEVC%20%7C%20H.264%20Hi10%2FL5%20%7C%20VP9%20%7C%20VC--1-blueviolet.svg)](https://ffmpeg.org/)
[![Title ID](https://img.shields.io/badge/Title%20ID-HTSS00005-purple.svg)](https://rpcs3.net/)
[![License](https://img.shields.io/badge/License-GPLv3-red.svg)](LICENSE)

**Movian MOD** (`solstice0/Movian-MOD`) is a PlayStation 3 fork of [HEVC-PS3](https://github.com/fendimaharsi0-sketch/HEVC-PS3)  intended to be actively maintained and updated, with new features and improvements.

In addition to upstream's Cell SPU **H.265 / HEVC** decoder, this fork adds:
- Full Cell SPU **H.264 High 10** and **8-bit High@L5/L5.1** decoding (streams declined by Sony `cellVdec`)
- **VP9 Profile 0** decoding up to 4K (via **TEE VP9 0.4.12**)
- Hardware-accelerated **VC-1 Advanced Profile (AP@L3/L4)** via Sony `cellVdec` / `libsvc1d`
- **Restored Legacy Formats** including Theora, Cinepak, etc. via FFmpeg decoders (`video/ogg` MIME mapping)
- **Cg / `rsx-cgc`** RSX shaders (including CC/Vivid shaders)
- **DLNA / UPnP** re-enabled by default (disabled in Cruslan's fork; safe to leave enabled on a local network)
- **TMDB** metadata lookup enabled by default (TVDB disabled by default due to its legacy v1 API endpoint)
- Removal of unused non-PS3/disabled source files and legacy PSL1GHT v1 code

---

## Hardware-Accelerated Decoder Overview

### H.265 / HEVC (Main & Main 10 — 8-bit & 10-bit)
- **`spu_hevc_ent.elf`:** CABAC / residual syntax parsing (`hevc_spu_ent.c`) with Wavefront Parallel Processing (WPP) and atomic row work-stealing across SPEs.
- **`spu_hevc.elf`:** Intra/inter reconstruction (`hevc_spu_recon.c`), in-loop deblocking (`hevc_spu_deblock.c`), SAO (`hevc_spu_sao.c`), and 10-bit-to-8-bit Bayer dither packing directly into RSX-mapped XDR buffers (`hevc_spu_pack.c`).
- **Sources:** [`src/arch/ps3/ps3_hevc.c`](src/arch/ps3/ps3_hevc.c), [`src/arch/ps3/ps3_hevc_spu.c`](src/arch/ps3/ps3_hevc_spu.c), [`src/arch/ps3/spu_hevc/`](src/arch/ps3/spu_hevc/), [`ext/ffmpeg/libavcodec/hevc/`](ext/ffmpeg/libavcodec/hevc/).

### H.264 High 10 & 8-bit High@L5/L5.1 (CABAC, 4:2:0 Progressive)
- Hands off from Sony `cellVdec` (`src/arch/ps3/ps3_vdec.c`) when encountering High 10 / High 10 Intra profiles or 8-bit streams exceeding hardware ref-frame limits (720p `>9` refs, 1080p `>4` refs), with SPS profile/level fallback when containers report unknown values (`-99`).
- **Full Cell SPU Pipeline (1 CABAC SPE + 5 Pixel SPEs over a 2 MB lock-free ring):**
  - **`spu_h264_cabac.elf`:** CABAC entropy syntax parser (`h264_spu_cabac.c`) supporting 8-bit and 10-bit.
  - **`spu_h264.elf`:** Stage A motion derivation / `B_Direct`, SIMD 6-tap QPel / bilinear chroma MC, weighting, intra prediction, 4×4/8×8 IDCT, branchless SIMD in-LS deblocking (`h264_spu_pix.h`, `h264_spu_recon.c`), and zero-copy `'CELL'` packing (`h264_spu_pack.c` — 10-bit 2×2 Bayer dither or 8-bit async DMA copy).
- **Verified bit-exact** against FFmpeg across 1,360 frames (10-bit Gantz-O L5 `refs=12`, 8-bit Gantz-O L5 `refs=12`, 10-bit Trigun L4.2 `refs=6`).
- **Current scope:** Single-slice progressive CABAC 4:2:0 frames; unsupported streams fall back transparently to FFmpeg (`libav`). Standard 8-bit H.264 streams within `cellVdec` limits continue to use Sony `cellVdec`.
- **Sources:** [`src/arch/ps3/ps3_h264.c`](src/arch/ps3/ps3_h264.c), [`src/arch/ps3/ps3_h264_spu.c`](src/arch/ps3/ps3_h264_spu.c), [`src/arch/ps3/spu_h264/`](src/arch/ps3/spu_h264/), [`ext/ffmpeg/libavcodec/h264_slice.c`](ext/ffmpeg/libavcodec/h264_slice.c).

### VP9 (Profile 0, 8-bit 4:2:0, up to 4K)
- Integrates the standalone non-RSX **[TEE VP9 v0.4.12](https://github.com/TheErsysEnding/TEE-Decoder-PS3)** building block (`2 entropy + 4 pixel SPEs`, embedded stripped SPU images in `tv9_spu_images.c`) with zero-copy `'CELL'` display.
- **Dynamic Memory Tiers:** Allocates a 1 MB-aligned, refcounted LV2 picture pool outside Movian's TLSF heap and selects **720p**, **1080p**, **1440p**, or **4K** (`7/4` or `6/3`) tiers based on available LV2 + TLSF headroom, falling back to `libav` if memory is insufficient or the stream is Profiles 1–3.
- **Backpressure:** Caps simultaneously held GLW surfaces (`3` for ≤1440p, `2` for 4K) to avoid starving the decoder's reference pool.
- **Audio & Seek:** Accepts raw container packets directly (no B-frame reordering, superframes handled internally); audio remains on PPU via FFmpeg.
- **Sources:** [`src/arch/ps3/ps3_vp9.c`](src/arch/ps3/ps3_vp9.c), [`src/arch/ps3/tee_vp9/`](src/arch/ps3/tee_vp9/).

### VC-1 Advanced Profile (AP@L3 / AP@L4, Sony `cellVdec`)
- Loads `CELL_SYSMODULE_VDEC_AL` (`0x2b`) and `/dev_flash/sys/external/libsvc1d.sprx` on demand and decodes VC-1 Advanced Profile using 3 SPEs (`WMV3` and non-Advanced profiles fall back to software).
- Injects sequence/entry-point headers from extradata on start and after flush (prepending `00 00 01 0D` start codes when absent), preserves `libsvc1d`'s FIFO display order, and synthesizes monotonic PTS from initial DTS when container PTS is absent (e.g., `WVC1` in MKV).
- **Sources:** [`src/arch/ps3/ps3_vdec.c`](src/arch/ps3/ps3_vdec.c).

---

## Other Fork Changes
- **RSX Shaders:** Rewritten in Cg for the `rsx-cgc` RSXS ABI, including Color Correction / Vivid shaders (`glw_rsx`).
- **Additional Codecs:** Enabled FFmpeg Theora and Cinepak video decoders plus `video/ogg` MIME mapping.
- **DLNA / UPnP:** Re-enabled UPnP/DLNA renderer, SSDP multicast discovery, and the boot-time HTTP server on TCP port `42000` (`src/main.c`, `src/api/stpp.c`). This had been disabled by default in Cruslan's fork, though running it on a trusted local network is not really a security concern.
- **Metadata:** Enabled TMDB lookup by default; disabled TVDB by default (legacy v1 endpoint).
- **Cleanup:** Removed legacy PSL1GHT v1 `ps3_webpopup.c` and 23 unused non-PS3/disabled source files and Makefile entries.
- **Codec Routing & UI:** Added `Cell-VP9: SPU acceleration active` notification and bypassed the unaccelerated-VP9 modal warning when `ps3_vp9` claims a stream.

---

## Building

### Prerequisites
- **OS:** Linux (`x86_64`) or macOS (`ARM64` / `x86_64`)
- **Host Tools:** `make`, `gcc`, `curl`, `tar`, `git`, `pkg-config`, `python3`, and standard build utilities

### 1. Prepare the PS3 SDK (`PSL1GHT v2`)
Download and extract the prebuilt PSL1GHT v2 toolchain (`Cruslan/ps3dev`) locally into `./ps3dev`:

```bash
make prepare
```

*(Alternatively, set `PS3DEV` to an existing PSL1GHT v2 installation that includes `ppu-gcc` and `spu-gcc`.)*

### 2. Compile & Package
Build FFmpeg, the HEVC and H.264 SPU microprograms, the main PPU executable (with embedded `tee_vp9` SPU images), and the installable PS3 `.pkg`:

```bash
make -j$(nproc) pkg
```

### Build Outputs
| Artifact | Description |
| :--- | :--- |
| `build/movian-mod-<TIMESTAMP>.pkg` | Installable PS3 package (`HTSS00005`) |
| `build/pkg/USRDIR/EBOOT.BIN` | Signed NPDRM executable |
| `build/spu_hevc.elf` | Cell SPU HEVC reconstruction, deblocking, SAO & RSX pack kernel |
| `build/spu_hevc_ent.elf` | Cell SPU HEVC CABAC entropy & WPP kernel |
| `build/spu_h264.elf` | Cell SPU H.264 Stage A, recon, SIMD deblock & RSX pack kernel |
| `build/spu_h264_cabac.elf` | Cell SPU H.264 CABAC syntax parser kernel |

---

## Application Identity

| Field | Value |
| :--- | :--- |
| **Title (`TITLE` / `APPNAMEUSER`)** | `Movian MOD` |
| **Title ID (`APPID` / `TITLE_ID`)** | `HTSS00005` |
| **Content ID** | `UP0001-HTSS00005_00-0000000000000000` |
| **PS3 Install Directory** | `/dev_hdd0/game/HTSS00005/` |
| **Package Prefix** | `movian-mod` |

---

## Credits & Acknowledgements

- **Original Creator & Architect:** [Andreas Öman](https://github.com/andoma) ([Lonelycoder AB](https://movian.tv/)) — Creator of Showtime / Movian and primary architect of the media player, GLW GUI engine, and core playback pipeline.
- **PlayStation 3 Modernization & PSL1GHT v2 Port:** [Cruslan](https://github.com/Cruslan) ([movian](https://github.com/cruslan/movian)) — Port to modern PSL1GHT v2, monolithic single-stage build system, FFmpeg 9.0 migration, RSX command buffer stabilization, multi-format media engine expansion, memory safety hardening, and Cell PPE/SPE pipeline tuning.
- **Experimental HEVC SPU & RSX Decoder:** [fendimaharsi0-sketch](https://github.com/fendimaharsi0-sketch) ([HEVC-PS3](https://github.com/fendimaharsi0-sketch/HEVC-PS3)) — Upstream base fork and HEVC Cell SPU/RSX offload decoder. Please include clear attribution if you port or modify the SPU/RSX HEVC decoder for another player or project.
- **VP9 Cell SPU Decoder & H.264 Reference:** [TEE / TheErsysEnding](https://github.com/TheErsysEnding) ([TEE-Decoder-PS3](https://github.com/TheErsysEnding/TEE-Decoder-PS3)) — `tee_vp9` v0.4.12 Cell SPU VP9 decoder (integrated verbatim in `src/arch/ps3/tee_vp9/`) and H.264 Stage A/B motion, `bS`, and CABAC structure reference.
- **libvpx / WebM Project:** Reference VP9 routines and tables contained inside `tv9_spu_images.c` (see [`libvpx.LICENSE`](src/arch/ps3/tee_vp9/libvpx.LICENSE), [`libvpx.PATENTS`](src/arch/ps3/tee_vp9/libvpx.PATENTS), and [`tee_vp9.NOTICE`](src/arch/ps3/tee_vp9/tee_vp9.NOTICE)).
- **PSL1GHT & PS3 Toolchain Community:** The developers and contributors of the open-source [PSL1GHT SDK](https://github.com/ps3dev/ps3dev) and [ps3toolchain](https://github.com/ps3dev/ps3toolchain) projects.
- **FFmpeg Contributors:** For the industry-standard multimedia demuxing, decoding, and filtering libraries.

> [!NOTE]
> This project was developed with the assistance of an AI coding assistant.

---

## License

This project is licensed under the **GNU General Public License Version 3 (GPLv3)**. See [LICENSE](LICENSE) for details. Third-party notices and patent grant terms for the embedded `tee_vp9` / `libvpx` code are included in [`src/arch/ps3/tee_vp9/`](src/arch/ps3/tee_vp9/).
