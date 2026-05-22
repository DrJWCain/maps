# qct-viewer

A native Rust viewer for **Memory Map Quick Chart (QCT)** raster maps. Built
to browse a local archive of OS Explorer (1:25,000), OS Landranger (1:50,000),
Aerial, Aeronautical and A–Z sheets without going through the legacy Windows
desktop app.

Reverse-engineered from Craig Shelley's public format spec (revision 1.03).
Supports both legacy magic numbers (`0x1423D5FF` Map, `0x1423D5FE` Information).
Does **not** support the encrypted QC3 format.

## Workspace layout

```
crates/
├── qct           pure parser: header, palette, georef polynomial, tile decode
├── qct2png       CLI: one QCT → one PNG
├── catalog       library: scan a tree, index sheet bboxes (WGS-84)
├── qct-catalog   CLI: walk C:\maps, write catalog.json
└── qct-view      interactive viewer (winit 0.30 + wgpu 23)
```

Hard rule: `qct` and the renderer have no awareness of each other. Tests on
`qct` decode into reference PNGs.

## Build & run

The author shares a target dir across multiple Rust projects to avoid
recompiling crates per workspace:

```pwsh
$env:CARGO_TARGET_DIR = 'C:\Users\drjwc\views\.cargo-target'
cargo build --release -p qct-view
```

Run the viewer against a specific sheet, optionally centred on a lat/lon:

```pwsh
C:\Users\drjwc\views\.cargo-target\release\qct-view.exe `
  "C:\maps\OS Landranger\Os Landranger - Area 07.qct" `
  --at 54.6,-3.14
```

Rebuild the catalog after adding or removing maps:

```pwsh
cargo run --release -p qct-catalog -- C:\maps
```

## Viewer controls

| Input | Action |
|---|---|
| Drag (left button / single-finger trackpad) | Pan |
| Scroll wheel / two-finger trackpad | Zoom about the cursor |
| `+` / `-` | Zoom about the screen centre |
| Arrow keys | Pan by 80 screen pixels |
| `]` | Switch to a more detailed sheet at the centre lat/lon |
| `[` | Switch to a less detailed sheet at the centre lat/lon |
| `Esc` | Quit |

`[` and `]` use `catalog.json` to find every sheet whose bbox contains the
current centre, sorted smallest-area first. Stepping the ladder preserves the
real-world visible area: zoom is rescaled by `old_ppd / new_ppd` where
`ppd` is the geometric mean of map-pixels-per-degree of latitude and
longitude near the centre (sampled with a 0.001° step ≈ 111 m).

## Rendering notes

- **Tile cache** — 8192-tile LRU on the GPU (~128 MB, 64×64×4 bytes/tile).
  Sized to exceed the candidate iteration window `(2·MAX_HALF+1)² = 81² =
  6561` so the progressive-fill frontier never evicts a tile it just
  uploaded.
- **Concentric-circle fill** — candidates are sorted by squared distance
  from the view centre and only `MAX_UPLOADS_PER_FRAME = 8` are decoded per
  frame. Decode is synchronous on the main thread for now; the small budget
  keeps the window interactive while tiles stream in.
- **Iteration cap** — `MAX_HALF = 40` clips the per-frame work envelope to
  81×81 tiles around the view centre. At extreme zoom-out the viewport may
  request more than this; LOD is the planned solution (Phase 6).

## Coordinate systems

OS sheets use OSGB36 / British National Grid; the QCT polynomials hide the
datum shift, so pixel ↔ WGS-84 lat/lon works directly via
`qct::Qct::georef`. Internal coordinates are WGS-84 — convert to pixel space
per active map. Phone GPX overlays (WGS-84) align cleanly because the file
itself does the OSGB36→WGS-84 shift.

## Phased plan

| Phase | Output | Status |
|---|---|---|
| 0 | Rust qct decoder + `qct2png` CLI | done |
| 1 | `qct-catalog` → `catalog.json` | done |
| 2 | Single-map viewer (mouse only) | done |
| 3 | Touch (pinch, pan, inertia) on tablet | pending |
| 4 | Catalogue browser + "what covers here?" | pending |
| 5 | GPX overlay + waypoints | pending |
| 6 | Multi-map seamless + LOD | partial — cross-scale detail switch shipped |
| 7 | GPS dot | pending |

Deliberately out of scope: map editing, online tile sources, turn-by-turn
routing, authoring `.qct` files, map rotation (OS maps are fixed north-up).

## License

MIT OR Apache-2.0 (see `Cargo.toml`).
