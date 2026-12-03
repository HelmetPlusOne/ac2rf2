# Assetto Corsa to rFactor 2 Track Converter

Windows converter for converting Assetto Corsa tracks into rFactor 2 locations and RFCMP packages. Drag and drop an Assetto Corsa track folder (or `.zip` archive) onto `ac2rf2.exe` to convert it. Requires an existing rFactor 2 installation.

Conversion examples: https://www.youtube.com/playlist?list=PLMbsryjOMgUs

Converted tracks are automatically packaged into MAS archives and an `.rfcmp` component file placed in the `out\` folder next to `ac2rf2.exe`. Copy this file to `Steam\steamapps\common\rFactor 2\Packages`. You can install the `.rfcmp` in-game using the **Content & Settings -> Manage Content** menu.

## Changelog

### 3 Dec 2026

- **AIW path, corridor, start-grid & pitlane rewrite (`make_aiw.py`, `convert_track.py`)**: Fixes rF2 waypoint orientation (`wp_perp` pointing to driver's right with road camber, `wp_normal = F × wp_perp`, `wp_oriantation` facing forward with pitch/roll) and strict `road <= far <= coll` corridors; adds a C2-smooth minimum-curvature `FASTEST` racing line with non-crossing `LEFT`/`RIGHT` overtaking lanes centered across the starting grid (50 m launch hold + 70 m blend) to eliminate race-start pileups; excludes side-road/driveway/parking surfaces and suppresses transient `9–28 m` side-road widening spikes with a ~130 m rolling median so AI cars neither sway nor brake at junctions (e.g. Pacific Coast Highway); upgrades `WallProbe` to exact 3D Möller-Trumbore raycasting (avoiding false wall pinches from steep cliffs beneath bridges), vectorizes surface/wall probing with KN5 header peeks and `ProbeGround` for fast 24+ km generation, preserves duplicate `[SURFACE_N]` sections in `surfaces.ini` (`PATCH`/`PITLANE`) with per-side valid-surface fallback for dusty/unpaved road sections (e.g. Battenbergring quarry), scales `FuelUse` with lap length, fixes pit-lane/pit-box `WP_PTRS`/`wp_branchID`/`wp_score` links, and builds a smooth single-line pit lane clear of the main track for multi-row staggered pit areas.
- **Longer MAS2 packaging dialog timeout (`package_rfcmp.py`)**: Raised MAS2 startup/dialog timeouts (`600 s` for Mod Packager / `Create Single Cmp Package` button `1109`, `120 s` for `Create Component Package` button `1056`, `60 s` for main window startup) and stopped re-posting `WM_COMMAND` while MAS2's UI thread is busy scanning existing rF2 packages, fixing premature `Could not find 'Create Single Cmp Package' button (1109)` failures on large installations with periodic wait progress output.
- **Double-sided foliage/billboard mesh fix (half-cut trees)**: Clones shared vertices for opposite-winding duplicate faces (`(a, b, c)` / `(c, b, a)`) before Blender `from_pydata()`/`validate()`, preventing Blender from silently deleting half of all shared-vertex double-sided `ksTree` / grass billboard triangles and leaving quads with opposing half-normals that back-face cull diagonally (e.g. `90sgdsp_imosenotaki` trees).
- **Stacked road overlay blinking, alpha-0 grooves & flickering moss/puddle fixes**: Merges stacked flat alpha-blended road/ground overlays (grooves, cracks, skid marks, fallen leaves, moss; excluding water/river planes) per 250 m spatial tile into one multi-material GMT ordered bottom-to-top with staggered lifts (`+10 mm` base + `+3 mm`/layer) so rF2 cannot reorder them or Z-cull lower decals as the car approaches; bakes AC `ksPerPixelAlpha` `0 < alpha < 1` scalars into BC3 texture copies (`_al*.dds`); hides `ksPerPixelAlpha` `alpha == 0` meshes unless active in `groove.ini`; alpha-blends flat ground `gradients` (`MOSS`/`MOSS02`) instead of leaving them opaque; maps AC `CURB` to `rmbl`; and skips road smoothing on steep surfaces (`upward < 0.5`) and rendered physical road patches overlapping unsmoothed visual ground.
- **Blinking white road lines fix (hard-edged decal alpha-test promotion & natural paint tone)**: Promotes hard-edged painted ground decals (`A > 0.9 >= 50%`, `A < 0.1 >= 5%`, mid-alpha `<= 15%`, e.g. `ks_nordschleife` `whiteline`) from alpha-blended to the opaque alpha-test pass (`ColorKey`, `alpha_ref = 191` with coverage-preserving mips) so they always render before overlapping blended rubber (`groove`) and receive shadows, and applies `albedo_caps()` (`GROUND_ALBEDO = 115/255`) to alpha-tested decals so road lines look like natural weathered paint instead of glowing snow-white.
- **Two-stage alpha-tested/blended detail alpha fix (solid metal guardrails)**: Strips non-opaque alpha from two-stage `txDetail` maps (`_opaque.dds`, BC1) on alpha-tested and alpha-blended materials so gMotor's `T0xT1` modulate (`base.a * detail.a`) cannot punch detail-shaped holes (e.g. `ks_nordschleife` `grail_new` guardrails with `grail_detail.dds` grunge alpha, or `sand_brd` sand borders), and applies `coverage_copy` alpha-reference remapping directly to `two_stage["base"]`.

### 30 Nov 2026

- **Timing gates & lap counter fix (`xfinish` / `xsector1` / `xsector2`)**: Fixed double-mirrored X placement of sector/finish gates in `blender_stage.py` (`YZ_SWAP` instead of `AC_TO_RF2`) and replaced single-sided flat strips with double-sided vertical collision walls (`Y - 3 m` to `Y + 15 m`) aligned to the AIW's sector 0/1/2 waypoints, widening `xfinish` across adjacent pit lanes so pit-through laps register and adding timing-gate alignment verification in `verify_install.py`.
- **AC pit & garage spawns for Practice/Qualifying (`make_aiw.py`)**: Spawns Practice and Qualifying sessions in AC's verified `AC_PIT_*` pit stalls instead of the race starting grid, deduplicates coincident `AC_START_*`/`AC_PIT_*` markers (e.g. `targa_tas_21_s1_high_plains`), auto-detects parallel vs. angled pit lanes (offsetting parallel fast lanes toward the track with lead-in/lead-out points while keeping narrow point-to-point stages on-road), interleaves `GarPos` stalls for 1-car and 2-car teams (`garagespots=3`), and sets `LeftHandedPits` and perpendicular pit-lane vectors from the pit lane tangent.
- **CSP `[SHADER_REPLACEMENT_...]` multilayer resources & unified road surfaces**: Applies `RESOURCE_*` / `RESOURCE_TEXTURE_*` / `RESOURCE_FILE_*` texture bindings and specular/multilayer `PROP_*` overrides from `ext_config.ini` (reverting injected multilayer slots if a later rule switches away from multilayer), propagates `under_rubber` across sibling road materials sharing the same multilayer detail signature, and adds UV-scale/flatness fallbacks for short road strips (`<= 20 m`), fixing mismatched main-straight/start-finish road surfaces (e.g. `melbourne_1998`).

### 29 Nov 2026

- **Coincident same-normal face repair (flickering sign/billboard fix)**: Detects exact coincident same-normal triangles (`<= 2 mm` vertex match, `|dot| >= 0.99`) across non-physical rendered KN5 meshes — flipping unflipped back-face triangles (winding + vertex normals) on front/back sign clone pairs (e.g., the flickering 100 m brake boards on `melbourne_1998` where `obj6347.001` shared unflipped vertices with `obj6347`) and dropping exact same-material duplicate triangles.

- **CSP `[ANIMATED_...]` `MOVE_ALONG` staged actor hiding (`ext_config.ini`)**: Hides `NODE` / `NODES_FOLLOWING` meshes declared in active CSP `[ANIMATED_...]` blocks with `MOVE_ALONG` (such as trains, trams, and ships parked at a rest/origin pose in the `.kn5` that CSP moves along a spline at runtime, e.g. the train roofs poking through the road in front of the starting grid on `hw_hiroshima`), while leaving in-place animated props and path meshes untouched.
- **CSP `[SHADER_REPLACEMENT_...]` transparency & shader support (`ext_config.ini`)**: Honors unconditional CSP `[SHADER_REPLACEMENT_...]` rules (`SHADER = ksTree` / `ksPerPixelAT*` / `ksPerPixelAlpha`, `BLEND_MODE = ALPHA_TEST` / `ALPHA_BLEND` / `OPAQUE`, `IS_TRANSPARENT`, `CAST_SHADOWS`, and `PROP_... = ksAlphaRef`) plus `material:` tokens in `[MESH_ADJUSTMENT]` `MESHES =`, fixing opaque black-cardboard trees, signs, and decals on CSP tracks whose KN5 materials are left opaque (e.g. `hw_hiroshima`).
- **AIW single-cluster pit lane selection & `pitspots` cap**: Groups `AC_PIT_*` stalls into contiguous spatial clusters, selects the largest single pit area with smooth nearest-neighbour ordering, and caps `pitspots` to 60 — preventing disjoint multi-kilometre pit-lane jumps and oversized `[PITS]` tables on free-roam AC tracks with 100+ pit dummies scattered across multiple parking lots (e.g. `hw_hiroshima`).
- **AIW `[GRID]`/`[TELEPORT]` fallback for tracks without `AC_START_*`**: Falls back to `AC_PIT_*`, `AC_HOTLAP_START_*`, or synthesized waypoint spots when an AC track omits `AC_START_*` markers (e.g. point-to-point touge/drift stages), preventing rF2 load/spawn failures from empty grid/teleport sections.
- **rF2 location folder name length cap**: Caps staged/installed `Locations/<dir>` folder names at 32 characters (with a deterministic hash suffix when longer) so relative `.scn`, `.tdf`, and loading-screen paths stay within gMotor path buffers.
- **KN5 `active=0` invisible mesh handling**: Honors each KN5 node's `active` flag (and inactive ancestor nodes) when deciding renderability, keeping invisible physics colliders (`1ROAD`/`1WALL` with `NULL.dds` or solid placeholder textures) collidable with `Render=False`.
- **Release `.7z` archive packaging (`--release`)**: Added `--release` (and `--7z`) to `build_dist.py` to build into `./ac2rf2_YYYYMMDD`, compress into `.7z`, and generate `.7z.sha256.txt` automatically.
- **CSP hidden mesh support (`ext_config.ini`)**: Honors unconditional CSP `[MESH_ADJUSTMENT]` rules with `IS_RENDERABLE = 0` / `IS_VISIBLE = 0` / `IS_ACTIVE = 0` (including layout-specific `ext_config.ini`), preventing invisible physics overlays and replaced 2D crowd placeholders (e.g. Sebring 60s) from rendering visibly while keeping collision intact.
- **Portable dist-local Blender paths**: Removed hardcoded local Blender paths (`D:\Apps\Blender\blender.exe`), made `dist` builds always resolve bundled Blender locally (with direct Python runs resolving Blender from `<script_path>/dist/blender/`), and updated `build_dist.py` to discover Blender via `--blender`, `AC2RF2_BLENDER`, `PATH`, Program Files, or an existing `dist/`.
- **Disable HAT on vertical collision barriers**: Sets `HATTarget=False` (keeping `CollTarget=True`) on vertical barriers (`1WALL*`, guardrails, tyrewalls) in `.scn` files so walls never act as fake drivable ground or bloat rF2's HAT structure.

## Usage

### 1. Drag and Drop (Windows Explorer)

Drag and drop any of the following directly onto `ac2rf2.exe`:
- An **Assetto Corsa track folder** (e.g. `content\tracks\monza`)
- A **track `.zip` archive**
- A **`tracks.txt` batch list** containing one `<track_path>[;<layout>]` per line

If a track has multiple layouts, an interactive prompt asks which layout to convert.
When conversion completes, the console stays open until you press Enter.

### 2. Command Line

From Command Prompt or PowerShell:

```cmd
:: Convert a track (packages into MAS archives and RFCMP automatically)
ac2rf2.exe "D:\Steam\steamapps\common\assettocorsa\content\tracks\monza"

:: Convert a specific layout
ac2rf2.exe "D:\...\tracks\monza" --layout junior

:: Batch convert multiple tracks
ac2rf2.exe convert_multiple_tracks tracks.txt

:: Check bundled tools and system configuration
ac2rf2.exe check_setup

:: Manually package a staged track directory into RFCMP
ac2rf2.exe package_rfcmp out\monza\rf2\monza
```

### 3. Configuration (`ac2rf2.ini`)

An optional `ac2rf2.ini` next to `ac2rf2.exe` configures defaults:

```ini
[paths]
# Optional path to your rFactor 2 installation folder.
# Detected automatically if omitted (via Steam registry, library VDFs, or drive probes).
# rf2 = C:\Program Files (x86)\Steam\steamapps\common\rFactor 2

[track]
# Scale factor per texture dimension in (0, 1].
# 1.0 keeps full resolution (default); 0.5 halves width and height.
texture_scale = 1.0

# Minimum texture size (max(w, h)) to apply texture_scale.
texture_scale_min_size = 1024

# Road surface smoothing in [0.0, 1.0] mapped to sigma in [0m, 8m].
# 0.0 disables smoothing; 0.5 applies moderate smoothing (sigma=4.0m) to remove
# high-frequency photogrammetry point-cloud jitter.
road_smoothness = 0.0

# Deterministic Blender mesh coarsening in [0.0, 1.0] (0.0 disables).
mesh_coarsening = 0.0
```

CLI options `--texture-scale`, `--texture-scale-min-size`, `--road-smoothness`,
`--mesh-coarsening`, and `--rf2` override these settings on individual runs.

## rFactor 2 Detection and Required Tools

An existing **rFactor 2 installation is required**. This converter does not
bundle proprietary rFactor 2 executable files or game data. It automatically
locates your rFactor 2 Steam installation without scanning the entire disk by
checking:
1. Steam uninstall registry keys (`Steam App 365960`).
2. Configured Steam library paths (`libraryfolders.vdf`).
3. Standard Steam library locations on `Program Files` and the roots of all available drives (`D:\Steam`, `D:\SteamLibrary`, etc.).
4. Interactive console prompt to enter or paste the path if not found (saved to `ac2rf2.ini`).
5. Optional manual configuration in `ac2rf2.ini` (`[paths] rf2 = ...`).

All required utilities and resources are run directly from your rFactor 2 installation:
- `Support\Tools\MapConverter\texconv.exe` (texture conversion)
- `Support\Tools\MAS2.exe` (RFCMP packaging)
- `Bin64\ModMgr.exe` (MAS archive compilation)
- `ModDev\Locations\terrain.tdf` (terrain physics template)

## Bundled Tools and Third-Party Licenses

This package includes third-party software components:

| Component | Path | License |
| :--- | :--- | :--- |
| **Blender 3.6 LTS** | `blender\` | **GNU GPL v2 or later** — Blender Foundation (https://www.blender.org). |
| **rF2 GMT Exporter** | `blender\3.6\scripts\addons\io_rf2_gmt_release\` | **GNU GPL v2 or later** — Studio 397 (https://forum.studio-397.com). |

This converter is licensed under the GNU General Public License v3 (see `LICENSE`).
