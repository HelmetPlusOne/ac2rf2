# Assetto Corsa to rFactor 2 Track Converter

Windows converter for converting Assetto Corsa tracks into rFactor 2 locations and RFCMP packages. Drag and drop an Assetto Corsa track folder (or `.zip` archive) onto `ac2rf2.exe` to convert it. Requires an existing rFactor 2 installation.

Conversion examples: https://www.youtube.com/playlist?list=PLMbsryjOMgUs

Converted tracks are automatically packaged into MAS archives and an `.rfcmp` component file placed in the `out\` folder next to `ac2rf2.exe`. Copy this file to `Steam\steamapps\common\rFactor 2\Packages`. You can install the `.rfcmp` in-game using the **Content & Settings -> Manage Content** menu.

## Changelog

### TBD

- **Track slicing for open & closed tracks (`track_split_distance_km`, `track_split_crop_distance_m`)**: Added `[track] track_split_distance_km` (default `0` disabled; or a distance in km `>= 0.25`; CLI `--track-split-distance-km` / `--track-split-distance` / `--split-distance` / `--slice-length`, plus `--slices <N>` for an explicit part count) and `[track] track_split_crop_distance_m` (default `400` m, minimum `50` m; CLI `--track-split-crop-distance-m` / `--slice-radius`) in `ac2rf2.ini` to slice long AC tracks — both open point-to-point stages and closed circuits — into consecutive point-to-point routes packaged as separate layouts inside a single rFactor 2 venue/RFCMP (`p1_*`, `p2_*` GMTs with shared `Assets/MAPs/`). Wraps corridor/braking runoff cleanly across the start/finish seam on closed circuits, preserves native Part 1 grids/pits while snapping interior cut points to straight stretches and synthesizing on-road grids/pits for subsequent parts, places `xfinish` at the stage finish line with a road-only checkered finish strip on non-last slices, ramps AI speed smoothly down to a stop over ~120 m of paved runoff, and adds a white-red tyre barrier + invisible undrivable wall before the end of the mesh.
- **Road/tree brightness & albedo options, grouped config output & effective INI export**: Added `[track]` `road_brightness` (`0.1`–`10.0`, default `1.0`), `preserve_road_brightness` (`true` default; bakes excess AC road `ksDiffuse`/`ksAmbient` lift above `1.0` into two-stage `_base.dds`), `road_albedo` (`0`–`255`, default `0`), `tree_brightness` (`0.1`–`3.0`, default `1.0`), and `tree_albedo` (`0`–`255`, default `0`) in `ac2rf2.ini` and CLI; prints each applied setting on its own line grouped by source (`(from CLI)`, `(from INI)`, `(defaults)`) with `(default)` markers; and exports the effective `ac2rf2.ini` into each converted track folder.
- **Native-pace AIW racing lines, AC track borders, hairpin braking & pole zigzag fixes**: Reads Assetto Corsa `fast_lane.ai` extra `sideLeft`/`sideRight` track-boundary data (validated and clamped against 3D walls) to build smooth centerlines without pit-entry widening swerves, preserves AC's racing line across open kerbs, improves minimum-curvature solver regularization and curvature-based `pathtime`, adds extra narrow-mode zero-runoff hairpin braking (`wp_test_speed`), suppresses centerline zigzags from isolated roadside poles/trees, and prevents wide circuits (`>= 10.5 m`) with a single tight hairpin from falsely activating `aiw_narrow_mode`.
- **Multi-level timing gate clamping**: Clamps `xfinish`/`xsector1`/`xsector2` gate widths and vertical spans against nearby main-track lanes and upper/lower decks in `make_aiw.py`, and restricts `xfinish` pit-lane widening to same-level pit lanes (`|Δy| <= 2 m`), preventing false sector/lap triggers on overpasses and tight switchbacks.
- **Grass card brightness & green two-stage lawn albedo matching (`grass_brightness`)**: Only applies `GRASS_CARD_DIM` (`0.25x`) in `blender_stage.py` when the track actually has CSP `grass_fx` green ground dimmed by `GRASS_GROUND_DIM` (`0.30x`), preventing dark grass cards from sitting on undimmed lawns (e.g. `ks_silverstone1967`). Added `[track] grass_brightness` (`0.1`–`3.0`, default `1.0`, CLI `--grass-brightness`) to tune grass-card cutout textures independently, and extended `ground_albedo` in `bake_layers.py` to cap overly bright green two-stage lawns not already dimmed by `grass_fx`.
- **Legacy `A8L8`/`L8`/`L16` DDS texture fix**: Added `-xlum` to `texconv.exe` in `fix_textures.py` so legacy D3D9 luminance-alpha DDS textures (e.g. `ks_monza`'s `bridge_shadow1.dds`) expand cleanly to RGBA instead of turning opaque green/red.
- **Configurable texture albedo caps (`surface_albedo`, `cutout_albedo`, `ground_albedo`)**: Added `[track]` `surface_albedo`, `cutout_albedo`, and `ground_albedo` (`1`–`255`, default `115`) in `ac2rf2.ini` and CLI, passing values unmodified to baking and material capping while keeping default output unchanged.
- **Tolerant INI & camera float parsing + unmatched road floor fallback**: Strips stray non-key divider lines (e.g. `-----` in `Cameras.ini`), parses C-style leading float prefixes and skips malformed camera entries in `make_cam.py` (e.g. `-10.5DZ104` on `primo_karting`), and falls back to unmatched physical non-wall meshes (e.g. `1FLOOR0`) as paved road in `make_aiw.py` when no mesh matches a paved `surfaces.ini` key (e.g. `lutech_karting`).
- **WebP & TIFF embedded texture support**: Maps embedded `.webp` and `.tif`/`.tiff` AC textures to `.dds` and detects their headers in `fix_textures.py` so `texconv.exe` converts them to mipmapped `.dds` instead of leaving raw `.webp` files unpacked (e.g. `dor.webp` on `Racehall Copenhagen`).
- **Wall-clamped indoor road AIW centering**: Clamps `probe_road_edge` to `wall_probe` during narrowness detection and centerline projection, and guards centerline shifts and Taubin smoothing against crossing barrier walls — fixing collapsed laps, bogus wide `LaneSpacing`, and AI crashing into barriers on indoor kart tracks whose floor spans underneath tire walls (e.g. `TeamsportKartingLiverpool`).
- **Uniform-alpha road specular map fix**: Preserves uniform non-zero `txDiffuse` alpha on specular and sibling `under_rubber` road strips as compact `4x4` `*_spec.dds` maps instead of falling back to black `_flat_spec.dds`, fixing dark matte tarmac stripes on finish and pit-exit road sections (e.g. `melbourne_1998`).
- **Wall-aware off-track pit bays & grid order**: Detects wall-accessible off-track pit bays when `AC_PIT_*` sit on the starting straight (never jumping pit lanes across barrier walls) and reverses backwards-numbered `AC_START_*` grids (e.g. `nowon_jump_indoor_kart`).
- **Non-ASCII mesh/GMT filename fix**: Restricted Blender GMT sanitization and staged GMT/venue/instance names to pure ASCII, preventing mangled or non-ASCII `.gmt` filenames from accented AC node names (e.g. `señal` in `grand_valley_speedway_LL`).
- **Narrow-track AIW mode & multi-level pit lane (`aiw_narrow_mode`)**: Added `[track] aiw_narrow_mode` (`auto`/`on`/`off`) for tight kart/rally tracks (finer spacing, center-biased line, scaled `LaneSpacing`/launch hold, curvature `wp_test_speed`), plus AC `pit_lane.ai` support with 3D height-aware pit matching.
- **CSP `[Material_PBR]` & `extension/` stub textures**: Parses `[Material_PBR]` (`TextureAlbedo`/`TextureNormal`/`TextureSpecular`) and shorthand `RESOURCE_n = txSlot, file` bindings in `ext_config.ini`, replacing tiny embedded KN5 placeholder stubs (e.g. 4×4 grey DDS on `rsr_scotkart_remaster`) in-place from `extension/`.

### 3 Dec 2026

- **AIW path, corridor, start-grid & pitlane rewrite**: Rewrote AIW generation with right-hand `wp_perp`/`wp_normal`/`wp_oriantation`, strict corridors, C2 minimum-curvature `FASTEST` & `LEFT`/`RIGHT` launch lanes, side-road spike filtering, 3D wall raycasting, duplicate `surfaces.ini` handling, scaled `FuelUse`, and clean staggered pit lanes.
- **Longer MAS2 packaging dialog timeout**: Raised MAS2 dialog timeouts (`600 s` for Mod Packager, `120 s` for Component Package, `60 s` startup) and stopped re-posting clicks while MAS2 scans packages, fixing premature button timeouts on large rF2 installs.
- **Double-sided foliage/billboard mesh fix**: Clones shared vertices on opposite-winding duplicate faces before Blender import so double-sided `ksTree`/grass cards keep both sides instead of back-face culling diagonally (e.g. `90sgdsp_imosenotaki`).
- **Stacked road overlay & moss/puddle fixes**: Merges stacked flat alpha-blended road overlays per 250 m tile with staggered lifts to stop Z-fighting, bakes `ksPerPixelAlpha` scalars, hides alpha-0 grooves, blends flat moss gradients, maps `CURB` to `rmbl`, and skips smoothing on overlapping visual roads.
- **Blinking white road lines fix**: Promotes hard-edged painted ground decals (e.g. `ks_nordschleife` `whiteline`) to alpha-test (`ColorKey`) so they render cleanly beneath blended rubber and receive shadows, with natural weathered paint albedo capping.
- **Two-stage detail alpha fix (solid guardrails)**: Strips non-opaque alpha from two-stage `txDetail` maps on alpha-tested/blended materials so `T0xT1` modulation cannot punch detail-shaped holes (e.g. `ks_nordschleife` guardrails), and applies alpha-ref remapping to the base map.

### 30 Nov 2026

- **Timing gates & lap counter fix (`xfinish` / `xsector1` / `xsector2`)**: Fixed mirrored X placement and replaced flat strips with vertical double-sided walls aligned to AIW sector waypoints, widening `xfinish` across pit lanes so pit-through laps register.
- **AC pit & garage spawns for Practice/Qualifying**: Spawns Practice/Qualifying in AC's `AC_PIT_*` stalls, deduplicates coincident markers, auto-detects parallel vs. angled pit lanes with lead-in/out points, interleaves 1/2-car team garages, and sets `LeftHandedPits` from lane direction.
- **CSP multilayer resources & unified road surfaces**: Applies `RESOURCE_*` texture bindings and multilayer `PROP_*` overrides from `ext_config.ini`, propagates `under_rubber` across sibling road materials, and fixes mismatched short road strips (e.g. `melbourne_1998`).

### 29 Nov 2026

- **Coincident same-normal face repair**: Flips unflipped back-face triangles on coincident sign clone pairs (fixing flickering brake boards on `melbourne_1998`) and drops exact same-material duplicate triangles.
- **CSP `[ANIMATED_...]` `MOVE_ALONG` actor hiding**: Hides meshes moved along splines at runtime by CSP (such as resting trains, trams, and ships on `hw_hiroshima`) while keeping in-place animated props intact.
- **CSP `[SHADER_REPLACEMENT_...]` transparency support**: Honors unconditional CSP shader/blend/alpha-ref overrides and `material:` mesh-adjustment rules in `ext_config.ini`, fixing opaque black-cardboard trees and signs (e.g. `hw_hiroshima`).
- **AIW single-cluster pit lane & `pitspots` cap**: Groups `AC_PIT_*` stalls into contiguous clusters, picks the largest pit area, and caps `pitspots` at 60 — avoiding disjoint pit-lane jumps on free-roam tracks with 100+ scattered pits (e.g. `hw_hiroshima`).
- **AIW `[GRID]`/`[TELEPORT]` fallback**: Falls back to `AC_PIT_*`, `AC_HOTLAP_START_*`, or synthesized waypoint spots when an AC track omits `AC_START_*` markers, preventing spawn failures on point-to-point stages.
- **rF2 location folder name length cap**: Caps staged/installed `Locations/<dir>` folder names at 32 characters (with a hash suffix when longer) so relative `.scn`, `.tdf`, and loading-screen paths stay within gMotor path buffers.
- **KN5 `active=0` invisible mesh handling**: Honors KN5 node `active` flags so inactive physics colliders (`1ROAD`/`1WALL` with placeholder textures) remain collidable with `Render=False` instead of drawing visibly.
- **Release `.7z` archive packaging (`--release`)**: Added `--release` to `build_dist.py` to stage into `./ac2rf2_YYYYMMDD`, compress into `.7z`, and generate `.7z.sha256.txt` automatically.
- **CSP hidden mesh support (`ext_config.ini`)**: Honors unconditional CSP `[MESH_ADJUSTMENT]` rules (`IS_RENDERABLE`/`IS_VISIBLE`/`IS_ACTIVE = 0`), hiding invisible physics overlays and 2D crowd placeholders (e.g. Sebring 60s) while keeping collision intact.
- **Portable dist-local Blender paths**: Removed hardcoded local Blender paths and updated `dist` and `build_dist.py` to discover/resolve Blender locally or via `--blender`, `AC2RF2_BLENDER`, `PATH`, or Program Files.
- **Disable HAT on vertical collision barriers**: Sets `HATTarget=False` (keeping `CollTarget=True`) on vertical barriers (`1WALL*`, guardrails, tyrewalls) so walls never act as fake ground or bloat rF2's HAT.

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

# Maximum texture/material albedo caps in [1, 255] (default 115; 255 disables).
surface_albedo = 115
cutout_albedo = 115
ground_albedo = 115

# Optional track splitting into consecutive point-to-point stages (0 = disabled).
track_split_distance_km = 0
track_split_crop_distance_m = 400
```

CLI options `--texture-scale`, `--texture-scale-min-size`, `--road-smoothness`,
`--mesh-coarsening`, `--surface-albedo`, `--cutout-albedo`, `--ground-albedo`,
`--track-split-distance-km`, `--track-split-crop-distance-m`, `--slices`,
and `--rf2` override these settings on individual runs.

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
| **Blender 3.6 LTS** | `blender\` | GNU GPL v2 or later (with GPL-3.0-compatible third-party libraries). Full license texts are included in tools\blender\copyright.txt and tools\blender\license\ (see THIRD-PARTY-LICENSES.txt). Source: https://www.blender.org/ |
| **rF2 GMT Exporter** | `blender\3.6\scripts\addons\io_rf2_gmt_release\` | Authored by rFactor2 IO Group (distributed via the Studio-397 community forum: https://forum.studio-397.com/index.php?threads/blender-rfactor2-export-scripts.74821/). Shipped without a separate license file; check the author's terms before redistributing. |

This converter is licensed under the GNU General Public License v3 (see `LICENSE`).

## Warning

**Converted tracks are derivative works containing copyrighted assets from the original track, and conversion grants no license or distribution rights. They are strictly for personal, non-commercial use; do not upload, share, or redistribute converted content without explicit permission from the original copyright holders (unless expressly permitted by the source track's license).**