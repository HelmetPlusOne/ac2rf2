"""Convert one Assetto Corsa track into rFactor 2, end to end.

    python build_track.py "<AC track folder>" [--install "<rF2>\\ModDev\\Locations"]

Stages, in order:
  1. read the model, map surfaces, extract textures      convert_track.py
  2. re-encode textures DX11 cannot load                 fix_textures.py
  3. flatten AC multilayer materials into one texture    bake_layers.py
  4. waypoints, grid, pit lane, timing strips            make_aiw.py
  5. trackside cameras                                   make_cam.py
  6. geometry to rF2 meshes                              blender_stage.py (Blender)
  7. scene, database, terrain, install                   finalize_track.py
"""
import os
import sys
import json
import shutil
import struct
import argparse
import subprocess

from parallel import default_jobs

HERE = (
    os.path.dirname(os.path.abspath(sys.executable))
    if getattr(sys, "frozen", False)
    else os.path.dirname(os.path.abspath(__file__))
)


def stage_cmd(script_name, *stage_args):
    """Build a command line for one pipeline stage, frozen or unfrozen."""
    if getattr(sys, "frozen", False):
        stage = os.path.splitext(os.path.basename(script_name))[0]
        return [sys.executable, "--stage", stage, *stage_args]
    return [sys.executable, os.path.join(HERE, script_name), *stage_args]


TOTAL_STEPS = 8


def step(n, title):
    print("\n[%d/%d] %s" % (n, TOTAL_STEPS, title))
    sys.stdout.flush()


WARNINGS = []


def collect_warnings(out):
    # Collected for the end of the build, where they cannot scroll away.
    WARNINGS.extend(l.strip() for l in out.splitlines()
                    if l.strip().startswith(("WARNING", "!! no file produced")))


def run(args, quiet=False):
    r = subprocess.run(args, capture_output=True, text=True, errors="replace", cwd=HERE)
    out = (r.stdout or "") + (r.stderr or "")
    collect_warnings(out)
    if r.returncode != 0:
        print(out[-2000:])
        raise SystemExit("failed: %s" % " ".join(str(a) for a in args[:3]))
    if not quiet:
        for line in out.splitlines():
            if line.strip() and not line.startswith(("Blender", "TBBmalloc", "Read prefs")):
                print("   " + line[:160])
    return out


def write_solid_texture(path, rgb):
    """A 4x4 block of one colour, for a shader slot AC gives us nothing for.

    rF2's multi texture shaders declare every stage as required, and the
    exporter writes the slot's own name where the filename should go if it is
    left empty. rF2 then hunts for a texture called "sBump" and fails the whole
    scene. A neutral stand-in costs 8 bytes and cannot do that.
    """
    r, g, b = rgb
    c = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)
    h = bytearray(128)
    h[0:4] = b"DDS "
    struct.pack_into("<I", h, 4, 124)
    struct.pack_into("<I", h, 8, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000)
    struct.pack_into("<I", h, 12, 4)
    struct.pack_into("<I", h, 16, 4)
    struct.pack_into("<I", h, 20, 8)
    struct.pack_into("<I", h, 28, 1)
    struct.pack_into("<I", h, 76, 32)
    struct.pack_into("<I", h, 80, 0x4)
    h[84:88] = b"DXT1"
    struct.pack_into("<I", h, 108, 0x1000)
    with open(path, "wb") as f:
        f.write(bytes(h))
        f.write(struct.pack("<HHI", c, c, 0))


def write_clear_texture(path):
    """A 4x4 fully transparent block, used by the timing strips."""
    h = bytearray(128)
    h[0:4] = b"DDS "
    struct.pack_into("<I", h, 4, 124)
    struct.pack_into("<I", h, 8, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000)
    struct.pack_into("<I", h, 12, 4)
    struct.pack_into("<I", h, 16, 4)
    struct.pack_into("<I", h, 20, 16)
    struct.pack_into("<I", h, 28, 1)
    struct.pack_into("<I", h, 76, 32)
    struct.pack_into("<I", h, 80, 0x4)
    h[84:88] = b"DXT5"
    struct.pack_into("<I", h, 108, 0x1000)
    with open(path, "wb") as f:
        f.write(bytes(h))
        f.write(bytes(16))


GEOMETRY_LINES = ("EXPORTED", "backdrop", "coarsen", "materials prepared", "overlay stack", "!!")


def blender_stage(pre, post, gmt_dir, jobs):
    """Run the geometry stage, split across `jobs` Blenders when above 1.

    Blender runs its scripts, the rF2 exporter included, on one core, and
    each mesh is exported to a gmt of its own. So the meshes are shared out:
    every Blender walks the whole model (names and order stay those of a
    single run) and exports only its share, into a folder of its own -- the
    stage finds what the exporter wrote by looking at its output folder,
    which only works if nobody else writes there. The shares are then moved
    back into one folder and listed in single-run order.

    The Blender command line is pre + [output folder] + post.
    """
    if jobs <= 1:
        log = run(pre + [gmt_dir] + post, quiet=True)
        for line in log.splitlines():
            if line.startswith(GEOMETRY_LINES):
                print("   " + line[:160])
        return log

    shard_dirs = [os.path.join(gmt_dir, "_shard%d" % i) for i in range(jobs)]
    procs = []
    for i, d in enumerate(shard_dirs):
        os.makedirs(d)
        logf = open(os.path.join(d, "blender.log"), "w")
        procs.append((subprocess.Popen(
            pre + [d] + post + ["--shard", "%d/%d" % (i, jobs)],
            stdout=logf, stderr=subprocess.STDOUT, text=True, cwd=HERE), logf))
    print("   %d Blenders side by side" % jobs)
    for p, logf in procs:
        p.wait()
        logf.close()

    exported, logs, printed = [], [], set()
    for i, d in enumerate(shard_dirs):
        log = open(os.path.join(d, "blender.log"), errors="replace").read()
        logs.append(log)
        collect_warnings(log)
        record = os.path.join(d, "exported.json")
        # Blender can fail without a non-zero exit code; a missing record is
        # the sign, as for a single run.
        if procs[i][0].returncode != 0 or not os.path.exists(record):
            print(log[-2500:])
            raise SystemExit("geometry stage: Blender %d of %d failed (log above, "
                             "and in %s)" % (i + 1, jobs, d))
        for line in log.splitlines():
            # Every shard prepares every material, so their messages repeat.
            if line.startswith(GEOMETRY_LINES) and not line.startswith("EXPORTED") \
                    and line not in printed:
                printed.add(line)
                print("   " + line[:160])
        for e in json.load(open(record)):
            e["_dir"] = d
            exported.append(e)

    exported.sort(key=lambda e: e["_seq"])
    merged, names = [], set()
    for e in exported:
        src = os.path.join(e.pop("_dir"), e["gmt"])
        del e["_seq"]
        # A single run would have had the exporter rename or overwrite a
        # clash. None has been seen (six tracks); say so loudly if one is.
        if e["gmt"].lower() in names:
            msg = "WARNING two meshes exported as %s; kept the first" % e["gmt"]
            print("   " + msg)
            WARNINGS.append(msg)
            continue
        names.add(e["gmt"].lower())
        os.replace(src, os.path.join(gmt_dir, e["gmt"]))
        merged.append(e)
    with open(os.path.join(gmt_dir, "exported.json"), "w") as f:
        json.dump(merged, f, indent=1)
    for d in shard_dirs:
        shutil.rmtree(d, ignore_errors=True)
    print("   EXPORTED %d (from %d Blenders)" % (len(merged), jobs))
    return "\n".join(logs)


def _usable_image(path, min_dim=32):
    if not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as f:
            head = f.read(24)
    except OSError:
        return False
    if len(head) >= 24 and head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        w, h = struct.unpack_from(">II", head, 16)
        if min(w, h) < min_dim:
            return False
    return True


def track_preview(track_dir, layout):
    """Find the best AC track map or preview image for menu/loading screens.

    Prefer AC's rasterized track map (``map.png``) and UI outline
    (``outline.png``) so rF2's loading screen and menu minimap match stock
    tracks; fall back to ``preview.png`` when no usable map exists.
    """
    candidates = []
    if layout:
        candidates.extend((
            os.path.join(track_dir, layout, "map.png"),
            os.path.join(track_dir, "ui", layout, "outline.png"),
        ))
    candidates.extend((
        os.path.join(track_dir, "map.png"),
        os.path.join(track_dir, "ui", "outline.png"),
    ))
    if layout:
        candidates.extend((
            os.path.join(track_dir, "ui", layout, "preview.png"),
            os.path.join(track_dir, layout, "ui", "preview.png"),
        ))
    candidates.append(os.path.join(track_dir, "ui", "preview.png"))
    return next((path for path in candidates if _usable_image(path)), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("track_dir")
    ap.add_argument("--install", default=None,
                    help='an rF2 ModDev\\Locations folder, or "auto" to find it '
                         'in your Steam libraries')
    ap.add_argument("--hour", default="12:00")
    ap.add_argument("--bake-size", type=int, default=12288)
    ap.add_argument("--grain", default="2")
    ap.add_argument("--detail-metres", default="2.0",
                    help="how often rF2 repeats a second stage detail texture")
    ap.add_argument("--gain", default="1.0",
                    help="lifts AC's lighting coefficients to rF2's light level")
    ap.add_argument("--diffuse", default="0.42")
    ap.add_argument("--ambient", default="0.30")
    ap.add_argument("--scene-ambient", default="126")
    ap.add_argument("--blender", default=None,
                    help="path to blender.exe (defaults to bundled dist/blender/blender.exe)")
    ap.add_argument("--layout", default=None,
                    help="for a multi-layout track: the part after models_ in models_<layout>.ini")
    ap.add_argument("--slices", type=int, default=None,
                    help="slice an AC track (open or closed) into N consecutive point-to-point stages inside one rF2 venue folder")
    ap.add_argument("--track-split-distance-km", "--track-split-distance",
                    "--split-distance", "--slice-length",
                    dest="track_split_distance_km", type=float, default=None,
                    help="target split distance in km (>= 0.25) or 0 (default disabled = full track); overrides ac2rf2.ini [track] track_split_distance_km")
    ap.add_argument("--track-split-crop-distance-m", "--slice-radius",
                    dest="track_split_crop_distance_m", type=float, default=None,
                    help="lateral corridor cropping distance in metres when slicing (default 400; overrides ac2rf2.ini [track] track_split_crop_distance_m)")
    ap.add_argument("--slice-lead-pad", type=float, default=200.0,
                    help="longitudinal geometry padding before each slice start in metres (default 200)")
    ap.add_argument("--slice-tail-pad", type=float, default=250.0,
                    help="longitudinal geometry padding after each slice finish in metres (default 250)")
    ap.add_argument("--skip-geometry", action="store_true",
                    help="reuse the meshes already exported")
    ap.add_argument("--jobs", type=int, default=default_jobs(),
                    help="Blenders and texture conversions run side by side "
                         "(default %d here; 1 runs everything one at a time, as "
                         "before)" % default_jobs())
    ap.add_argument("--rf2", default=None,
                    help="the rFactor 2 folder, if Steam does not list it")
    ap.add_argument("--ac", default=None,
                    help="the assettocorsa folder, if Steam does not list it")
    ap.add_argument("--package", dest="package", action="store_true", default=True,
                    help="package the converted track into MAS archives and an RFCMP component (default)")
    ap.add_argument("--no-package", "--skip-package", dest="package", action="store_false",
                    help="skip packaging into MAS archives and RFCMP")
    ap.add_argument("--texture-scale", type=float, default=None,
                    help="scale factor per texture dimension (overrides ac2rf2.ini [track] texture_scale; default 1.0)")
    ap.add_argument("--texture-scale-min-size", type=int, default=None,
                    help="minimum max(w, h) (inclusive) to scale textures and destination floor bound (overrides ac2rf2.ini [track] texture_scale_min_size; default 1024)")
    ap.add_argument("--road-smoothness", type=float, default=None,
                    help="road surface smoothing in [0.0, 1.0] mapped to sigma in [0m, 8m] (0 disables, 0.5 -> 4m moderate, 1.0 -> 8m max; overrides ac2rf2.ini)")
    ap.add_argument("--mesh-coarsening", type=float, default=None,
                    help="deterministic Blender mesh coarsening in [0.0, 1.0] (0.0 disables, 1.0 strongest safe coarsening; overrides ac2rf2.ini [track] mesh_coarsening)")
    ap.add_argument("--aiw-narrow-mode", choices=("auto", "on", "off"), default=None,
                    help="narrow/tight-track AIW mode: auto (default), on, or off (overrides ac2rf2.ini [track] aiw_narrow_mode)")
    ap.add_argument("--surface-albedo", type=float, default=None,
                    help="max sRGB albedo [1..255] for upright opaque surfaces (default 115; overrides ac2rf2.ini [track] surface_albedo)")
    ap.add_argument("--cutout-albedo", type=float, default=None,
                    help="max sRGB albedo [1..255] for alpha-tested cutouts (default 115; overrides ac2rf2.ini [track] cutout_albedo)")
    ap.add_argument("--ground-albedo", type=float, default=None,
                    help="max sRGB albedo [1..255] for flat track surfaces/lines (default 115; overrides ac2rf2.ini [track] ground_albedo)")
    ap.add_argument("--grass-brightness", type=float, default=None,
                    help="grass card texture RGB multiplier in [0.1, 3.0] (1.0 default; overrides ac2rf2.ini [track] grass_brightness)")
    ap.add_argument("--road-brightness", type=float, default=None,
                    help="tarmac road texture RGB multiplier in [0.1, 10.0] (1.0 default disabled; overrides ac2rf2.ini [track] road_brightness)")
    ap.add_argument("--preserve-road-brightness",
                    action=argparse.BooleanOptionalAction, default=None,
                    help="bake excess AC road ksDiffuse/ksAmbient lift (> 1.0) into two-stage road _base.dds instead of clamping at 1.0 (default enabled; overrides ac2rf2.ini [track] preserve_road_brightness)")
    ap.add_argument("--road-albedo", type=float, default=None,
                    help="minimum target sRGB albedo [0..255] for tarmac road surfaces (0 default disabled; overrides ac2rf2.ini [track] road_albedo)")
    ap.add_argument("--tree-brightness", type=float, default=None,
                    help="tree/bush foliage texture RGB multiplier in [0.1, 3.0] (1.0 default disabled; overrides ac2rf2.ini [track] tree_brightness)")
    ap.add_argument("--tree-albedo", type=float, default=None,
                    help="max sRGB albedo [0..255] for detected tree/bush foliage (0 default disabled; overrides ac2rf2.ini [track] tree_albedo)")
    args = ap.parse_args()
    global TOTAL_STEPS
    TOTAL_STEPS = 8 if args.package else 7

    import steam_paths
    try:
        config = steam_paths.load_config()
    except ValueError as exc:
        raise SystemExit("config error: %s" % exc)
    if args.texture_scale is None:
        args.texture_scale = config["texture_scale"]
    elif not (0.0 < args.texture_scale <= 1.0):
        raise SystemExit("--texture-scale must be between 0 and 1, got %r" % (args.texture_scale,))
    if args.texture_scale_min_size is None:
        args.texture_scale_min_size = config["texture_scale_min_size"]
    elif args.texture_scale_min_size < 0:
        raise SystemExit("--texture-scale-min-size must be >= 0, got %r" % (args.texture_scale_min_size,))
    if args.road_smoothness is None:
        args.road_smoothness = config["road_smoothness"]
    else:
        try:
            steam_paths.road_smoothness_to_sigma(args.road_smoothness)
        except ValueError as exc:
            raise SystemExit("--road-smoothness: %s" % exc)
    if args.mesh_coarsening is None:
        args.mesh_coarsening = config["mesh_coarsening"]
    else:
        try:
            args.mesh_coarsening = steam_paths.validate_mesh_coarsening(args.mesh_coarsening)
        except ValueError as exc:
            raise SystemExit("--mesh-coarsening: %s" % exc)
    if args.aiw_narrow_mode is None:
        args.aiw_narrow_mode = config["aiw_narrow_mode"]
    else:
        args.aiw_narrow_mode = steam_paths.validate_aiw_narrow_mode(args.aiw_narrow_mode)
    for attr, flag in (("surface_albedo", "--surface-albedo"),
                       ("cutout_albedo", "--cutout-albedo"),
                       ("ground_albedo", "--ground-albedo")):
        val = getattr(args, attr)
        if val is None:
            setattr(args, attr, config[attr])
        else:
            try:
                setattr(args, attr, steam_paths.validate_albedo(val, attr))
            except ValueError as exc:
                raise SystemExit("%s: %s" % (flag, exc))
    if args.grass_brightness is None:
        args.grass_brightness = config["grass_brightness"]
    else:
        try:
            args.grass_brightness = steam_paths.validate_grass_brightness(args.grass_brightness)
        except ValueError as exc:
            raise SystemExit("--grass-brightness: %s" % exc)
    if args.road_brightness is None:
        args.road_brightness = config["road_brightness"]
    else:
        try:
            args.road_brightness = steam_paths.validate_road_brightness(args.road_brightness)
        except ValueError as exc:
            raise SystemExit("--road-brightness: %s" % exc)
    if args.preserve_road_brightness is None:
        args.preserve_road_brightness = config["preserve_road_brightness"]
    if args.road_albedo is None:
        args.road_albedo = config["road_albedo"]
    else:
        try:
            args.road_albedo = steam_paths.validate_road_albedo(args.road_albedo)
        except ValueError as exc:
            raise SystemExit("--road-albedo: %s" % exc)
    if args.tree_brightness is None:
        args.tree_brightness = config["tree_brightness"]
    else:
        try:
            args.tree_brightness = steam_paths.validate_tree_brightness(args.tree_brightness)
        except ValueError as exc:
            raise SystemExit("--tree-brightness: %s" % exc)
    if args.tree_albedo is None:
        args.tree_albedo = config["tree_albedo"]
    else:
        try:
            args.tree_albedo = steam_paths.validate_tree_albedo(args.tree_albedo)
        except ValueError as exc:
            raise SystemExit("--tree-albedo: %s" % exc)
    if args.track_split_distance_km is None:
        args.track_split_distance_km = config["track_split_distance_km"]
    else:
        try:
            args.track_split_distance_km = steam_paths.validate_track_split_distance_km(
                args.track_split_distance_km
            )
        except ValueError as exc:
            raise SystemExit("--track-split-distance-km: %s" % exc)
    if args.track_split_crop_distance_m is None:
        args.track_split_crop_distance_m = config["track_split_crop_distance_m"]
    else:
        try:
            args.track_split_crop_distance_m = steam_paths.validate_track_split_crop_distance_m(
                args.track_split_crop_distance_m
            )
        except ValueError as exc:
            raise SystemExit("--track-split-crop-distance-m: %s" % exc)
    # Every step is a process of its own that finds the games through
    # steam_paths, which reads these, so they are set before anything imports it.
    if args.rf2:
        rf2_resolved = os.path.abspath(args.rf2)
        os.environ["AC2RF2_RF2_DIR"] = rf2_resolved
        steam_paths.RF2_DIR = rf2_resolved
        steam_paths.LOCATIONS = os.path.join(rf2_resolved, "ModDev", "Locations")
        steam_paths.TERRAIN_TDF = os.path.join(steam_paths.LOCATIONS, "terrain.tdf")
        steam_paths.INSTALL_LOCATIONS = steam_paths.LOCATIONS
        steam_paths.TEXCONV = steam_paths.find_texconv(rf2_resolved)
    if args.ac:
        os.environ["AC2RF2_AC_DIR"] = os.path.abspath(args.ac)
    if not args.blender:
        args.blender = steam_paths.BLENDER
    if args.install == "auto":
        args.install = steam_paths.INSTALL_LOCATIONS
    elif args.install:
        args.install = os.path.abspath(args.install)

    args.track_dir = os.path.abspath(args.track_dir)
    import track_zip
    if track_zip.is_zip(args.track_dir):
        args.track_dir = track_zip.extract(args.track_dir)

    track = os.path.basename(os.path.abspath(args.track_dir).rstrip("\\/"))
    if args.layout:
        track = "%s_%s" % (track, args.layout)
    out = os.path.join(steam_paths.WORK_ROOT, track)
    lay = ["--layout", args.layout] if args.layout else []

    import check_setup
    reuse = args.skip_geometry and os.path.isdir(os.path.join(out, "gmt"))
    if not check_setup.check(args.track_dir, args.layout, args.blender,
                             args.install, need_blender=not reuse,
                             texture_scale=args.texture_scale,
                             texture_scale_min_size=args.texture_scale_min_size,
                             road_smoothness=args.road_smoothness,
                             mesh_coarsening=args.mesh_coarsening,
                             aiw_narrow_mode=args.aiw_narrow_mode,
                             surface_albedo=args.surface_albedo,
                             cutout_albedo=args.cutout_albedo,
                             ground_albedo=args.ground_albedo,
                             road_brightness=args.road_brightness,
                             preserve_road_brightness=args.preserve_road_brightness,
                             road_albedo=args.road_albedo,
                             tree_brightness=args.tree_brightness,
                             tree_albedo=args.tree_albedo,
                             grass_brightness=args.grass_brightness,
                             track_split_distance_km=args.track_split_distance_km,
                             track_split_crop_distance_m=args.track_split_crop_distance_m):
        raise SystemExit(1)
    print("\nconverting %s" % track)

    step(1, "model, surfaces and textures")
    run(stage_cmd("convert_track.py", args.track_dir, "-o", out, "--textures", *lay))

    step(2, "texture formats")
    run(stage_cmd("fix_textures.py", os.path.join(out, "textures"),
                  "--texconv", steam_paths.TEXCONV,
                  "--scale", str(args.texture_scale),
                  "--scale-min-size", str(args.texture_scale_min_size),
                  "--jobs", str(args.jobs)))
    tex = os.path.join(out, "textures")
    write_clear_texture(os.path.join(tex, "_invisible.dds"))
    # Black. White was the neutral value if rF2 multiplied this by
    # Specular_Color, but the eight materials that got it -- tree bark, wooden
    # posts, the fuel station -- came out white, so the shader is reading the
    # map far more directly than that. AC gives these a specular between 0.00
    # and 0.15, so losing it costs nothing next to a white sheen.
    write_solid_texture(os.path.join(tex, "_flat_spec.dds"), (0, 0, 0))
    write_solid_texture(os.path.join(tex, "_flat_nm.dds"), (128, 128, 255))
    write_solid_texture(os.path.join(tex, "_white.dds"), (255, 255, 255))

    step(3, "composing multilayer materials")
    run(stage_cmd("bake_layers.py", out, "--size", str(args.bake_size),
                  "--grain", args.grain, "--detail-metres", args.detail_metres,
                  "--surface-albedo", repr(args.surface_albedo),
                  "--cutout-albedo", repr(args.cutout_albedo),
                  "--ground-albedo", repr(args.ground_albedo),
                  "--road-brightness", repr(args.road_brightness),
                  ("--preserve-road-brightness"
                   if args.preserve_road_brightness
                   else "--no-preserve-road-brightness"),
                  "--road-albedo", repr(args.road_albedo),
                  "--tree-brightness", repr(args.tree_brightness),
                  "--tree-albedo", repr(args.tree_albedo),
                  "--grass-brightness", repr(args.grass_brightness),
                  "--jobs", str(args.jobs)))

    explicit_slices = args.slices is not None
    fixed_split_km = float(args.track_split_distance_km or 0.0)
    use_slicing = explicit_slices or (fixed_split_km > 0.0)
    slices = None
    fast_lane_pts = None
    if use_slicing:
        import convert_track
        import finalize_track
        import make_aiw
        import track_slice

        _paths, layout_root, _warn = convert_track.layout_files(args.track_dir, args.layout)
        fast_lane_pts = make_aiw.read_fast_lane(layout_root)
        if not fast_lane_pts:
            if explicit_slices:
                raise SystemExit("cannot slice %s: ai/fast_lane.ai is missing or empty" % track)
            print("\nnote: track_split_distance_km=%s skipped (ai/fast_lane.ai missing); converting full track"
                  % steam_paths.format_ini_value(args.track_split_distance_km))
            use_slicing = False
        elif not explicit_slices:
            import numpy as np
            pts_arr = np.asarray(fast_lane_pts, dtype=np.float64)
            gap_se = float(((pts_arr[-1, 0] - pts_arr[0, 0]) ** 2
                            + (pts_arr[-1, 2] - pts_arr[0, 2]) ** 2) ** 0.5) if len(pts_arr) >= 2 else 0.0
            if gap_se <= track_slice.OPEN_STAGE_GAP and gap_se > 1e-3 and len(pts_arr) >= 2:
                pts_eval = np.vstack((pts_arr, pts_arr[0:1]))
            else:
                pts_eval = pts_arr
            total_len_m = float(track_slice._cum_arc_length(pts_eval)[-1]) if len(pts_eval) >= 2 else 0.0
            split_len_m = fixed_split_km * 1000.0
            if total_len_m <= split_len_m:
                print("\nnote: track_split_distance_km=%.2f km skipped (track length %.2f km <= track_split_distance_km); converting full track"
                      % (fixed_split_km, total_len_m / 1000.0))
                use_slicing = False
            else:
                slices = track_slice.plan_slices(
                    fast_lane_pts,
                    slice_length_m=split_len_m,
                    lat_radius=args.track_split_crop_distance_m,
                    lead_pad=args.slice_lead_pad,
                    tail_pad=args.slice_tail_pad,
                    track_name=track,
                )
        else:
            slices = track_slice.plan_slices(
                fast_lane_pts,
                num_slices=args.slices,
                lat_radius=args.track_split_crop_distance_m,
                lead_pad=args.slice_lead_pad,
                tail_pad=args.slice_tail_pad,
                track_name=track,
            )

    if use_slicing and slices:
        venue_dir = finalize_track.venue_dir_name(track)
        slices_root = os.path.join(out, "slices")
        os.makedirs(slices_root, exist_ok=True)
        stage_dir = os.path.join(out, "rf2", venue_dir)

        print("\nslicing %s into %d point-to-point stages (corridor r=%.0fm, pad=-%.0f/+%.0fm):"
              % (track, len(slices), args.track_split_crop_distance_m, args.slice_lead_pad, args.slice_tail_pad))
        slice_entries = []
        for s in slices:
            k = s["slice_index"]
            sdir = os.path.join(slices_root, "p%d" % k)
            os.makedirs(sdir, exist_ok=True)
            spec_path = os.path.join(sdir, "slice_spec.json")
            with open(spec_path, "w", encoding="utf-8") as sf:
                json.dump(s, sf, indent=1)
            preview_path = os.path.join(sdir, "preview.png")
            track_slice.render_slice_preview_png(fast_lane_pts, s["ai_pts_ac"], preview_path)
            print("   Part %d/%d: %-16s  [%.0f .. %.0f m]  (%.2f km)  -> p%d_*"
                  % (k, len(slices), s["layout_id"], s["s_start"], s["s_end"],
                     s["stage_length_m"] / 1000.0, k))
            slice_entries.append({
                "slice_index": k,
                "layout_id": s["layout_id"],
                "display_name": s["display_name"],
                "gmt_prefix": "p%d_" % k,
                "s_start": s["s_start"],
                "s_end": s["s_end"],
                "stage_length_m": s["stage_length_m"],
                "dir": sdir,
                "spec": spec_path,
                "preview": preview_path,
            })

        manifest_path = os.path.join(out, "slices_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as mf:
            json.dump({
                "track": track,
                "venue_dir": venue_dir,
                "slice_count": len(slices),
                "lat_radius": float(args.track_split_crop_distance_m),
                "lead_pad": float(args.slice_lead_pad),
                "tail_pad": float(args.slice_tail_pad),
                "slices": [
                    {kk: vv for kk, vv in e.items() if kk not in ("dir", "spec", "preview")}
                    for e in slice_entries
                ],
            }, mf, indent=1)

        steam_paths.write_effective_config(
            os.path.join(out, steam_paths.INI_NAME),
            {k: getattr(args, k) for k in steam_paths.TRACK_CONFIG_DEFAULTS},
        )

        cam_max_dist = max(350.0, float(args.track_split_crop_distance_m))
        for idx, entry in enumerate(slice_entries):
            k = entry["slice_index"]
            n_tot = len(slice_entries)
            sdir = entry["dir"]
            lid = entry["layout_id"]
            aiw_out = os.path.join(sdir, lid + ".AIW")
            cam_out = os.path.join(sdir, lid + ".cam")
            sectors_out = os.path.join(sdir, "sectors.json")
            gmt_dir = os.path.join(sdir, "gmt")
            record = os.path.join(gmt_dir, "exported.json")

            step(4, "waypoints, grid and pit lane [Part %d/%d]" % (k, n_tot))
            run(stage_cmd("make_aiw.py", args.track_dir, aiw_out,
                          "--narrow-mode", args.aiw_narrow_mode,
                          "--slice", entry["spec"], *lay))

            step(5, "trackside cameras [Part %d/%d]" % (k, n_tot))
            run(stage_cmd("make_cam.py", args.track_dir, cam_out,
                          "--aiw", aiw_out,
                          "--max-cam-dist", repr(cam_max_dist), *lay))

            step(6, "geometry [Part %d/%d]" % (k, n_tot))
            if args.skip_geometry and os.path.isdir(gmt_dir):
                print("   reusing existing meshes")
                log = ""
            else:
                if os.path.isdir(gmt_dir):
                    shutil.rmtree(gmt_dir)
                log = blender_stage(
                    [args.blender, "--background", "--factory-startup", "--python",
                     steam_paths.BLENDER_STAGE, "--", os.path.join(out, "material_map.json")],
                    ["--diffuse", args.diffuse, "--ambient", args.ambient, "--gain", args.gain,
                     "--coarsening", repr(args.mesh_coarsening),
                     "--surface-albedo", repr(args.surface_albedo),
                     "--cutout-albedo", repr(args.cutout_albedo),
                     "--corridor", entry["spec"],
                     "--sectors", sectors_out],
                    gmt_dir, args.jobs)
            try:
                exported = json.load(open(record))
            except Exception:
                exported = []
            if not exported:
                print(log[-2500:] if not args.skip_geometry else "")
                raise SystemExit("geometry stage produced nothing for Part %d; see the output above" % k)
            print("   %d meshes exported" % len(exported))

            step(7, "scene, database and stage [Part %d/%d]" % (k, n_tot))
            is_first = (idx == 0)
            is_last = (idx == n_tot - 1)
            cmd = stage_cmd("finalize_track.py", out, "--hour", args.hour,
                            "--ambient", args.scene_ambient,
                            "--road-smoothness", repr(args.road_smoothness),
                            "--mesh-coarsening", repr(args.mesh_coarsening),
                            "--layout-id", lid,
                            "--venue-name", entry["display_name"],
                            "--venue-dir", venue_dir,
                            "--gmt-prefix", entry["gmt_prefix"],
                            "--gmt-dir", gmt_dir,
                            "--aiw-path", aiw_out,
                            "--cam-path", cam_out,
                            "--stage-dir", stage_dir,
                            "--length-km", "%.4f" % (entry["stage_length_m"] / 1000.0),
                            "--preview", entry["preview"],
                            "--texconv", steam_paths.TEXCONV)
            if not is_first:
                cmd += ["--no-clean-stage", "--skip-maps"]
            if is_last and args.install:
                cmd += ["--install", args.install]
            run(cmd)

        if args.install:
            for entry in slice_entries:
                lay_inst = os.path.join(args.install, venue_dir, entry["layout_id"])
                for f in os.listdir(lay_inst) if os.path.isdir(lay_inst) else []:
                    if f.lower().endswith((".cbash", ".rrshd")):
                        os.remove(os.path.join(lay_inst, f))
        if args.package:
            step(8, "package into MAS and RFCMP")
            import package_rfcmp
            target_dir = os.path.join(steam_paths.APP_DIR, "out") if steam_paths.IS_STANDALONE else out
            package_rfcmp.package_track(stage_dir, output_rfcmp=target_dir, name=track)

        if WARNINGS:
            print("\n%d warning(s) -- read these before loading the track:" % len(set(WARNINGS)))
            for w in dict.fromkeys(WARNINGS):
                print("   " + w[:200])
        print("\n%s ready (%d sliced parts in %s)" % (track, len(slice_entries), venue_dir))
        return

    step(4, "waypoints, grid and pit lane")
    run(stage_cmd("make_aiw.py", args.track_dir, os.path.join(out, track + ".AIW"),
                  "--narrow-mode", args.aiw_narrow_mode, *lay))

    step(5, "trackside cameras")
    run(stage_cmd("make_cam.py", args.track_dir, os.path.join(out, track + ".cam"),
                  "--aiw", os.path.join(out, track + ".AIW"), *lay))

    step(6, "geometry (this is the slow one)")
    gmt_dir = os.path.join(out, "gmt")
    record = os.path.join(gmt_dir, "exported.json")
    if args.skip_geometry and os.path.isdir(gmt_dir):
        print("   reusing existing meshes")
    else:
        # Start from empty. Meshes left from a previous run would otherwise be
        # installed alongside a scene file that does not reference them.
        if os.path.isdir(gmt_dir):
            shutil.rmtree(gmt_dir)
        log = blender_stage(
            [args.blender, "--background", "--factory-startup", "--python",
             steam_paths.BLENDER_STAGE, "--", os.path.join(out, "material_map.json")],
            ["--diffuse", args.diffuse, "--ambient", args.ambient, "--gain", args.gain,
             "--coarsening", repr(args.mesh_coarsening),
             "--surface-albedo", repr(args.surface_albedo),
             "--cutout-albedo", repr(args.cutout_albedo)],
            gmt_dir, args.jobs)

    # Blender can fail without a non-zero exit code, so check the result rather
    # than trusting it: an empty record means nothing was exported.
    try:
        exported = json.load(open(record))
    except Exception:
        exported = []
    if not exported:
        print(log[-2500:] if not args.skip_geometry else "")
        raise SystemExit("geometry stage produced nothing; see the output above")
    print("   %d meshes exported" % len(exported))

    step(7, "scene, database and install")
    steam_paths.write_effective_config(
        os.path.join(out, steam_paths.INI_NAME),
        {k: getattr(args, k) for k in steam_paths.TRACK_CONFIG_DEFAULTS},
    )
    cmd = stage_cmd("finalize_track.py", out, "--hour", args.hour,
                    "--ambient", args.scene_ambient,
                    "--road-smoothness", repr(args.road_smoothness),
                    "--mesh-coarsening", repr(args.mesh_coarsening))
    preview = track_preview(args.track_dir, args.layout)
    if preview:
        cmd += ["--preview", preview, "--texconv", steam_paths.TEXCONV]
    else:
        print("   no AC track map or preview image found; menu images will be omitted")
    if args.install:
        cmd += ["--install", args.install]
    run(cmd)

    import finalize_track
    vdir = finalize_track.venue_dir_name(track)
    if args.install:
        lay = os.path.join(args.install, vdir, vdir)
        for f in os.listdir(lay) if os.path.isdir(lay) else []:
            if f.lower().endswith((".cbash", ".rrshd")):
                os.remove(os.path.join(lay, f))
    if args.package:
        step(8, "package into MAS and RFCMP")
        import package_rfcmp
        rf2_stage = os.path.join(out, "rf2", vdir)
        target_dir = os.path.join(steam_paths.APP_DIR, "out") if steam_paths.IS_STANDALONE else out
        package_rfcmp.package_track(rf2_stage, output_rfcmp=target_dir)

    if WARNINGS:
        print("\n%d warning(s) -- read these before loading the track:" % len(set(WARNINGS)))
        for w in dict.fromkeys(WARNINGS):
            print("   " + w[:200])
    print("\n%s ready" % track)


if __name__ == "__main__":
    main()
