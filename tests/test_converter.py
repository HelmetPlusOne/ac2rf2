import os
import sys
import types
import struct
import tempfile
import unittest
from unittest import mock

import kn5


class Kn5Tests(unittest.TestCase):
    def test_kn5_reads_skinned_mesh_nodes(self):
        def kstr(s):
            b = s.encode("utf-8")
            return struct.pack("<I", len(b)) + b

        buf = bytearray(b"sc6969")
        buf += struct.pack("<II", 6, 0)  # version 6 + extra u32
        buf += struct.pack("<I", 0)      # 0 textures
        # 1 minimal material
        buf += struct.pack("<I", 1)
        buf += kstr("marshal_mat") + kstr("ksPerPixel")
        buf += struct.pack("<BBI", 0, 0, 0)
        buf += struct.pack("<II", 0, 0)  # 0 props, 0 textures
        # Root type=1 node with 1 skinned child (type=3)
        buf += struct.pack("<I", 1) + kstr("root") + struct.pack("<IB", 1, 1)
        buf += struct.pack("<16f", 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
        # Type=3 skinned mesh: cs, vis, tr BEFORE bones; ends at lod_out (no sphere/renderable)
        buf += struct.pack("<I", 3) + kstr("Marshall_02") + struct.pack("<IB", 0, 1)
        buf += struct.pack("<BBB", 1, 1, 0)  # cast_shadows, visible, transparent
        buf += struct.pack("<I", 1) + kstr("Hips") + struct.pack("<16f", *([0.0] * 16))
        buf += struct.pack("<I", 3)          # 3 vertices * 76 bytes
        for x in (0.0, 1.0, 2.0):
            buf += struct.pack("<3f3f2f3f4f4f",
                               x, 1.5, 0.0,       # pos
                               0.0, 1.0, 0.0,     # normal
                               0.25, 0.75,        # uv
                               1.0, 0.0, 0.0,     # tangent
                               1.0, 0.0, 0.0, 0.0,# bone weights
                               0.0, 0.0, 0.0, 0.0)# bone indices
        buf += struct.pack("<I3H", 3, 0, 1, 2)
        buf += struct.pack("<IIff", 0, 0, 0.0, 250.0)  # material_id, layer, lod_in, lod_out

        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "marshal.kn5")
            with open(path, "wb") as f:
                f.write(buf)
            k = kn5.KN5(path, geometry=True)
            self.assertEqual(k.consumed, k.size)
            skinned = [n for n in k.walk() if n.type == 3]
            self.assertEqual(len(skinned), 1)
            n = skinned[0]
            self.assertEqual((n.cast_shadows, n.visible, n.transparent, n.renderable), (1, 1, 0, 1))
            self.assertEqual(n.lod_out, 250.0)
            self.assertEqual(n.verts, [(0.0, 1.5, 0.0), (1.0, 1.5, 0.0), (2.0, 1.5, 0.0)])
            self.assertEqual(n.normals[0], (0.0, 1.0, 0.0))
            self.assertEqual(n.uvs[0], (0.25, 0.75))
            self.assertEqual(n.indices, (0, 1, 2))

    def test_read_ini_and_cameras_tolerate_preamble_and_bom(self):
        import convert_track
        import make_cam

        with tempfile.TemporaryDirectory() as root:
            surf = os.path.join(root, "surfaces.ini")
            with open(surf, "wb") as f:
                f.write(
                    b"\xef\xbb\xbfV1.0\r\n"
                    b"[SURFACE_0]\r\n"
                    b"// comment\r\n"
                    b"KEY=ROAD\r\n"
                    b"FRICTION=0.97\r\n"
                )
            cp = convert_track.read_ini(surf)
            self.assertEqual(cp["SURFACE_0"]["KEY"], "ROAD")
            self.assertEqual(cp["SURFACE_0"]["FRICTION"], "0.97")

            cam = os.path.join(root, "cameras.ini")
            with open(cam, "wb") as f:
                f.write(
                    b"\xef\xbb\xbfV1.0\r\n"
                    b"[CAMERA_0]\r\n"
                    b"POSITION=1,2,3\r\n"
                    b"FORWARD=0,0,1\r\n"
                )
            cams = make_cam.read_cameras(root)
            self.assertEqual(len(cams), 1)
            self.assertEqual(cams[0]["pos"], [-1.0, 2.0, 3.0])

    def test_long_texture_filenames_stay_within_gmt_limit(self):
        import convert_track

        long_a = "veg_nurb_tree_pine_b_xlarge_background_002_diff_packmaskNEW.dds"
        long_b = "veg_nurb_tree_pine_b_xlarge_background_002_diff_packmaskOLD.dds"
        mapped = convert_track.texture_filenames([long_a, long_b, "short.dds"])
        self.assertEqual(mapped["short.dds"], "short.dds")
        for orig in (long_a, long_b):
            self.assertLessEqual(len(mapped[orig]), convert_track.MAX_TEX_FILENAME)
            self.assertTrue(mapped[orig].endswith(".dds"))
        self.assertNotEqual(mapped[long_a].lower(), mapped[long_b].lower())

        # Suffixes appended in bake_layers keep total filename <= MAX_TEX_FILENAME
        # while preserving the trailing suffix (_a102, _a102_d80, _baked, _base).
        stem = os.path.splitext(mapped[long_a])[0]
        for suf in ("_a102", "_a102_d80", "_baked", "_base", "_detail_nm"):
            out = convert_track.fit_tex_stem(stem, suf) + ".dds"
            self.assertLessEqual(len(out), convert_track.MAX_TEX_FILENAME)
            self.assertTrue(out.endswith(suf + ".dds"))

    def test_instance_identifier_caps_overlong_names(self):
        import finalize_track

        used = {"skyboxi", "clouds", "sky", "xpitin", "xpitout"}
        self.assertEqual(finalize_track.instance_identifier("xfinish", used), "xfinish")
        self.assertEqual(
            finalize_track.instance_identifier("a" * 31, used), "a" * 31
        )

        long_names = [
            "pitstop__metal_fence_extruded_001_SUB0",
            "pitstop__metal_fence_extruded_001_SUB1",
            "corkscrew_traliccio_fili_001_SUB1",
            "ADV_corkscrew_mazda_coopertires_navidad_SUB0",
            "ADV_corkscrew_mazda_coopertires_navidad_SUB1",
        ]
        shortened = [finalize_track.instance_identifier(n, used) for n in long_names]
        for s in shortened:
            self.assertLessEqual(len(s), finalize_track.MAX_INSTANCE_NAME_LENGTH)
        self.assertEqual(len({s.casefold() for s in shortened}), len(long_names))

        # Deterministic without collision set.
        self.assertEqual(
            finalize_track.instance_identifier(long_names[0]),
            finalize_track.instance_identifier(long_names[0]),
        )

        # Duplicate short names get disambiguated when a used set is supplied.
        dup_used = set()
        first = finalize_track.instance_identifier("x" * 20, dup_used)
        second = finalize_track.instance_identifier("x" * 20, dup_used)
        self.assertNotEqual(first.casefold(), second.casefold())
        self.assertLessEqual(len(second), finalize_track.MAX_INSTANCE_NAME_LENGTH)

    def test_road_smoothness_to_sigma_maps_uniformly(self):
        import steam_paths

        self.assertEqual(steam_paths.road_smoothness_to_sigma(0.0), 0.0)
        self.assertEqual(steam_paths.road_smoothness_to_sigma(0.5), 4.0)
        self.assertEqual(steam_paths.road_smoothness_to_sigma(1.0), 8.0)
        self.assertEqual(steam_paths.road_smoothness_to_sigma(0.25), 2.0)
        with self.assertRaises(ValueError):
            steam_paths.road_smoothness_to_sigma(-0.1)
        with self.assertRaises(ValueError):
            steam_paths.road_smoothness_to_sigma(1.1)

    def test_smooth_positions_mls_reproduces_quadratic_surfaces_exact(self):
        import road_smooth
        import numpy as np

        xs = np.linspace(-15.0, 15.0, 21)
        zs = np.linspace(-15.0, 15.0, 21)
        gx, gz = np.meshgrid(xs, zs)
        x = gx.ravel()
        z = gz.ravel()
        # Quadratic surface: Y = 2.0 + 0.1*X - 0.05*Z + 0.003*X^2 - 0.002*X*Z + 0.004*Z^2
        y = 2.0 + 0.1 * x - 0.05 * z + 0.003 * x * x - 0.002 * x * z + 0.004 * z * z
        pos = np.column_stack((x, y, z))

        # Build grid triangulation
        tris = []
        nx, nz = len(xs), len(zs)
        for r in range(nz - 1):
            for c in range(nx - 1):
                i0 = r * nx + c
                i1 = i0 + 1
                i2 = (r + 1) * nx + c
                i3 = i2 + 1
                tris.append((i0, i1, i2))
                tris.append((i1, i3, i2))

        smoothed, stats = road_smooth.smooth_positions_mls(pos, tris, sigma=4.0)
        self.assertEqual(stats["verts"], len(pos))
        # Interior points must match quadratic surface to < 1e-4 m
        interior = (np.abs(x) < 8.0) & (np.abs(z) < 8.0)
        self.assertTrue(interior.any())
        max_err = float(np.abs(smoothed[interior, 1] - pos[interior, 1]).max())
        self.assertLess(max_err, 1e-4)

    def test_track_preview_prefers_layout_map_and_skips_tiny_placeholders(self):
        import build_track

        def write_png_header(path, width, height):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            header = (
                b"\x89PNG\r\n\x1a\n"
                + struct.pack(">I", 13)
                + b"IHDR"
                + struct.pack(">II", width, height)
                + b"\x08\x06\x00\x00\x00"
            )
            with open(path, "wb") as f:
                f.write(header)

        with tempfile.TemporaryDirectory() as root:
            write_png_header(os.path.join(root, "map.png"), 800, 600)
            write_png_header(os.path.join(root, "ui", "nords", "preview.png"), 355, 200)
            write_png_header(os.path.join(root, "ui", "nords", "outline.png"), 365, 192)
            # Layout-specific outline beats root map when layout map is missing or tiny.
            write_png_header(os.path.join(root, "nords", "map.png"), 20, 20)
            self.assertEqual(
                build_track.track_preview(root, "nords"),
                os.path.join(root, "ui", "nords", "outline.png"),
            )
            # Full-size layout map beats outline and preview.
            write_png_header(os.path.join(root, "nords", "map.png"), 1579, 1244)
            self.assertEqual(
                build_track.track_preview(root, "nords"),
                os.path.join(root, "nords", "map.png"),
            )

    def test_stages_menu_images_from_ac_track_map(self):
        import numpy as np
        import finalize_track

        seen_loading_canvas = {}

        def fake_texconv(command, **_kwargs):
            output_dir = command[command.index("-o") + 1]
            image_format = command[command.index("-ft") + 1].upper()
            src = command[-1]
            stem = os.path.splitext(os.path.basename(src))[0]
            out_path = os.path.join(output_dir, stem + "." + image_format)

            if image_format == "TGA":
                if "-w" in command and "-h" in command:
                    tw = int(command[command.index("-w") + 1])
                    th = int(command[command.index("-h") + 1])
                    src_img = finalize_track._read_tga_bgra(src)
                    ys = np.linspace(0, src_img.shape[0] - 1, th).astype(np.intp)
                    xs = np.linspace(0, src_img.shape[1] - 1, tw).astype(np.intp)
                    resized = src_img[np.ix_(ys, xs)]
                    finalize_track._write_tga_bgra(out_path, resized, bottom_up=False)
                else:
                    # Synthetic 200x400 RGBA track map: transparent border + bright vertical stripe
                    arr = np.zeros((400, 200, 4), dtype=np.uint8)
                    arr[40:360, 80:120, :3] = 255
                    arr[40:360, 80:120, 3] = 255
                    finalize_track._write_tga_bgra(out_path, arr, bottom_up=False)
            elif image_format == "JPG":
                seen_loading_canvas["img"] = finalize_track._read_tga_bgra(src)
                with open(out_path, "wb") as f:
                    f.write(b"\xff\xd8\xffJPG")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as root:
            preview = os.path.join(root, "map.png")
            layout_dir = os.path.join(root, "layout")
            os.makedirs(layout_dir)
            with open(preview, "wb") as f:
                f.write(b"png")

            with mock.patch.object(finalize_track.subprocess, "run",
                                   side_effect=fake_texconv):
                count = finalize_track.stage_menu_images(
                    preview, layout_dir, "sample_track", "texconv.exe")

            self.assertEqual(count, 4)
            # Loading screen canvas is 1920x1080, dark background, centered bright track.
            canvas = seen_loading_canvas["img"]
            self.assertEqual(canvas.shape, (1080, 1920, 4))
            self.assertLess(int(canvas[0, 0, 0]), 40)
            self.assertGreater(int(canvas[540, 960, 0]), 200)
            with open(os.path.join(layout_dir, "sample_track_loading.jpg"), "rb") as f:
                self.assertEqual(f.read(), b"\xff\xd8\xffJPG")

            # Mini TGA is 252x249 32-bit bottom-up RGBA with transparent corners and visible center.
            mini_path = os.path.join(layout_dir, "sample_trackmini.tga")
            with open(mini_path, "rb") as f:
                hdr = f.read(18)
            self.assertEqual(hdr[2], 2)
            self.assertEqual(struct.unpack_from("<HH", hdr, 12), (252, 249))
            self.assertEqual((hdr[16], hdr[17]), (32, 8))
            mini = finalize_track._read_tga_bgra(mini_path)
            self.assertEqual(int(mini[0, 0, 3]), 0)
            self.assertEqual(int(mini[124, 126, 3]), 255)

            # Check that Thmb.tga and icon.tga were created as copies of mini.tga
            with open(mini_path, "rb") as mf:
                expected_bytes = mf.read()
            for extra in ("sample_trackThmb.tga", "sample_trackicon.tga"):
                self.assertTrue(os.path.isfile(os.path.join(layout_dir, extra)))
                with open(os.path.join(layout_dir, extra), "rb") as f:
                    self.assertEqual(f.read(), expected_bytes)

    def test_target_dimensions_scales_and_snaps_power_of_two(self):
        import fix_textures

        # Scaled down when >= min_size, respecting destination floor (512 for min_size=1024)
        self.assertEqual(fix_textures.target_dimensions(2048, 2048, scale=0.5, min_size=1024), (1024, 1024))
        self.assertEqual(fix_textures.target_dimensions(1024, 512, scale=0.5, min_size=1024), (512, 256))
        # Destination floor prevents scaling 1024 down to 256
        self.assertEqual(fix_textures.target_dimensions(1024, 1024, scale=0.25, min_size=1024), (512, 512))
        # Not scaled down when < min_size
        self.assertEqual(fix_textures.target_dimensions(512, 512, scale=0.5, min_size=1024), (512, 512))
        self.assertEqual(fix_textures.target_dimensions(256, 128, scale=0.5, min_size=1024), (256, 128))
        # Non power of two snaps up to power of two
        self.assertEqual(fix_textures.target_dimensions(300, 200, scale=1.0, min_size=1024), (512, 256))

    def test_expected_dds_bytes(self):
        import fix_textures

        # DXT1 4x4 with 3 mips: header (128) + 4x4 (8) + 2x2 (8) + 1x1 (8) = 152 bytes
        self.assertEqual(fix_textures.expected_dds_bytes(4, 4, b"DXT1", 3), 152)
        # DXT5 4x4 with 3 mips: header (128) + 4x4 (16) + 2x2 (16) + 1x1 (16) = 176 bytes
        self.assertEqual(fix_textures.expected_dds_bytes(4, 4, b"DXT5", 3), 176)
        # DXT1 1024x1024 1 mip: 128 + 256*256*8 = 524416 bytes
        self.assertEqual(fix_textures.expected_dds_bytes(1024, 1024, b"DXT1", 1), 128 + 256 * 256 * 8)
        # Non-block format returns None
        self.assertIsNone(fix_textures.expected_dds_bytes(100, 100, b"RGBA", 1))

    def test_load_config_reads_texture_scaling_and_road_smoothness(self):
        import steam_paths

        with tempfile.TemporaryDirectory() as root:
            # Default when no file
            cfg = steam_paths.load_config(root)
            self.assertFalse(cfg["exists"])
            self.assertEqual(cfg["texture_scale"], 1.0)
            self.assertEqual(cfg["texture_scale_min_size"], 1024)
            self.assertEqual(cfg["road_smoothness"], 0.0)

            # Custom INI
            ini_path = os.path.join(root, "ac2rf2.ini")
            with open(ini_path, "w", encoding="utf-8") as f:
                f.write("[track]\ntexture_scale = 0.5\ntexture_scale_min_size = 512\nroad_smoothness = 0.25\n")
            cfg = steam_paths.load_config(root)
            self.assertTrue(cfg["exists"])
            self.assertEqual(cfg["texture_scale"], 0.5)
            self.assertEqual(cfg["texture_scale_source"], "ini")
            self.assertEqual(cfg["texture_scale_min_size"], 512)
            self.assertEqual(cfg["road_smoothness"], 0.25)
            self.assertEqual(cfg["road_smooth_sigma"], 2.0)
            self.assertEqual(cfg["mesh_coarsening"], 0.0)

            # Custom INI with mesh_coarsening
            with open(ini_path, "w", encoding="utf-8") as f:
                f.write("[track]\nmesh_coarsening = 0.5\n")
            cfg = steam_paths.load_config(root)
            self.assertEqual(cfg["mesh_coarsening"], 0.5)
            self.assertEqual(cfg["mesh_coarsening_source"], "ini")

    def test_mesh_coarsening_role_classification_and_monotonic_ratios(self):
        import mesh_coarsen

        # Skipped roles: tiny meshes, backdrops, timing, non-rendered non-physical.
        self.assertIsNone(mesh_coarsen.classify_mesh_role(
            {"render": True, "physical": False, "tris": 32}))
        self.assertIsNone(mesh_coarsen.classify_mesh_role(
            {"render": True, "physical": False, "backdrop": True, "tris": 500}))
        self.assertIsNone(mesh_coarsen.classify_mesh_role(
            {"render": False, "physical": True, "timing": True, "tris": 500}))
        self.assertIsNone(mesh_coarsen.classify_mesh_role(
            {"render": False, "physical": False, "tris": 500}))

        # Active roles.
        self.assertEqual(
            mesh_coarsen.classify_mesh_role(
                {"render": False, "physical": True, "surface": "ROAD", "tris": 500}),
            "road_physical",
        )
        self.assertEqual(
            mesh_coarsen.classify_mesh_role(
                {"render": True, "physical": True, "surface": "GRASS", "tris": 500}),
            "road_physical",
        )
        self.assertEqual(
            mesh_coarsen.classify_mesh_role(
                {"render": False, "physical": True, "surface": "WALL", "tris": 500}),
            "collision_offtrack",
        )
        self.assertEqual(
            mesh_coarsen.classify_mesh_role(
                {"render": True, "physical": False, "decal": True, "tris": 500}),
            "road_physical",
        )
        self.assertEqual(
            mesh_coarsen.classify_mesh_role(
                {"render": True, "physical": False, "track_surface": True, "tris": 500}),
            "track_visual",
        )
        self.assertEqual(
            mesh_coarsen.classify_mesh_role(
                {"render": True, "physical": False, "track_surface": False, "tris": 500}),
            "scenery",
        )

        # Disabled at 0.0; strictly decreasing (stronger coarsening) as c -> 1.0.
        for role, expected_min in mesh_coarsen.ROLE_MIN_RATIO.items():
            self.assertEqual(mesh_coarsen.coarsen_ratio(0.0, role), 1.0)
            r25 = mesh_coarsen.coarsen_ratio(0.25, role)
            r50 = mesh_coarsen.coarsen_ratio(0.50, role)
            r75 = mesh_coarsen.coarsen_ratio(0.75, role)
            r100 = mesh_coarsen.coarsen_ratio(1.0, role)
            self.assertTrue(1.0 > r25 > r50 > r75 > r100 == expected_min)

        # Invalid coarsening values raise ValueError.
        for bad in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                mesh_coarsen.coarsen_ratio(bad, "scenery")

        # Early no-op guard returns input unchanged without needing Blender.
        v = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
        u = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
        f = [(0, 1, 2)]
        n = [(0.0, 0.0, 1.0)] * 3
        self.assertEqual(mesh_coarsen.coarsen_geometry(v, u, f, n, 1.0), (v, u, f, n))
        self.assertEqual(mesh_coarsen.coarsen_geometry(v, u, f, n, 0.5), (v, u, f, n))

    def test_normal_dedup_scales_with_mesh_coarsening_and_preserves_creases(self):
        import gmt_dedup
        import math
        from unittest import mock

        # 0.0 preserves legacy 500.0 quantization; higher coarsening loosens monotonically.
        self.assertEqual(gmt_dedup.normal_dedup_quant(0.0), gmt_dedup.DEFAULT_NORMAL_QUANT)
        q25 = gmt_dedup.normal_dedup_quant(0.25)
        q50 = gmt_dedup.normal_dedup_quant(0.50)
        q75 = gmt_dedup.normal_dedup_quant(0.75)
        q100 = gmt_dedup.normal_dedup_quant(1.0)
        self.assertTrue(gmt_dedup.DEFAULT_NORMAL_QUANT > q25 > q50 > q75 > q100 > 6.0)
        for bad in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                gmt_dedup.normal_dedup_quant(bad)

        # Build 3 96-byte rF2 TVertex2 records:
        #   v0: normal (0, 1, 0)
        #   v1: normal tilted ~2.5 deg (sin=0.0436, cos=0.9990) -> smooth jitter
        #   v2: normal tilted 90 deg (1, 0, 0) -> hard architectural crease
        a = math.radians(2.5)
        tan = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        uvs = (0.25, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        v0 = struct.pack("<6f4I6f8f", 1.0, 2.0, 3.0, 0.0, 1.0, 0.0, 0xFFFFFFFF, 0, 0, 0, *tan, *uvs)
        v1 = struct.pack("<6f4I6f8f", 1.0, 2.0, 3.0, math.sin(a), math.cos(a), 0.0, 0xFFFFFFFF, 0, 0, 0, *tan, *uvs)
        v2 = struct.pack("<6f4I6f8f", 1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0xFFFFFFFF, 0, 0, 0, *tan, *uvs)
        raw_verts = v0 + v1 + v2

        # At coarsening=0.0 (K=500): all 3 remain separate.
        q0 = gmt_dedup.normal_dedup_quant(0.0)
        _, vc0, _ = gmt_dedup._dedup_mesh_vertices(raw_verts, 0, 3, normal_quant=q0)
        self.assertEqual(vc0, 3)

        # At coarsening=1.0 (K~=7.16, ~8 deg): v0 and v1 merge, 90 deg crease v2 stays split!
        new_vb, vc_fast, remap_fast = gmt_dedup._dedup_mesh_vertices(
            raw_verts, 0, 3, normal_quant=q100)
        self.assertEqual(vc_fast, 2)
        self.assertEqual(int(remap_fast[0]), int(remap_fast[1]))
        self.assertNotEqual(int(remap_fast[0]), int(remap_fast[2]))

        # NumPy and pure-Python paths must stay byte-for-byte identical.
        with mock.patch.object(gmt_dedup, "_np", None):
            new_vb_py, vc_py, remap_py = gmt_dedup._dedup_mesh_vertices(
                raw_verts, 0, 3, normal_quant=q100)
        self.assertEqual((new_vb, vc_fast, list(remap_fast)),
                         (new_vb_py, vc_py, list(remap_py)))

    def test_cli_dispatches_build_track_and_convert_multiple_tracks(self):
        import ac2rf2
        import build_track
        import convert_multiple_tracks

        seen = []

        def fake_build():
            seen.append(("build", list(sys.argv)))
            return 0

        def fake_batch():
            seen.append(("batch", list(sys.argv)))
            return 0

        with mock.patch.object(build_track, "main", side_effect=fake_build), \
                mock.patch.object(convert_multiple_tracks, "main", side_effect=fake_batch):
            self.assertEqual(ac2rf2.main(["build_track", "C:\\track", "--hour", "10:00"]), 0)
            self.assertEqual(ac2rf2.main(["convert_multiple_tracks", "tracks.txt"]), 0)
            self.assertEqual(ac2rf2.main(["--stage", "build_track", "C:\\track2"]), 0)

        self.assertEqual(seen[0][0], "build")
        self.assertEqual(seen[0][1][1:], ["C:\\track", "--hour", "10:00"])
        self.assertEqual(seen[1][0], "batch")
        self.assertEqual(seen[1][1][1:], ["tracks.txt"])
        self.assertEqual(seen[2][0], "build")
        self.assertEqual(seen[2][1][1:], ["C:\\track2"])

    def test_cli_stage_dispatch_handles_script_only_modules(self):
        import ac2rf2

        for stage in ("make_aiw", "make_cam"):
            self.assertEqual(ac2rf2.main(["--stage", stage, "--help"]), 0)

    def test_drag_and_drop_directory_and_batch_file(self):
        import ac2rf2
        import build_track
        import convert_multiple_tracks

        seen = []

        def fake_build():
            seen.append(("build", list(sys.argv)))
            return 0

        def fake_batch():
            seen.append(("batch", list(sys.argv)))
            return 0

        with tempfile.TemporaryDirectory() as root:
            single_track = os.path.join(root, "targa")
            multi_track = os.path.join(root, "nords")
            batch_file = os.path.join(root, "tracks.txt")
            os.makedirs(single_track)
            os.makedirs(multi_track)
            with open(os.path.join(multi_track, "models_endurance.ini"), "w") as f:
                f.write("")
            with open(os.path.join(multi_track, "models_nordschleife.ini"), "w") as f:
                f.write("")
            with open(batch_file, "w") as f:
                f.write(single_track + ";\n")

            with mock.patch.object(build_track, "main", side_effect=fake_build), \
                    mock.patch.object(convert_multiple_tracks, "main", side_effect=fake_batch), \
                    mock.patch.object(ac2rf2, "_pause_if_explorer"), \
                    mock.patch.object(sys.stdin, "isatty", return_value=True), \
                    mock.patch("builtins.input", return_value="2"):
                self.assertEqual(ac2rf2.main([single_track]), 0)
                self.assertEqual(ac2rf2.main([multi_track]), 0)
                self.assertEqual(ac2rf2.main([batch_file]), 0)

        self.assertEqual(seen[0][0], "build")
        self.assertEqual(seen[0][1][1:], [single_track])
        self.assertEqual(seen[1][0], "build")
        self.assertEqual(seen[1][1][1:], [multi_track, "--layout", "nordschleife"])
        self.assertEqual(seen[2][0], "batch")
        self.assertEqual(seen[2][1][1:], [batch_file])

    def test_convert_multiple_tracks_build_command_install_flag(self):
        import convert_multiple_tracks

        cmd_default = convert_multiple_tracks.build_command("C:\\track", "layout1")
        self.assertNotIn("--install", cmd_default)
        self.assertIn("layout1", cmd_default)

        cmd_custom = convert_multiple_tracks.build_command("C:\\track", None, install="auto")
        self.assertIn("--install", cmd_custom)
        self.assertIn("auto", cmd_custom)

    def test_package_rfcmp_target_path_resolution(self):
        import package_rfcmp
        import steam_paths

        with tempfile.TemporaryDirectory() as root:
            # Stage directory: <root>/work/my_track/rf2/my_track
            track_work = os.path.join(root, "work", "my_track")
            stage_dir = os.path.join(track_work, "rf2", "my_track")
            assets_dir = os.path.join(stage_dir, "Assets")
            os.makedirs(assets_dir)
            dist_dir = os.path.join(root, "dist")
            dist_out = os.path.join(dist_dir, "out")
            os.makedirs(dist_out)

            # Metadata in .gdb
            with open(os.path.join(stage_dir, "my_track.gdb"), "w") as f:
                f.write("TrackName = High Plains\n")

            calls = []

            def fake_build_rfcmp(mas2, cmpinfo_content, target_rfcmp):
                calls.append((target_rfcmp, cmpinfo_content))
                # Create the file so os.path.getsize succeeds
                with open(target_rfcmp, "wb") as f:
                    f.write(b"RFCMP_DATA")

            with mock.patch.object(package_rfcmp, "find_modmgr", return_value="ModMgr.exe"), \
                    mock.patch.object(package_rfcmp, "find_mas2", return_value="MAS2.exe"), \
                    mock.patch.object(package_rfcmp, "build_mas_archive"), \
                    mock.patch.object(package_rfcmp, "build_rfcmp_via_mas2", side_effect=fake_build_rfcmp):

                # 1. Standalone mode: output_rfcmp=None should resolve to dist/out
                with mock.patch.object(steam_paths, "IS_STANDALONE", True), \
                        mock.patch.object(steam_paths, "APP_DIR", dist_dir):
                    package_rfcmp.package_track(stage_dir, output_rfcmp=None)
                    expected_standalone = os.path.abspath(os.path.join(dist_out, "High_Plains_v1.0.rfcmp"))
                    self.assertEqual(calls[-1][0], expected_standalone)

                # 2. Standalone mode with target directory: output_rfcmp=dist_out
                with mock.patch.object(steam_paths, "IS_STANDALONE", True), \
                        mock.patch.object(steam_paths, "APP_DIR", dist_dir):
                    package_rfcmp.package_track(stage_dir, output_rfcmp=dist_out)
                    self.assertEqual(calls[-1][0], expected_standalone)

                # 3. Repo mode: output_rfcmp=None should resolve to track_work (parent of rf2/)
                with mock.patch.object(steam_paths, "IS_STANDALONE", False):
                    package_rfcmp.package_track(stage_dir, output_rfcmp=None)
                    expected_repo = os.path.abspath(os.path.join(track_work, "High_Plains_v1.0.rfcmp"))
                    self.assertEqual(calls[-1][0], expected_repo)

                # 4. Explicit .rfcmp filename
                custom_rfcmp = os.path.join(root, "custom_package.rfcmp")
                with mock.patch.object(steam_paths, "IS_STANDALONE", True):
                    package_rfcmp.package_track(stage_dir, output_rfcmp=custom_rfcmp)
                    self.assertEqual(calls[-1][0], os.path.abspath(custom_rfcmp))

    def test_check_setup_disabled_settings_formatting(self):
        import io
        import contextlib
        import check_setup

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            check_setup.check(
                track_dir=None,
                need_blender=False,
                texture_scale=1.0,
                road_smoothness=0.0,
                mesh_coarsening=0.0,
            )
        out = buf.getvalue()
        self.assertIn("  texture_scale=1.0 (default)\n", out)
        self.assertIn("  road_smoothness=0 (default)\n", out)
        self.assertIn("  mesh_coarsening=0 (default)\n", out)
        self.assertNotIn("(disabled)", out)

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            check_setup.check(
                track_dir=None,
                need_blender=False,
                texture_scale=0.5,
                road_smoothness=0.25,
                mesh_coarsening=0.5,
            )
        out2 = buf2.getvalue()
        self.assertIn("(from CLI)", out2)
        self.assertIn("  texture_scale=0.5\n", out2)
        self.assertIn("  road_smoothness=0.25\n", out2)
        self.assertIn("  mesh_coarsening=0.5\n", out2)

    def test_package_rfcmp_prints_mas2_capitals_message(self):
        import io
        import contextlib
        import package_rfcmp
        import steam_paths

        with tempfile.TemporaryDirectory() as root:
            stage_dir = os.path.join(root, "track", "rf2", "track")
            os.makedirs(os.path.join(stage_dir, "Assets"))
            with open(os.path.join(stage_dir, "track.gdb"), "w") as f:
                f.write("TrackName = TestTrack\n")

            def fake_rfcmp(mas2, cmpinfo, out_file):
                with open(out_file, "wb") as f:
                    f.write(b"PKG")

            buf = io.StringIO()
            with mock.patch.object(package_rfcmp, "find_modmgr", return_value="ModMgr.exe"), \
                    mock.patch.object(package_rfcmp, "find_mas2", return_value="MAS2.exe"), \
                    mock.patch.object(package_rfcmp, "build_mas_archive"), \
                    mock.patch.object(package_rfcmp, "build_rfcmp_via_mas2", side_effect=fake_rfcmp), \
                    contextlib.redirect_stdout(buf):
                package_rfcmp.package_track(stage_dir)

            out = buf.getvalue()
            self.assertIn(
                "RF2 MAS2.EXE WINDOW WILL BE OPENED AND CLOSED AUTOMATICALLY TO CREATE THE RFCMP FILE.",
                out
            )

    def test_steam_paths_rf2_discovery_and_texconv(self):
        import steam_paths

        with tempfile.TemporaryDirectory() as root:
            # Not an rF2 dir
            self.assertFalse(steam_paths.is_rf2_dir(root))

            # Make it look like an rF2 dir
            tools_dir = os.path.join(root, "Support", "Tools", "MapConverter")
            os.makedirs(tools_dir)
            texconv_exe = os.path.join(tools_dir, "texconv.exe")
            with open(texconv_exe, "wb") as f:
                f.write(b"TEXCONV")

            mas2_exe = os.path.join(root, "Support", "Tools", "MAS2.exe")
            with open(mas2_exe, "wb") as f:
                f.write(b"MAS2")

            self.assertTrue(steam_paths.is_rf2_dir(root))

            # find_texconv should locate Support/Tools/MapConverter/texconv.exe
            found_texconv = steam_paths.find_texconv(root)
            self.assertEqual(os.path.abspath(found_texconv), os.path.abspath(texconv_exe))

            # Test save_rf2_dir_to_config and load_config
            steam_paths.save_rf2_dir_to_config(root, base_dir=root)
            cfg = steam_paths.load_config(base_dir=root)
            self.assertEqual(cfg["rf2_dir"], root)
            self.assertEqual(cfg["rf2_dir_source"], "ini")

            # find_rf2_dir with config should return root
            with mock.patch.object(steam_paths, "load_config", return_value={"rf2_dir": root}):
                self.assertEqual(steam_paths.find_rf2_dir(prompt=False), os.path.realpath(root))

        # probable_rf2_paths should return non-empty list of path candidates
        candidates = steam_paths.probable_rf2_paths()
        self.assertIsInstance(candidates, list)
        self.assertTrue(len(candidates) > 0)

    def test_surfaces_ini_generated_in_work_dir_when_ac_missing(self):
        import io
        import contextlib
        import check_setup
        import convert_track
        import steam_paths

        with tempfile.TemporaryDirectory() as root:
            missing_ac = os.path.join(root, "no_ac")
            work_dir = os.path.join(root, "work_track")
            track_dir = os.path.join(root, "track")
            os.makedirs(os.path.join(track_dir, "data"))
            with open(os.path.join(track_dir, "data", "surfaces.ini"), "w", encoding="utf-8") as f:
                f.write("[SURFACE_0]\nKEY=ASPHALT\nFRICTION=0.98\nIS_VALID_TRACK=1\n")

            surfaces = convert_track.load_surfaces(track_dir, missing_ac, work_dir=work_dir)
            written_path = os.path.join(work_dir, "surfaces.ini")
            self.assertTrue(os.path.isfile(written_path))
            for key in ("ROAD", "GRASS", "KERB", "SAND", "ASPHALT"):
                self.assertIn(key, surfaces)
            self.assertTrue(surfaces["ROAD"]["valid"])
            self.assertEqual(surfaces["ASPHALT"]["friction"], 0.98)

            # When AC system/data/surfaces.ini exists, prefer it without writing to a fresh work_dir
            real_ac = os.path.join(root, "real_ac")
            ac_surf_dir = os.path.join(real_ac, "system", "data")
            os.makedirs(ac_surf_dir)
            ac_surf = os.path.join(ac_surf_dir, "surfaces.ini")
            with open(ac_surf, "w", encoding="utf-8") as f:
                f.write("[SURFACE_0]\nKEY=CUSTOMROAD\nFRICTION=0.95\nIS_VALID_TRACK=1\n")
            fresh_work = os.path.join(root, "fresh_work")
            resolved = steam_paths.resolve_surfaces_ini(real_ac, work_dir=fresh_work)
            self.assertEqual(os.path.abspath(resolved), os.path.abspath(ac_surf))
            self.assertFalse(os.path.exists(os.path.join(fresh_work, "surfaces.ini")))

            # check_setup should report ok (not problem) when AC_DIR does not exist
            buf = io.StringIO()
            with mock.patch.object(steam_paths, "AC_DIR", missing_ac), \
                    contextlib.redirect_stdout(buf):
                check_setup.check(track_dir=None, need_blender=False)
            out = buf.getvalue()
            self.assertIn("built-in default surfaces.ini", out)
            self.assertNotIn("Assetto Corsa not found", out)

    def test_package_rfcmp_rejects_over_4gb_mas_without_running_mas2(self):
        import package_rfcmp

        with tempfile.TemporaryDirectory() as root:
            mas_a = os.path.join(root, "a.mas")
            mas_b = os.path.join(root, "b.mas")
            for p in (mas_a, mas_b):
                with open(p, "wb") as f:
                    f.write(package_rfcmp.MAS_MAGIC + b"\x00" * 16)

            # 1. Single MAS >= 4 GiB rejected
            with mock.patch("os.path.getsize", return_value=package_rfcmp.MAX_MAS_BYTES):
                with self.assertRaises(RuntimeError) as ctx:
                    package_rfcmp.validate_mas_files_for_rfcmp([mas_a])
                self.assertIn("4.00 GB", str(ctx.exception))

            # 2. Multiple MAS files each < 4 GiB are allowed (even when combined > 4 GiB)
            two_point_one_gb = int(2.1 * 1024 * 1024 * 1024)
            with mock.patch("os.path.getsize", return_value=two_point_one_gb):
                total = package_rfcmp.validate_mas_files_for_rfcmp([mas_a, mas_b])
                self.assertEqual(total, 2 * two_point_one_gb)

            # 3. package_track must never invoke build_rfcmp_via_mas2 when an unsplittable MAS is >= 4 GiB
            stage = os.path.join(root, "big_track")
            os.makedirs(os.path.join(stage, "Assets"))
            with open(os.path.join(stage, "big_track.gdb"), "w") as f:
                f.write("TrackName = BigTrack\n")
            big_mas = os.path.join(stage, "big_track_assets.mas")
            lay_mas = os.path.join(stage, "big_track_layout.mas")
            for p in (big_mas, lay_mas):
                with open(p, "wb") as f:
                    f.write(package_rfcmp.MAS_MAGIC + b"\x00" * 16)

            real_getsize = os.path.getsize
            def fake_getsize(path):
                if os.path.abspath(path) == os.path.abspath(big_mas):
                    return package_rfcmp.MAX_MAS_BYTES + 1024
                return real_getsize(path)

            mas2_mock = mock.MagicMock()
            with mock.patch.object(package_rfcmp, "find_modmgr", return_value="ModMgr.exe"), \
                    mock.patch.object(package_rfcmp, "find_mas2", return_value="MAS2.exe"), \
                    mock.patch.object(package_rfcmp, "build_rfcmp_via_mas2", mas2_mock), \
                    mock.patch("os.path.getsize", side_effect=fake_getsize):
                with self.assertRaises(RuntimeError):
                    package_rfcmp.package_track(stage, output_rfcmp=root)
                mas2_mock.assert_not_called()

    def test_build_mas_archive_validates_returncode_and_magic(self):
        import package_rfcmp

        with tempfile.TemporaryDirectory() as root:
            src = os.path.join(root, "sample.tdf")
            with open(src, "wb") as f:
                f.write(b"TDF_DATA")
            out_mas = os.path.join(root, "out.mas")

            # Non-zero exit code with bogus file -> raises and cleans up partial file
            def fake_fail(cmd, cwd, stdout, stderr):
                with open(out_mas, "wb") as f:
                    f.write(b"NOT_A_MAS_FILE_AT_ALL")
                m = mock.MagicMock()
                m.returncode = 1
                m.stdout = b""
                m.stderr = b"ModMgr error"
                return m

            with mock.patch("subprocess.run", side_effect=fake_fail):
                with self.assertRaises(RuntimeError):
                    package_rfcmp.build_mas_archive("ModMgr.exe", out_mas, [src])
            self.assertFalse(os.path.exists(out_mas))

            # Error text helper distinguishes completion from actual errors
            self.assertFalse(package_rfcmp._is_error_text("Component packaging complete with no errors"))
            self.assertTrue(package_rfcmp._is_error_text("Error creating component package"))
            self.assertTrue(package_rfcmp._is_error_text("File is too large"))

    def test_write_dds_preserves_all_zero_alpha_for_cutout_textures(self):
        import numpy as np
        import bake_layers
        import steam_paths

        if not os.path.isfile(steam_paths.TEXCONV):
            self.skipTest("texconv.exe not installed")

        with tempfile.TemporaryDirectory() as root:
            tex_dir = os.path.join(root, "textures")
            tmp_dir = os.path.join(root, "tmp")
            os.makedirs(tex_dir)
            os.makedirs(tmp_dir)

            # Reproduces AC's marker_transparent.dds: bright magenta RGB, alpha=0 everywhere
            rgb = np.zeros((64, 64, 3), dtype=np.float32)
            rgb[:, :, 0] = 241.0 / 255.0
            rgb[:, :, 2] = 1.0
            alpha = np.zeros((64, 64), dtype=np.float32)

            src_name = bake_layers.write_dds(
                "marker_transparent", rgb, alpha, tex_dir, tmp_dir, steam_paths.TEXCONV
            )
            self.assertEqual(src_name, "marker_transparent.dds")

            # Remapping cut-out alpha with -keepcoverage must keep alpha=0 everywhere (not 255)
            out_name = bake_layers.coverage_copy(
                src_name, 128, tex_dir, tmp_dir, steam_paths.TEXCONV, rgb_scale=0.7
            )
            self.assertIsNotNone(out_name)
            dec = bake_layers.to_rgba(os.path.join(tex_dir, out_name), tmp_dir, 64, 64)
            self.assertIsNotNone(dec)
            self.assertEqual(float(dec[:, :, 3].max()), 0.0)
            dec_mip = bake_layers.to_rgba(os.path.join(tex_dir, out_name), tmp_dir, 16, 16)
            self.assertIsNotNone(dec_mip)
            self.assertEqual(float(dec_mip[:, :, 3].max()), 0.0)

    def test_multi_mas_pack_first_and_split_only_when_exceeding_limit(self):
        import package_rfcmp

        with tempfile.TemporaryDirectory() as root:
            stage = os.path.join(root, "big_track")
            gmt_dir = os.path.join(stage, "Assets", "GMTs")
            lay_dir = os.path.join(stage, "big_track")
            os.makedirs(gmt_dir)
            os.makedirs(lay_dir)
            with open(os.path.join(lay_dir, "big_track.gdb"), "w") as f:
                f.write("TrackName = BigTrack\n")

            # Create 6 tiny asset files of varying sizes (total 1200 bytes)
            asset_files = []
            for idx, sz in enumerate((300, 260, 220, 180, 140, 100)):
                p = os.path.join(gmt_dir, f"mesh_{idx}.gmt")
                with open(p, "wb") as f:
                    f.write(b"x" * sz)
                asset_files.append(p)

            calls = []

            def fake_build_mas(modmgr, out_mas, file_list, max_mas_bytes=package_rfcmp.MAX_MAS_BYTES):
                calls.append((os.path.basename(out_mas), [os.path.basename(p) for p in file_list]))
                # Simulated compressed size = 50% of uncompressed input size + 16-byte MAS magic
                total_in = sum(os.path.getsize(p) for p in file_list if os.path.isfile(p))
                payload_len = max(16, total_in // 2)
                with open(out_mas, "wb") as f:
                    f.write(package_rfcmp.MAS_MAGIC + b"\x00" * payload_len)
                return True

            # 1. Under limit (limit=1000, packed size ~616): single MAS only, no re-pack
            with mock.patch.object(package_rfcmp, "build_mas_archive", side_effect=fake_build_mas):
                res = package_rfcmp.build_or_reuse_mas_group(
                    "ModMgr.exe", stage, "big_track_assets", asset_files, max_mas_bytes=1000
                )
            self.assertEqual([os.path.basename(p) for p in res], ["big_track_assets.mas"])
            self.assertEqual([c[0] for c in calls], ["big_track_assets.mas"])
            os.remove(res[0])
            calls.clear()

            # 2. Over limit (limit=350, single packed ~616 >= 350): packs single first, then splits into parts < 350
            with mock.patch.object(package_rfcmp, "build_mas_archive", side_effect=fake_build_mas):
                res = package_rfcmp.build_or_reuse_mas_group(
                    "ModMgr.exe", stage, "big_track_assets", asset_files, max_mas_bytes=350
                )
            self.assertEqual(calls[0][0], "big_track_assets.mas")  # tried single MAS first
            self.assertFalse(os.path.exists(os.path.join(stage, "big_track_assets.mas")))
            self.assertGreaterEqual(len(res), 2)
            for idx, part in enumerate(res, 1):
                self.assertEqual(os.path.basename(part), f"big_track_assets_part{idx}.mas")
                self.assertLess(os.path.getsize(part), 350)
            # Every asset file must be packed across the parts (no file dropped or duplicated)
            packed_names = []
            for name, flist in calls[1:]:
                if name in [os.path.basename(p) for p in res]:
                    packed_names.extend(flist)
            self.assertEqual(sorted(packed_names), sorted(os.path.basename(p) for p in asset_files))

            # 3. Re-running reuses existing valid split parts without rebuilding
            calls.clear()
            with mock.patch.object(package_rfcmp, "build_mas_archive", side_effect=fake_build_mas):
                res_reused = package_rfcmp.build_or_reuse_mas_group(
                    "ModMgr.exe", stage, "big_track_assets", asset_files, max_mas_bytes=350
                )
            self.assertEqual(res_reused, res)
            self.assertEqual(calls, [])

            # 4. ModMgr failure on oversized single archive triggers split-and-repack recovery
            for p in res:
                os.remove(p)
            calls.clear()
            failed_once = {"done": False}

            def fail_first_then_succeed(modmgr, out_mas, file_list, max_mas_bytes=package_rfcmp.MAX_MAS_BYTES):
                if not failed_once["done"] and os.path.basename(out_mas) == "big_track_assets.mas":
                    failed_once["done"] = True
                    calls.append((os.path.basename(out_mas), "FAIL"))
                    raise RuntimeError("ModMgr 4GB overflow")
                return fake_build_mas(modmgr, out_mas, file_list, max_mas_bytes=max_mas_bytes)

            with mock.patch.object(package_rfcmp, "build_mas_archive", side_effect=fail_first_then_succeed):
                res_rec = package_rfcmp.build_or_reuse_mas_group(
                    "ModMgr.exe", stage, "big_track_assets", asset_files, max_mas_bytes=350
                )
            self.assertEqual(calls[0], ("big_track_assets.mas", "FAIL"))
            self.assertGreaterEqual(len(res_rec), 2)
            for p in res_rec:
                self.assertLess(os.path.getsize(p), 350)

    def test_mas2_waits_for_slow_packager_scan_without_spamming_command(self):
        import package_rfcmp

        # Default dialog-open timeouts must allow multi-minute MAS2 file scans.
        self.assertGreaterEqual(package_rfcmp.MAS2_PACKAGER_TIMEOUT, 300.0)
        self.assertGreaterEqual(package_rfcmp.MAS2_CMP_DIALOG_TIMEOUT, 60.0)

        with tempfile.TemporaryDirectory() as root:
            target_rfcmp = os.path.join(root, "track_v1.0.rfcmp")
            mas2_exe = os.path.join(root, "MAS2.exe")

            class FakeProc:
                pid = 4242
                returncode = None

                def poll(self):
                    return self.returncode

                def wait(self, timeout=None):
                    self.returncode = 0
                    return 0

                def kill(self):
                    self.returncode = -9

            clock = [0.0]
            posted = []

            def fake_monotonic():
                return clock[0]

            def fake_sleep(dt):
                # Advance simulated time quickly while polling for the slow scan.
                clock[0] += 10.0 if 1.0 <= clock[0] < 180.0 else dt

            def fake_post(hwnd, msg, wparam, lparam):
                posted.append((hwnd, msg, wparam, lparam))
                if wparam == package_rfcmp.ID_PACKAGE_BTN:
                    with open(target_rfcmp, "wb") as f:
                        f.write(package_rfcmp.PKG_MAGIC + b"\x00" * 128)
                return 1

            def fake_responsive(hwnd, timeout_ms=250):
                # Simulate MAS2 UI thread blocked scanning existing files for 180s after ID_CREATE_PACKAGE
                if hwnd == 1001 and any(wp == package_rfcmp.ID_CREATE_PACKAGE for _, _, wp, _ in posted):
                    return clock[0] >= 180.0
                return True

            def fake_enum(pid):
                wins = [(1001, "Afx:00400000:0", "MAS2", True)]
                if any(wp == package_rfcmp.ID_CREATE_PACKAGE for _, _, wp, _ in posted) and clock[0] >= 180.0:
                    wins.append((2002, "#32770", "rFactor 2 Mod Packager", True))
                if any(wp == package_rfcmp.ID_SINGLE_CMP_BTN for _, _, wp, _ in posted):
                    wins.append((3003, "#32770", "Create Single Component Package", True))
                return wins

            def fake_find_child(parent, ctrl_id):
                if parent == 2002 and ctrl_id == package_rfcmp.ID_SINGLE_CMP_BTN:
                    return 2109
                if parent == 3003 and ctrl_id == package_rfcmp.ID_PACKAGE_BTN:
                    return 3056
                if parent == 3003 and ctrl_id == package_rfcmp.ID_STATUS_STATIC:
                    return 3120
                return None

            def fake_get_text(hwnd, buf, n):
                if hwnd == 3120 and any(wp == package_rfcmp.ID_PACKAGE_BTN for _, _, wp, _ in posted):
                    buf.value = "Component packaging complete with no errors"
                    return len(buf.value)
                buf.value = ""
                return 0

            with mock.patch.object(package_rfcmp.subprocess, "Popen", return_value=FakeProc()), \
                 mock.patch.object(package_rfcmp.time, "monotonic", side_effect=fake_monotonic), \
                 mock.patch.object(package_rfcmp.time, "sleep", side_effect=fake_sleep), \
                 mock.patch.object(package_rfcmp, "_enum_pid_windows", side_effect=fake_enum), \
                 mock.patch.object(package_rfcmp, "_find_child_by_id", side_effect=fake_find_child), \
                 mock.patch.object(package_rfcmp, "_is_window_responsive", side_effect=fake_responsive), \
                 mock.patch.object(package_rfcmp.user32, "PostMessageW", side_effect=fake_post), \
                 mock.patch.object(package_rfcmp.user32, "GetWindowTextW", side_effect=fake_get_text):
                package_rfcmp._run_mas2_once(mas2_exe, target_rfcmp, total_mas_bytes=64, timeout=60)

            self.assertTrue(os.path.isfile(target_rfcmp))
            create_posts = [p for p in posted if p[2] == package_rfcmp.ID_CREATE_PACKAGE]
            self.assertEqual(
                len(create_posts),
                1,
                f"Expected ID_CREATE_PACKAGE to be posted once during 180s busy scan, got {len(create_posts)}",
            )

    def test_is_barrier_row_disables_hat_on_walls_only(self):
        import finalize_track

        wall_by_mat = {"physical": True, "mesh": "1BARRIER_01", "_meta": {"rf2_material": "wall_concrete"}}
        wall_by_name = {"physical": True, "mesh": "1WALL_rocks", "_meta": {"rf2_material": "null_mtl"}}
        guardrail = {"physical": True, "mesh": "2GUARDRAIL_01", "_meta": {"surface": "GUARDRAIL"}}
        road = {"physical": True, "mesh": "1ROAD_main", "_meta": {"rf2_material": "road_asphalt", "surface": "ROAD"}}
        grass = {"physical": True, "mesh": "1GRASS_01", "_meta": {"rf2_material": "gras_01", "surface": "GRASS"}}
        visual_wall = {"physical": False, "mesh": "wall_vis", "_meta": {"rf2_material": "wall_concrete"}}

        self.assertTrue(finalize_track.is_barrier_row(wall_by_mat))
        self.assertTrue(finalize_track.is_barrier_row(wall_by_name))
        self.assertTrue(finalize_track.is_barrier_row(guardrail))
        self.assertFalse(finalize_track.is_barrier_row(road))
        self.assertFalse(finalize_track.is_barrier_row(grass))
        self.assertFalse(finalize_track.is_barrier_row(visual_wall))

    def test_resolve_paths_uses_dist_blender_without_hardcoded_paths(self):
        import build_dist
        import steam_paths

        with tempfile.TemporaryDirectory() as tmp:
            repo_root = os.path.join(tmp, "repo")
            dist_root = os.path.join(repo_root, "dist")
            blender_dir = os.path.join(dist_root, "blender")
            scripts_dir = os.path.join(blender_dir, "blender_scripts")
            os.makedirs(scripts_dir)
            with open(os.path.join(blender_dir, "blender.exe"), "wb") as f:
                f.write(b"MZ")
            with open(os.path.join(scripts_dir, "blender_stage.py"), "w", encoding="utf-8") as f:
                f.write("# stage\n")

            # 1. Direct Python run resolves Blender from <repo>/dist/blender/
            py_res = steam_paths.resolve_paths(app_root=repo_root, frozen=False, env={})
            self.assertFalse(py_res["IS_STANDALONE"])
            self.assertEqual(py_res["BLENDER"], os.path.join(dist_root, "blender", "blender.exe"))
            self.assertEqual(py_res["WORK_ROOT"], os.path.join(repo_root, "out"))
            self.assertTrue(steam_paths.dist_ready(py_res["TOOLS_ROOT"]))

            # 2. Explicit AC2RF2_BLENDER overrides Blender during direct Python runs
            py_override = steam_paths.resolve_paths(
                app_root=repo_root, frozen=False, env={"AC2RF2_BLENDER": r"C:\Custom\blender.exe"}
            )
            self.assertEqual(py_override["BLENDER"], r"C:\Custom\blender.exe")

            # 3. Standalone (dist) run always uses dist-local Blender, ignoring env overrides
            dist_res = steam_paths.resolve_paths(
                app_root=dist_root, frozen=True, env={"AC2RF2_BLENDER": r"C:\Ignored\blender.exe"}
            )
            self.assertTrue(dist_res["IS_STANDALONE"])
            self.assertEqual(dist_res["BLENDER"], os.path.join(dist_root, "blender", "blender.exe"))
            self.assertEqual(dist_res["BLENDER_STAGE"], os.path.join(scripts_dir, "blender_stage.py"))
            self.assertEqual(dist_res["WORK_ROOT"], os.path.join(dist_root, "work"))

            # 4. build_dist.find_blender_dir falls back to existing dist/blender when building elsewhere
            with mock.patch.dict(os.environ, {}, clear=True), \
                    mock.patch.object(build_dist.shutil, "which", return_value=None):
                found = build_dist.find_blender_dir(None, fallback_dist=dist_root)
            self.assertEqual(os.path.abspath(found), os.path.abspath(blender_dir))

    def test_csp_hidden_meshes_reads_ext_config_is_renderable_zero(self):
        import convert_track

        with tempfile.TemporaryDirectory() as tmp:
            track_dir = os.path.join(tmp, "sebring_test")
            ext_dir = os.path.join(track_dir, "extension")
            os.makedirs(ext_dir)
            with open(os.path.join(ext_dir, "ext_config.ini"), "w", encoding="utf-8") as f:
                f.write(
                    "[MESH_ADJUSTMENT_...]\n"
                    "MESHES = crowd_sit0, OBJ5_SUB0\n"
                    "IS_RENDERABLE = 0\n\n"
                    "[MESH_ADJUSTMENT_...]\n"
                    "MESHES = 1ROAD14?\n"
                    "IS_VISIBLE = false\n\n"
                    "[MESH_ADJUSTMENT_...]\n"
                    "ACTIVE = 0\n"
                    "MESHES = disabled_mesh\n"
                    "IS_RENDERABLE = 0\n\n"
                    "[MESH_ADJUSTMENT_...]\n"
                    "CONDITION = NIGHT_SMOOTH\n"
                    "MESHES = night_only_mesh\n"
                    "IS_RENDERABLE = 0\n"
                )
            mesh_rx, mat_rx = convert_track.csp_hidden_meshes(track_dir, tmp)
            self.assertEqual(mat_rx, [])
            self.assertTrue(any(rx.match("crowd_sit0") for rx in mesh_rx))
            self.assertTrue(any(rx.match("obj5_sub0") for rx in mesh_rx))
            self.assertTrue(any(rx.match("1ROAD149") for rx in mesh_rx))
            self.assertFalse(any(rx.match("disabled_mesh") for rx in mesh_rx))
            self.assertFalse(any(rx.match("night_only_mesh") for rx in mesh_rx))
            self.assertFalse(any(rx.match("1ROAD100") for rx in mesh_rx))

    def test_build_dist_release_archive_packaging(self):
        import datetime
        import types
        import build_dist
        import sha256sum

        with tempfile.TemporaryDirectory() as tmp:
            rel_dir = build_dist.release_dist_dir(tmp, today=datetime.date(2026, 11, 28))
            self.assertEqual(rel_dir, os.path.join(tmp, "ac2rf2_20261128"))
            os.makedirs(rel_dir)

            def fake_7z(cmd, cwd=None):
                with open(os.path.join(cwd, cmd[2]), "wb") as fh:
                    fh.write(b"fake-7z-payload")
                return types.SimpleNamespace(returncode=0)

            with mock.patch.object(build_dist.subprocess, "run", side_effect=fake_7z):
                archive_path, checksum_path, digest = build_dist.create_release_archive(rel_dir, "7z.exe")
            self.assertEqual(archive_path, os.path.join(tmp, "ac2rf2_20261128.7z"))
            self.assertEqual(checksum_path, os.path.join(tmp, "ac2rf2_20261128.7z.sha256.txt"))
            self.assertEqual(digest, sha256sum.sha256_file(archive_path))
            with open(checksum_path, encoding="utf-8") as f:
                self.assertEqual(f.read(), "%s  ac2rf2_20261128.7z\n" % digest)

    def test_make_aiw_fallback_grid_starts(self):
        import types
        import make_aiw

        st = [((1.0, 0.0, 2.0), 0.1, "AC_START_0")]
        pt = [((3.0, 0.0, 4.0), 0.2, "AC_PIT_0"), ((5.0, 0.0, 6.0), 0.2, "AC_PIT_1")]
        hl = [((7.0, 0.0, 8.0), 0.3, "AC_HOTLAP_START_0")]
        wps = [(0.0, 0.0, float(i * 5), 6.0) for i in range(20)]

        # 1. Explicit AC_START wins when present.
        got, src = make_aiw.fallback_grid_starts(st, pits=pt, hotlaps=hl, wps=wps)
        self.assertIsNone(src)
        self.assertEqual(got, st)

        # 2. Missing AC_START falls back to AC_PIT (e.g. touge/drift tracks).
        got, src = make_aiw.fallback_grid_starts([], pits=pt, hotlaps=hl, wps=wps)
        self.assertEqual(src, "AC_PIT")
        self.assertEqual(got, pt)

        # 3. Missing AC_START and AC_PIT falls back to AC_HOTLAP_START.
        got, src = make_aiw.fallback_grid_starts([], pits=[], hotlaps=hl, wps=wps)
        self.assertEqual(src, "AC_HOTLAP_START")
        self.assertEqual(got, hl)

        # 4. Missing all markers synthesizes grid spots along waypoints.
        got, src = make_aiw.fallback_grid_starts([], pits=[], hotlaps=[], wps=wps)
        self.assertEqual(src, "waypoints")
        self.assertEqual(len(got), 8)
        self.assertEqual(got[0][0], (0.0, 0.0, 0.0))

        # 5. collect() captures AC_HOTLAP_START when hotlaps list is provided.
        ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 10.0, 2.0, 30.0, 1]
        node_pit = types.SimpleNamespace(type=1, name="AC_PIT_0", matrix=ident, parent=None, vertex_count=0)
        node_hl = types.SimpleNamespace(type=1, name="AC_HOTLAP_START_0", matrix=ident, parent=None, vertex_count=0)
        fake_kn5 = types.SimpleNamespace(walk=lambda: [node_pit, node_hl])
        collected_hl = []
        s_out, p_out, _r, _s = make_aiw.collect(fake_kn5, hotlaps=collected_hl)
        self.assertEqual(s_out, [])
        self.assertEqual(len(p_out), 1)
        self.assertEqual(len(collected_hl), 1)
        self.assertEqual(collected_hl[0][2], "AC_HOTLAP_START_0")

    def test_node_is_renderable_and_venue_dir_name_cap(self):
        import convert_track
        import finalize_track
        import kn5

        placement = kn5.Node()
        placement.name = "__placement__"
        self.assertEqual(placement.active, 1)

        root = kn5.Node()
        root.name = "root"
        root.parent = placement

        road_vis = kn5.Node()
        road_vis.name = "polySurface10_SUB0"
        road_vis.visible = 1
        road_vis.renderable = 1
        road_vis.active = 1
        road_vis.parent = root
        self.assertTrue(convert_track.node_is_renderable(road_vis))

        # Invisible AC physics meshes (1ROAD/1WALL) often use active=0 with visible=1, renderable=1.
        phys_road = kn5.Node()
        phys_road.name = "1ROAD"
        phys_road.visible = 1
        phys_road.renderable = 1
        phys_road.active = 0
        phys_road.parent = root
        self.assertFalse(convert_track.node_is_renderable(phys_road))

        # Inactive ancestor hides child meshes.
        hidden_group = kn5.Node()
        hidden_group.name = "hidden_colliders"
        hidden_group.active = 0
        hidden_group.parent = root
        child = kn5.Node()
        child.name = "1WALL"
        child.visible = 1
        child.renderable = 1
        child.active = 1
        child.parent = hidden_group
        self.assertFalse(convert_track.node_is_renderable(child))

        # AC_* marker nodes remain non-renderable.
        marker = kn5.Node()
        marker.name = "AC_PIT_0"
        marker.visible = 1
        marker.renderable = 1
        marker.active = 1
        marker.parent = root
        self.assertFalse(convert_track.node_is_renderable(marker))

        # venue_dir_name keeps short names intact and caps >32-char names deterministically.
        self.assertEqual(finalize_track.venue_dir_name("santa_monica_mtns_a_stuntRace"), "santa_monica_mtns_a_stuntRace")
        long_name = "very_long_assetto_corsa_track_folder_name_extra_layout"
        capped = finalize_track.venue_dir_name(long_name)
        self.assertLessEqual(len(capped), finalize_track.MAX_VENUE_DIR_LENGTH)
        self.assertEqual(capped, finalize_track.venue_dir_name(long_name))
        self.assertNotEqual(capped, finalize_track.venue_dir_name(long_name + "_2"))

    def test_make_aiw_select_pit_cluster_picks_single_area_and_caps_pitspots(self):
        import math
        import make_aiw

        # Two separate highway parking lots 1.5 km apart: 70 stalls + 20 stalls.
        boxes, lane = [], []
        for i in range(70):
            x = float(i * 6)
            boxes.append((x, 0.0, 0.0, 0.0))
            lane.append((x, 0.0, 7.0, 0.0))
        for i in range(20):
            x = 1500.0 + float(i * 6)
            boxes.append((x, 0.0, 500.0, 0.0))
            lane.append((x, 0.0, 507.0, 0.0))

        sel_b, sel_l, n_clusters = make_aiw.select_pit_cluster(boxes, lane)
        self.assertEqual(n_clusters, 2)
        self.assertEqual(len(sel_b), make_aiw.MAX_PIT_SPOTS)
        self.assertEqual(len(sel_l), make_aiw.MAX_PIT_SPOTS)
        # Every stall must come from the largest cluster (x < 500) with smooth steps.
        self.assertTrue(all(p[0] < 500.0 for p in sel_l))
        max_step = max(
            math.hypot(sel_l[i + 1][0] - sel_l[i][0], sel_l[i + 1][2] - sel_l[i][2])
            for i in range(len(sel_l) - 1)
        )
        self.assertLessEqual(max_step, 10.0)

        # Vertically stacked decks at the same XZ stay in separate clusters.
        deck_b = [(float(i * 6), 0.0, 0.0, 0.0) for i in range(6)] + [
            (float(i * 6), 12.0, 0.0, 0.0) for i in range(4)
        ]
        deck_l = [(float(i * 6), 0.0, 7.0, 0.0) for i in range(6)] + [
            (float(i * 6), 12.0, 7.0, 0.0) for i in range(4)
        ]
        sb, sl, nc = make_aiw.select_pit_cluster(deck_b, deck_l)
        self.assertEqual(nc, 2)
        self.assertEqual(len(sl), 6)
        self.assertTrue(all(p[1] == 0.0 for p in sl))

    def test_csp_shader_replacements_enable_tree_alpha_test_and_blend(self):
        import convert_track
        import kn5

        with tempfile.TemporaryDirectory() as root:
            ext_dir = os.path.join(root, "extension")
            os.makedirs(ext_dir)
            with open(os.path.join(ext_dir, "ext_config.ini"), "w", encoding="utf-8") as f:
                f.write(
                    "[SHADER_REPLACEMENT_...]\n"
                    "MATERIALS = ?TREE?, ?UGLY?\n"
                    "SHADER = ksTree\n"
                    "CAST_SHADOWS = 0\n\n"
                    "[SHADER_REPLACEMENT_...]\n"
                    "MATERIALS = ?TRANSPARENT?\n"
                    "BLEND_MODE = ALPHA_BLEND\n"
                    "IS_TRANSPARENT = 1\n\n"
                    "[SHADER_REPLACEMENT_...]\n"
                    "MATERIALS = ?ALPHA_?\n"
                    "BLEND_MODE = ALPHA_TEST\n"
                    "PROP_... = ksAlphaRef, 0.35\n\n"
                    "[SHADER_REPLACEMENT_...]\n"
                    "MATERIALS = NIGHT_ONLY\n"
                    "BLEND_MODE = ALPHA_BLEND\n"
                    "CONDITION = SUN_SMOOTH\n\n"
                    "[MESH_ADJUSTMENT_0]\n"
                    "MESHES = hidden_box, material:INVIS_MAT\n"
                    "IS_RENDERABLE = 0\n"
                )

            rules = convert_track.csp_shader_replacements(root, os.path.join(root, "no_ac"))
            self.assertEqual(len(rules), 3)

            def _mat(name):
                m = kn5.Material()
                m.name = name
                m.shader = "ksPerPixel"
                m.blend = 0
                m.alpha_tested = 0
                m.depth_mode = 0
                m.props = {"ksAlphaRef": 0.0}
                m.textures = {"txDiffuse": "tex.dds"}
                return m

            # 1. Tree material -> ksTree implies alpha_tested=1, ksAlphaRef=0.5, cast_shadows=False.
            m_tree = _mat("TREE_16_0_33_172")
            eff, cs, changed = convert_track.apply_csp_shader_replacements(m_tree, "T172", True, rules)
            self.assertTrue(changed)
            self.assertEqual(eff.shader, "ksTree")
            self.assertEqual(eff.alpha_tested, 1)
            self.assertEqual(eff.blend, 0)
            self.assertAlmostEqual(eff.props["ksAlphaRef"], 0.5)
            self.assertFalse(cs)
            self.assertEqual(m_tree.alpha_tested, 0)  # original not mutated

            # 2. TRANSPARENT -> blend=1.
            m_tr = _mat("TRANSPARENT_16_0_32_215")
            eff2, _, changed2 = convert_track.apply_csp_shader_replacements(m_tr, "win", True, rules)
            self.assertTrue(changed2)
            self.assertEqual(eff2.blend, 1)
            self.assertEqual(eff2.alpha_tested, 0)

            # 3. ALPHA_ -> alpha_tested=1 with explicit PROP ksAlphaRef=0.35.
            m_al = _mat("ALPHA_ROADLINE")
            eff3, _, changed3 = convert_track.apply_csp_shader_replacements(m_al, "lines", True, rules)
            self.assertTrue(changed3)
            self.assertEqual(eff3.alpha_tested, 1)
            self.assertAlmostEqual(eff3.props["ksAlphaRef"], 0.35)

            # 4. Conditional rule ignored.
            m_ni = _mat("NIGHT_ONLY")
            eff4, _, changed4 = convert_track.apply_csp_shader_replacements(m_ni, "night", True, rules)
            self.assertFalse(changed4)
            self.assertEqual(eff4.blend, 0)

            # 5. material: prefix inside [MESH_ADJUSTMENT] MESHES= is honored.
            hm_rx, hmat_rx = convert_track.csp_hidden_meshes(root, os.path.join(root, "no_ac"))
            self.assertTrue(any(r.match("hidden_box") for r in hm_rx))
            self.assertTrue(any(r.match("INVIS_MAT") for r in hmat_rx))

    def test_csp_animated_move_along_nodes_hides_staged_actors_only(self):
        import convert_track
        import kn5

        with tempfile.TemporaryDirectory() as root:
            ext_dir = os.path.join(root, "extension")
            os.makedirs(ext_dir)
            with open(os.path.join(ext_dir, "ext_config.ini"), "w", encoding="utf-8") as f:
                f.write(
                    "[ANIMATED_...]\n"
                    "NODE = KURESEN_TRAIN_0 ; lead car\n"
                    "MOVE_ALONG = INVISIBLE_LONG_TRAIN_PATH0\n"
                    "NODES_FOLLOWING = KURESEN_TRAIN_1, KURESEN_TRAIN_2\n\n"
                    "[ANIMATED_...]\n"
                    "NODE = WINDMILL_BLADES\n"
                    "SPIN = 0, 0, 1\n\n"
                    "[ANIMATED_...]\n"
                    "ACTIVE = 0\n"
                    "NODE = DISABLED_TRAIN\n"
                    "MOVE_ALONG = SOME_PATH\n"
                )

            rxs = convert_track.csp_animated_move_along_nodes(root, os.path.join(root, "no_ac"))
            self.assertEqual(len(rxs), 3)

            parent = kn5.Node()
            parent.name = "KURESEN_TRAIN_1"
            child_mesh = kn5.Node()
            child_mesh.name = "carriage_body_SUB0"
            child_mesh.parent = parent
            self.assertTrue(convert_track._node_or_ancestor_matches(child_mesh, rxs))

            lead = kn5.Node()
            lead.name = "KURESEN_TRAIN_0"
            self.assertTrue(convert_track._node_or_ancestor_matches(lead, rxs))

            # Path mesh, in-place animated nodes (no MOVE_ALONG), and disabled blocks stay visible.
            for keep_name in ("INVISIBLE_LONG_TRAIN_PATH0", "WINDMILL_BLADES", "DISABLED_TRAIN", "TOLLBOOTH_LEFT"):
                nd = kn5.Node()
                nd.name = keep_name
                self.assertFalse(convert_track._node_or_ancestor_matches(nd, rxs), keep_name)

    def test_fix_coincident_triangles_flips_backface_clone_and_drops_same_mat_dups(self):
        import numpy as np
        import convert_track
        import kn5

        def _make_node(name, verts, faces):
            nd = kn5.Node()
            nd.type = 2
            nd.name = name
            nd.active = 1
            nd.renderable = 1
            nd.verts = [tuple(v) for v in verts]
            nd.indices = [vi for f in faces for vi in f]
            nd.index_count = len(nd.indices)
            nd.uvs = [(0.0, 0.0)] * len(verts)
            nd.normals = [(0.0, 0.0, -1.0)] * len(verts)
            return nd

        # Two sign boards along +Z straight: driving direction is (0, 0, +1),
        # so oncoming-facing normals point toward (0, 0, -1).
        # Board 0 (z=10): properly flipped in clone; Board 1 (z=20): accidentally unflipped.
        v_front = [
            (0.0, 0.0, 10.0), (1.0, 0.0, 10.0), (1.0, 1.0, 10.0), (0.0, 1.0, 10.0),
            (0.0, 0.0, 20.0), (1.0, 0.0, 20.0), (1.0, 1.0, 20.0), (0.0, 1.0, 20.0),
        ]
        # cross((1,0,0), (1,1,0)) = (0,0,+1); reverse to get normal (0,0,-1) facing oncoming car
        f_front = [(0, 2, 1), (0, 3, 2), (4, 6, 5), (4, 7, 6)]
        # Clone has board 0 flipped (0,1,2),(0,2,3) -> (0,0,+1), board 1 unflipped (4,6,5),(4,7,6) -> (0,0,-1)
        f_back = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)]

        # Same-material duplicate quad at z=30 (non-physical copy over physical surface)
        v_dup = [(0.0, 0.0, 30.0), (2.0, 0.0, 30.0), (2.0, 0.0, 32.0), (0.0, 0.0, 32.0)]
        f_dup = [(0, 1, 2), (0, 2, 3)]

        # Different-material non-clone road overlay at z=40 (opp=0, not a clone -> untouched)
        v_ov = [(0.0, 0.0, 40.0), (2.0, 0.0, 40.0), (2.0, 0.0, 42.0), (0.0, 0.0, 42.0)]
        f_ov = [(0, 1, 2), (0, 2, 3)]

        nodes = [
            _make_node("obj6347", v_front, f_front),
            _make_node("obj6347.001", v_front, f_back),
            _make_node("1ROAD_MAIN", v_dup, f_dup),
            _make_node("road_dup", v_dup, f_dup),
            _make_node("VISROAD_007", v_ov, f_ov),
            _make_node("VISROAD_sector2", v_ov, f_ov),
        ]
        rows = [
            {"id": "0:0", "mesh": "obj6347", "material_key": "MAT_100", "physical": False, "render": True, "tris": 4},
            {"id": "0:1", "mesh": "obj6347.001", "material_key": "MAT_FOST", "physical": False, "render": True, "tris": 4},
            {"id": "0:2", "mesh": "1ROAD_MAIN", "material_key": "ASPHALT", "physical": True, "render": True, "tris": 2},
            {"id": "0:3", "mesh": "road_dup", "material_key": "ASPHALT", "physical": False, "render": True, "tris": 2},
            {"id": "0:4", "mesh": "VISROAD_007", "material_key": "ROAD4L", "physical": False, "render": True, "tris": 2},
            {"id": "0:5", "mesh": "VISROAD_sector2", "material_key": "ROADSECTOR2", "physical": False, "render": True, "tris": 2},
        ]
        world_tris = {
            rows[i]["id"]: convert_track.extract_world_triangles(nodes[i])
            for i in range(len(nodes))
        }
        line_pts = [(0.0, 0.0, float(z)) for z in range(0, 60, 5)]

        flipped, dropped = convert_track.fix_coincident_triangles(rows, world_tris, line_pts=line_pts)
        self.assertEqual(flipped, 2)
        self.assertEqual(dropped, 2)
        self.assertNotIn("flip_faces", rows[0])
        self.assertEqual(rows[1].get("flip_faces"), [2, 3])
        self.assertNotIn("drop_faces", rows[2])  # physical mesh untouched
        self.assertEqual(rows[3].get("drop_faces"), [0, 1])
        self.assertFalse(rows[3]["render"])  # all faces dropped -> hidden
        self.assertNotIn("flip_faces", rows[4])
        self.assertNotIn("flip_faces", rows[5])

        # apply_face_repairs lives in mesh_coarsen (bundled into dist/blender/blender_scripts)
        import mesh_coarsen
        verts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
        uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        faces = [(0, 1, 2), (0, 2, 3)]
        norms = [(0.0, 0.0, 1.0)] * 4
        ov, ou, of, on = mesh_coarsen.apply_face_repairs(
            verts, uvs, faces, norms, flip_faces=[1])
        self.assertEqual(of[0], (0, 1, 2))
        # Face 1 flipped; shared vertices 0 and 2 cloned so face 0 keeps +Z normal
        self.assertEqual(len(of), 2)
        self.assertGreater(len(ov), 4)
        for vi in of[0]:
            self.assertEqual(on[vi], (0.0, 0.0, 1.0))
        for vi in of[1]:
            self.assertEqual(on[vi], (0.0, 0.0, -1.0))
        # Verify geometric normal of flipped face 1 points -Z
        p0, p1, p2 = np.asarray(ov[of[1][0]]), np.asarray(ov[of[1][1]]), np.asarray(ov[of[1][2]])
        self.assertLess(float(np.cross(p1 - p0, p2 - p0)[2]), 0.0)

    def test_csp_shader_replacement_resources_props_and_multilayer_revert(self):
        import convert_track
        import kn5

        with tempfile.TemporaryDirectory() as root:
            track_dir = os.path.join(root, "melbourne_1998")
            ext_dir = os.path.join(track_dir, "extension")
            os.makedirs(ext_dir)
            ext_dds = os.path.join(ext_dir, "extra_mask.dds")
            with open(ext_dds, "wb") as f:
                f.write(b"DDS ")

            cfg = os.path.join(ext_dir, "ext_config.ini")
            with open(cfg, "w", encoding="utf-8") as f:
                f.write(
                    "[SHADER_REPLACEMENT_1]\n"
                    "MESHES = VISROAD?, VISPIT?, VISTARMAC?\n"
                    "SHADER = ksMultilayer_fresnel_nm\n"
                    "PROP_0 = ksAmbient, 0.25\n"
                    "PROP_1 = ksDiffuse, 0.15\n"
                    "PROP_2 = ksSpecular, 1\n"
                    "PROP_3 = ksSpecularEXP, 15\n"
                    "PROP_4 = multR, 0.4\n"
                    "PROP_5 = multB, 1\n"
                    "PROP_6 = magicMult, 1\n"
                    "PROP_7 = fresnelEXP, 2\n"
                    "PROP_8 = fresnelMaxLevel, 2\n"
                    "PROP_9 = tarmacSpecularMultiplier, 0.5\n"
                    "PROP_10 = detailNMMult, 30, 30\n"
                    "RESOURCE_0 = txMask\n"
                    "RESOURCE_TEXTURE_0 = ASPH-MASK5.DDS\n"
                    "RESOURCE_1 = txDetailR\n"
                    "RESOURCE_TEXTURE_1 = tarmac-detail3b.dds\n"
                    "RESOURCE_2 = txDetailNM\n"
                    "RESOURCE_TEXTURE_2 = tarmac-detail3_NM.dds\n"
                    "RESOURCE_3 = txDetailA\n"
                    "RESOURCE_TEXTURE_3 = nonexistent.dds\n"
                    "\n"
                    "[SHADER_REPLACEMENT_2]\n"
                    "MATERIALS = MATERIA375_1\n"
                    "SHADER = ksPerPixelAT\n"
                    "BLEND_MODE = ALPHA_TEST\n"
                    "\n"
                    "[SHADER_REPLACEMENT_3]\n"
                    "MATERIALS = EXT_ROAD\n"
                    "SHADER = ksMultilayer_fresnel_nm\n"
                    "RESOURCE_0 = txMask\n"
                    "RESOURCE_FILE_0 = extra_mask.dds\n"
                )

            rules = convert_track.csp_shader_replacements(track_dir, root)
            self.assertEqual(len(rules), 3)

            known = {
                "road.dds": "road.dds",
                "asph-mask5.dds": "asph-mask5.dds",
                "tarmac-detail3b.dds": "tarmac-detail3b.dds",
                "tarmac-detail3_nm.dds": "tarmac-detail3_NM.dds",
            }
            extra_files = {}

            def _mat(name, shader="ksPerPixel", props=None, textures=None):
                m = kn5.Material()
                m.name = name
                m.shader = shader
                m.blend = 0
                m.alpha_tested = 0
                m.depth_mode = 0
                m.props = dict(props or {})
                m.textures = dict(textures or {})
                return m

            # Plain ksPerPixel road mesh gets upgraded to ksMultilayer_fresnel_nm
            road = _mat(
                "ROAD271",
                props={"ksAmbient": 0.4, "ksDiffuse": 0.5, "ksSpecular": 0.1},
                textures={"txDiffuse": "road.dds"},
            )

            eff_road, _, changed = convert_track.apply_csp_shader_replacements(
                road, "VISROAD_001", True, rules,
                known_textures=known, extra_files=extra_files,
            )
            self.assertTrue(changed)
            self.assertEqual(eff_road.shader, "ksMultilayer_fresnel_nm")
            # Case-insensitive KN5 texture binding; missing texture skipped
            self.assertEqual(eff_road.textures["txMask"], "asph-mask5.dds")
            self.assertEqual(eff_road.textures["txDetailR"], "tarmac-detail3b.dds")
            self.assertEqual(eff_road.textures["txDetailNM"], "tarmac-detail3_NM.dds")
            self.assertNotIn("txDetailA", eff_road.textures)
            # ksAmbient / ksDiffuse preserved from KN5; specular & multilayer applied
            self.assertAlmostEqual(eff_road.props["ksAmbient"], 0.4)
            self.assertAlmostEqual(eff_road.props["ksDiffuse"], 0.5)
            self.assertAlmostEqual(eff_road.props["ksSpecular"], 1.0)
            self.assertAlmostEqual(eff_road.props["ksSpecularEXP"], 15.0)
            self.assertAlmostEqual(eff_road.props["multR"], 0.4)
            self.assertAlmostEqual(eff_road.props["fresnelMaxLevel"], 2.0)
            # Original material untouched
            self.assertEqual(road.shader, "ksPerPixel")
            self.assertEqual(road.textures, {"txDiffuse": "road.dds"})

            # Later ksPerPixelAT rule clears earlier CSP-injected multilayer slots
            pit_sign = _mat("MATERIA375_1", textures={"txDiffuse": "road.dds"})
            eff_sign, _, changed_sign = convert_track.apply_csp_shader_replacements(
                pit_sign, "VISPIT_003.001", True, rules,
                known_textures=known, extra_files=extra_files,
            )
            self.assertTrue(changed_sign)
            self.assertEqual(eff_sign.shader, "ksPerPixelAT")
            self.assertEqual(eff_sign.alpha_tested, 1)
            self.assertEqual(eff_sign.textures, {"txDiffuse": "road.dds"})

            # RESOURCE_FILE_0 resolves disk file and registers it in extra_files
            ext_mat = _mat("EXT_ROAD", textures={"txDiffuse": "road.dds"})
            eff_ext, _, changed_ext = convert_track.apply_csp_shader_replacements(
                ext_mat, "ROAD_EXT", True, rules,
                known_textures=known, extra_files=extra_files,
            )
            self.assertTrue(changed_ext)
            self.assertEqual(eff_ext.textures["txMask"], "extra_mask.dds")
            self.assertEqual(extra_files.get("extra_mask.dds"), ext_dds)

    def test_expand_under_rubber_family_unifies_sibling_road_materials(self):
        import convert_track

        road_tex = {
            "txDiffuse": "road.dds",
            "txMask": "asph-mask5.dds",
            "txDetailR": "tarmac-detail3b.dds",
            "txDetailNM": "tarmac-detail3_NM.dds",
        }
        grass_tex = {
            "txDiffuse": "grass.dds",
            "txMask": "grass-mask.dds",
            "txDetailR": "grass-detail.dds",
            "txDetailNM": "grass_NM.dds",
        }
        rows = [
            {"id": "0:0", "ac_material": "ROAD271", "material_key": "ROAD271",
             "render": True, "decal": False, "needs_blend": False,
             "track_surface": True, "upward": 1.0, "textures": road_tex},
            {"id": "0:1", "ac_material": "ROADGRD", "material_key": "ROADGRD",
             "render": True, "decal": False, "needs_blend": False,
             "track_surface": True, "upward": 1.0, "textures": road_tex},
            {"id": "0:2", "ac_material": "ROADLARG", "material_key": "ROADLARG",
             "render": True, "decal": False, "needs_blend": False,
             "track_surface": False, "upward": 1.0, "textures": road_tex},
            {"id": "0:3", "ac_material": "FAR_APRON", "material_key": "FAR_APRON",
             "render": True, "decal": False, "needs_blend": False,
             "track_surface": False, "upward": 1.0, "textures": road_tex},
            {"id": "0:4", "ac_material": "GRASS", "material_key": "GRASS",
             "render": True, "decal": False, "needs_blend": False,
             "track_surface": True, "upward": 1.0, "textures": grass_tex},
            {"id": "0:5", "ac_material": "ROAD_DECAL", "material_key": "ROAD_DECAL",
             "render": True, "decal": True, "needs_blend": False,
             "track_surface": True, "upward": 1.0, "textures": road_tex},
        ]
        line_pts = [(0.0, 0.0, float(z)) for z in range(0, 100, 5)]
        world_pts = {
            "0:0": [(0.0, 0.0, 10.0), (0.0, 0.0, 50.0)],
            "0:1": [(0.0, 0.0, 20.0)],
            "0:2": [(2.0, 0.0, 30.0)],      # short start/finish strip on lap
            "0:3": [(200.0, 0.0, 30.0)],    # far away from lap
            "0:4": [(5.0, 0.0, 30.0)],
            "0:5": [(0.0, 0.0, 30.0)],
        }
        expanded = convert_track.expand_under_rubber_family(
            rows, {"ROAD271"}, world_pts, line_pts
        )
        self.assertEqual(expanded, {"ROAD271", "ROADGRD", "ROADLARG"})

    def test_make_aiw_ac_pits_dedup_team_garages_and_parallel_vs_point_to_point(self):
        import math
        import make_aiw

        self.assertFalse(make_aiw.GARAGES_AT_GRID)

        # 1. Deduplicate identical node names / coincident markers (Targa Tas S01 pattern)
        dups = [
            ((0.0, 0.0, 0.0), 0.5, "AC_PIT_0"),
            ((0.0, 0.0, 0.0), 0.5, "AC_PIT_0"),
            ((0.1, 0.0, 0.1), 0.5, "AC_PIT_0_mesh"),
            ((0.0, 0.0, 6.0), 0.5, "AC_PIT_1"),
        ]
        deduped = make_aiw.deduplicate_markers(dups)
        self.assertEqual(len(deduped), 2)
        self.assertEqual([n for _, _, n in deduped], ["AC_PIT_0", "AC_PIT_1"])

        # 2. Team garage interleaving: zero overlaps for BOTH 2-car teams and 1-car teams
        boxes = [(0.0, 0.0, float(i * 7), 0.0) for i in range(10)]
        teams = make_aiw.assign_pit_team_garages(boxes, boxes)
        self.assertEqual(len(teams), 10)
        # First 5 teams (2-car series -> 10 cars using GarPos 0 & 1) cover all 10 unique stalls
        two_car_stalls = {g for _b, gs in teams[:5] for g in gs[:2]}
        self.assertEqual(len(two_car_stalls), 10)
        # All 10 teams (1-car series -> 10 cars using GarPos 0) cover all 10 unique stalls
        one_car_stalls = {gs[0] for _b, gs in teams}
        self.assertEqual(len(one_car_stalls), 10)

        # 3. Parallel pit lane (Melbourne-like): offsets fast lane laterally toward track
        wps = [(20.0, 0.0, float(z), 6.0) for z in range(-40, 120, 6)]

        class _RectGround:
            def __init__(self, x_min, x_max, z_min, z_max):
                self.b = (x_min, x_max, z_min, z_max)

            def on_road(self, x, z):
                return self.b[0] <= x <= self.b[1] and self.b[2] <= z <= self.b[3]

            def height(self, x, z, fallback):
                return fallback

        pits_par = [((0.0, 0.0, float(i * 7)), 0.0, "AC_PIT_%d" % i) for i in range(6)]
        pl_mel = make_aiw.pitlane_from_ac(pits_par, wps, _RectGround(-5.0, 6.0, -20.0, 60.0))
        self.assertIsNotNone(pl_mel)
        self.assertTrue(pl_mel["from_ac"])
        # Garages sit directly at AC_PIT positions (no 6m backward shift)
        self.assertEqual(pl_mel["garages"], pl_mel["boxes"])
        # Fast lane offset +4.5m toward main track (x=20) with lead-in and lead-out points
        self.assertEqual(len(pl_mel["lane"]), 8)
        self.assertAlmostEqual(pl_mel["lane"][1][0], 4.5, places=3)
        self.assertLess(pl_mel["lane"][0][2], pl_mel["boxes"][0][2])
        self.assertGreater(pl_mel["lane"][-1][2], pl_mel["boxes"][-1][2])

        # 4. Narrow point-to-point road (Targa Tas S01-like): stays on-road at 0m lateral offset
        wps_p2p = [(0.0, 0.0, float(z), 4.0) for z in range(-10, 200, 6)]
        pl_p2p = make_aiw.pitlane_from_ac(pits_par, wps_p2p, _RectGround(-2.0, 2.0, -20.0, 200.0))
        self.assertIsNotNone(pl_p2p)
        self.assertEqual(pl_p2p["garages"], pl_p2p["boxes"])
        self.assertAlmostEqual(pl_p2p["lane"][1][0], 0.0, places=3)

        # 5. Angled/perpendicular garages: projects pit lane forward along stall heading (+X)
        pits_ang = [((0.0, 0.0, float(i * 7)), math.pi / 2.0, "AC_PIT_%d" % i) for i in range(6)]
        pl_ang = make_aiw.pitlane_from_ac(pits_ang, wps, _RectGround(-2.0, 12.0, -20.0, 60.0))
        self.assertIsNotNone(pl_ang)
        self.assertAlmostEqual(pl_ang["lane"][1][0], 7.0, places=3)
        self.assertEqual(pl_ang["garages"], pl_ang["boxes"])

    def test_timing_gates_are_vertical_double_sided_and_cover_track_and_pitlane(self):
        import json
        import make_aiw
        import verify_install

        with tempfile.TemporaryDirectory() as root:
            # 1. make_aiw.write_sector_polys emits vertical double-sided planes in rF2 space
            wps = [(100.0, 1.0, float(i * 10), 6.0) for i in range(9)]
            pl = {"lane": [(76.0, 1.0, float(i * 10), 0.0) for i in range(3)]}  # pit lane 24m to -X
            sec_path = os.path.join(root, "sectors.json")
            make_aiw.write_sector_polys(wps, sec_path, pl=pl)
            with open(sec_path, encoding="utf-8") as fh:
                specs = {s["name"]: s for s in json.load(fh)}
            self.assertEqual(set(specs), {"xfinish", "xsector1", "xsector2"})
            xf = specs["xfinish"]
            self.assertEqual(len(xf["verts"]), 8)
            self.assertEqual(len(xf["faces"]), 4)
            xs = [v[0] for v in xf["verts"]]
            ys = [v[1] for v in xf["verts"]]
            # Spans vertically from y-3 to y+15 and covers both main straight (x=100) and pit lane (x=76)
            self.assertAlmostEqual(min(ys), -2.0, places=3)
            self.assertAlmostEqual(max(ys), 16.0, places=3)
            self.assertLessEqual(min(xs), 70.0)
            self.assertGreaterEqual(max(xs), 120.0)

            # 2. verify_install.check_timing_gates validates rF2 v2.52 GMT bboxes against AIW
            aiw_lines = ["[Waypoint]"]
            for i, (wx, wy, wz, _) in enumerate(wps):
                sec = min(2, i // 3)
                aiw_lines.extend([
                    "wp_pos=(%.4f,%.4f,%.4f)" % (wx, wy, wz),
                    "wp_perp=(-1.0000,0.0000,0.0000)",
                    "wp_width=(6.000,6.000,4.000,4.000)",
                    "wp_score=(%d,%.3f)" % (sec, i * 10.0),
                    "wp_branchID=(0)",
                ])
            aiw_path = os.path.join(root, "track.AIW")
            with open(aiw_path, "w", encoding="utf-8") as f:
                f.write("\n".join(aiw_lines) + "\n")

            def _write_fake_rf2_gmt(path, bmin, bmax):
                buf = bytearray(0x1E4)
                struct.pack_into("<3f", buf, 0x0C8, *bmin)
                struct.pack_into("<3f", buf, 0x0D4, *bmax)
                buf[0x1BC:0x1CC] = verify_install.RF2_GMT_HEADER_SIG
                with open(path, "wb") as fh:
                    fh.write(buf)

            gmts_dir = os.path.join(root, "GMTs")
            os.makedirs(gmts_dir)
            for name, spec in specs.items():
                vs = spec["verts"]
                bmin = (min(v[0] for v in vs), min(v[1] for v in vs), min(v[2] for v in vs))
                bmax = (max(v[0] for v in vs), max(v[1] for v in vs), max(v[2] for v in vs))
                _write_fake_rf2_gmt(os.path.join(gmts_dir, name + ".gmt"), bmin, bmax)
            self.assertEqual(verify_install.check_timing_gates(gmts_dir, aiw_path), [])

            # Double-mirrored X (-100 instead of +100) and flat (dy=0) gates are flagged
            _write_fake_rf2_gmt(
                os.path.join(gmts_dir, "xfinish.gmt"), (-120.0, -2.0, 0.0), (-80.0, 16.0, 0.0)
            )
            _write_fake_rf2_gmt(
                os.path.join(gmts_dir, "xsector1.gmt"), (80.0, 1.03, 29.0), (120.0, 1.03, 31.0)
            )
            bad = verify_install.check_timing_gates(gmts_dir, aiw_path)
            self.assertEqual(len(bad), 2)
            self.assertTrue(any("xfinish off-track" in b for b in bad))
            self.assertTrue(any("xsector1 flat" in b for b in bad))

    def test_csp_material_pbr_inline_resource_and_extension_stubs(self):
        import bake_layers
        import convert_track
        import kn5

        with tempfile.TemporaryDirectory() as root:
            track_dir = os.path.join(root, "scotkart")
            ext_dir = os.path.join(track_dir, "extension")
            tex_override_dir = os.path.join(track_dir, "texture")
            os.makedirs(ext_dir)
            os.makedirs(tex_override_dir)

            for fn in (
                "scotkart_2_diff.dds",
                "scotkart_2_nm.dds",
                "scotkart_2_pbr_spec.dds",
                "bim_roof_diff.dds",
                "bim_roof_nm.dds",
                "scotkart_0_diff.dds",
                "other_stub.dds",
                "real_embedded.dds",
            ):
                with open(os.path.join(ext_dir, fn), "wb") as f:
                    f.write(b"DDS " + b"X" * 2048)

            with open(os.path.join(tex_override_dir, "from_texture_dir.dds"), "wb") as f:
                f.write(b"DDS " + b"T" * 4096)

            cfg = os.path.join(ext_dir, "ext_config.ini")
            with open(cfg, "w", encoding="utf-8") as f:
                f.write(
                    "[Material_PBR]\n"
                    "Materials = MAT_TRACK_2\n"
                    "TextureAlbedo = scotkart_2_diff.dds\n"
                    "TextureNormal = scotkart_2_nm.dds\n"
                    "TextureSpecular = scotkart_2_pbr_spec.dds\n"
                    "\n"
                    "[Material_PBR]\n"
                    "Materials = MAT_BIM_ROOF\n"
                    "TextureAlbedo = bim_roof_diff.dds\n"
                    "TextureNormal = bim_roof_nm.dds\n"
                    "\n"
                    "[SHADER_REPLACEMENT_SKYLIGHT_0]\n"
                    "ACTIVE = 1\n"
                    "MATERIALS = MAT_SKYLIGHT_0\n"
                    "CAST_SHADOWS = 0\n"
                    "RESOURCE_0 = txDiffuse, scotkart_0_diff.dds\n"
                    "RESOURCE_1 = txMaps, embedded_maps.dds\n"
                )

            rules = convert_track.csp_shader_replacements(track_dir, root)
            self.assertEqual(len(rules), 3)

            known = {
                "scotkart_2_diff.dds": "scotkart_2_diff.dds",
                "scotkart_2_nm.dds": "scotkart_2_nm.dds",
                "scotkart_0_diff.dds": "scotkart_0_diff.dds",
                "bim_roof_diff.dds": "bim_roof_diff.dds",
                "embedded_maps.dds": "embedded_maps.dds",
            }
            embedded_sizes = {
                "scotkart_2_diff.dds": 136,
                "scotkart_2_nm.dds": 136,
                "scotkart_0_diff.dds": 136,
                "bim_roof_diff.dds": 2048,
                "embedded_maps.dds": 1024,
            }
            extra_files = {}

            def _mat(name, shader="ksPerPixelMultiMap_NMDetail", textures=None, props=None):
                m = kn5.Material()
                m.name = name
                m.shader = shader
                m.blend = 0
                m.alpha_tested = 0
                m.depth_mode = 0
                m.props = dict(props or {"useDetail": 1.0})
                m.textures = dict(textures or {})
                return m

            track_mat = _mat(
                "MAT_TRACK_2",
                textures={
                    "txDiffuse": "scotkart_2_diff.dds",
                    "txNormal": "scotkart_2_nm.dds",
                    "txMaps": "scotkart_2_maps.dds",
                    "txDetail": "detail_kart_surface.dds",
                },
            )
            eff_track, _, changed = convert_track.apply_csp_shader_replacements(
                track_mat, "VIS_WOOD_001", True, rules,
                known_textures=known, extra_files=extra_files,
                embedded_sizes=embedded_sizes,
            )
            self.assertTrue(changed)
            self.assertEqual(eff_track.shader, "fuPBR")
            self.assertEqual(eff_track.textures["txDiffuse"], "scotkart_2_diff.dds")
            self.assertEqual(eff_track.textures["txNormal"], "scotkart_2_nm.dds")
            self.assertEqual(eff_track.textures["txMaps"], "scotkart_2_pbr_spec.dds")
            self.assertFalse(bake_layers.wants_bake({
                "shader": eff_track.shader,
                "props": eff_track.props,
                "textures": eff_track.textures,
            }))
            self.assertEqual(
                extra_files["scotkart_2_diff.dds"],
                os.path.join(ext_dir, "scotkart_2_diff.dds"),
            )
            self.assertNotIn("csp_scotkart_2_diff.dds", extra_files)

            roof_mat = _mat(
                "MAT_BIM_ROOF",
                shader="ksPerPixel",
                textures={"txDiffuse": "bim_roof_diff.dds"},
                props={},
            )
            eff_roof, _, changed = convert_track.apply_csp_shader_replacements(
                roof_mat, "VIS_BIM_ROOF", True, rules,
                known_textures=known, extra_files=extra_files,
                embedded_sizes=embedded_sizes,
            )
            self.assertTrue(changed)
            self.assertEqual(eff_roof.shader, "fuPBR")
            self.assertEqual(eff_roof.textures["txDiffuse"], "csp_bim_roof_diff.dds")
            self.assertEqual(eff_roof.textures["txNormal"], "bim_roof_nm.dds")
            self.assertIn("bim_roof_nm.dds", extra_files)

            sky_mat = _mat(
                "MAT_SKYLIGHT_0",
                shader="ksPerPixel",
                textures={"txDiffuse": "old.dds"},
                props={},
            )
            eff_sky, eff_cs, changed = convert_track.apply_csp_shader_replacements(
                sky_mat, "VIS_SKY", True, rules,
                known_textures=known, extra_files=extra_files,
                embedded_sizes=embedded_sizes,
            )
            self.assertTrue(changed)
            self.assertFalse(eff_cs)
            self.assertEqual(eff_sky.textures["txDiffuse"], "scotkart_0_diff.dds")
            self.assertEqual(eff_sky.textures["txMaps"], "embedded_maps.dds")
            self.assertEqual(
                extra_files["scotkart_0_diff.dds"],
                os.path.join(ext_dir, "scotkart_0_diff.dds"),
            )

            tex_dir = os.path.join(root, "out_textures")
            os.makedirs(tex_dir)
            with open(os.path.join(tex_dir, "other_stub.dds"), "wb") as f:
                f.write(b"DDS " + b"0" * 132)
            with open(os.path.join(tex_dir, "real_embedded.dds"), "wb") as f:
                f.write(b"DDS " + b"R" * 1024)
            with open(os.path.join(tex_dir, "from_texture_dir.dds"), "wb") as f:
                f.write(b"DDS " + b"R" * 1024)

            names = {
                "other_stub.dds": "other_stub.dds",
                "real_embedded.dds": "real_embedded.dds",
                "from_texture_dir.dds": "from_texture_dir.dds",
            }
            replaced = convert_track.loose_textures(track_dir, tex_dir, names)
            self.assertEqual(replaced, 2)
            self.assertGreater(os.path.getsize(os.path.join(tex_dir, "other_stub.dds")), 2000)
            self.assertEqual(os.path.getsize(os.path.join(tex_dir, "real_embedded.dds")), 1028)
            self.assertGreater(os.path.getsize(os.path.join(tex_dir, "from_texture_dir.dds")), 4000)

    def test_narrow_track_aiw_detection_centering_and_config(self):
        import math
        import make_aiw
        import steam_paths

        # 1. Config parsing & validation for aiw_narrow_mode
        with tempfile.TemporaryDirectory() as root:
            cfg_def = steam_paths.load_config(base_dir=root)
            self.assertEqual(cfg_def["aiw_narrow_mode"], "auto")
            self.assertEqual(cfg_def["aiw_narrow_mode_source"], "default")

            ini_path = os.path.join(root, steam_paths.INI_NAME)
            with open(ini_path, "w", encoding="utf-8") as f:
                f.write("[track]\naiw_narrow_mode=on\n")
            cfg_on = steam_paths.load_config(base_dir=root)
            self.assertEqual(cfg_on["aiw_narrow_mode"], "on")
            self.assertEqual(cfg_on["aiw_narrow_mode_source"], "ini")

            with open(ini_path, "w", encoding="utf-8") as f:
                f.write("[track]\naiw_narrow_mode=bogus\n")
            with self.assertRaises(ValueError):
                steam_paths.load_config(base_dir=root)

        class _RingProbe:
            def __init__(self, r_mid, half_w):
                self.r_mid = r_mid
                self.half_w = half_w

            def nearest(self, x, y, z, max_dy=2.5):
                r = math.hypot(x, z)
                return 0.0 if abs(r - self.r_mid) <= self.half_w else None

            def below(self, x, y, z, reach=1.5):
                return self.nearest(x, y, z, max_dy=reach)

        # 2. Wide circuit (R=40m, width=12m) -> NOT narrow
        wide_pts = [
            (40.0 * math.cos(2 * math.pi * i / 80), 0.0, 40.0 * math.sin(2 * math.pi * i / 80))
            for i in range(80)
        ]
        wide_info = make_aiw.analyze_track_narrowness(wide_pts, _RingProbe(40.0, 6.0))
        self.assertFalse(wide_info["is_narrow"])
        self.assertGreater(wide_info["med_width"], 10.0)

        # 3. Narrow tight kart stadium (R=6m hairpins + 30m straights, width=5m)
        class _StadiumProbe:
            def __init__(self, half_straight, r_turn, half_w):
                self.hs = half_straight
                self.r = r_turn
                self.hw = half_w

            def _dist(self, x, z):
                cx = max(-self.hs, min(self.hs, x))
                return abs(math.hypot(x - cx, z) - self.r)

            def nearest(self, x, y, z, max_dy=2.5):
                return 0.0 if self._dist(x, z) <= self.hw else None

            def below(self, x, y, z, reach=1.5):
                return self.nearest(x, y, z, max_dy=reach)

        class _StadiumWall:
            def __init__(self, probe):
                self.probe = probe

            def raycast(self, x, y, z, dx, dz, max_dist=22.0):
                d = 0.0
                while d <= max_dist:
                    if self.probe.nearest(x + dx * d, y, z + dz * d) is None:
                        return max(0.0, d - 0.1)
                    d += 0.1
                return max_dist

        hs, rt = 15.0, 6.0
        narrow_pts = []
        for k in range(15):
            narrow_pts.append((-hs + 2.0 * hs * k / 15.0, 0.0, rt))
        for k in range(20):
            ang = math.pi * 0.5 - math.pi * k / 20.0
            narrow_pts.append((hs + rt * math.cos(ang), 0.0, rt * math.sin(ang)))
        for k in range(15):
            narrow_pts.append((hs - 2.0 * hs * k / 15.0, 0.0, -rt))
        for k in range(20):
            ang = -math.pi * 0.5 - math.pi * k / 20.0
            narrow_pts.append((-hs + rt * math.cos(ang), 0.0, rt * math.sin(ang)))

        narrow_probe = _StadiumProbe(hs, rt, 2.5)
        narrow_wall = _StadiumWall(narrow_probe)
        narrow_info = make_aiw.analyze_track_narrowness(narrow_pts, narrow_probe)
        self.assertTrue(narrow_info["is_narrow"])
        self.assertLess(narrow_info["med_width"], 6.0)
        self.assertLessEqual(narrow_info["spacing"], 2.5)

        wps_std, meta_std, _, _ = make_aiw.build_track_waypoints(
            narrow_pts, narrow_probe, narrow_probe, narrow_wall,
            spacing=make_aiw.SPACING, narrow=False,
        )
        wps_nar, meta_nar, _, _ = make_aiw.build_track_waypoints(
            narrow_pts, narrow_probe, narrow_probe, narrow_wall,
            spacing=narrow_info["spacing"], narrow=True,
        )
        self.assertGreater(len(wps_nar), len(wps_std))
        max_lat_std = max(abs(m["dry_lat"]) for m in meta_std)
        max_lat_nar = max(abs(m["dry_lat"]) for m in meta_nar)
        self.assertLessEqual(max_lat_nar, max_lat_std + 0.05)
        self.assertLess(max_lat_nar, 0.55)
        self.assertTrue(all(abs(m["test_speed"] - 25.0) < 1e-6 for m in meta_std))
        self.assertLess(min(m["test_speed"] for m in meta_nar), 15.0)

        # 4. Narrow start_grid_path_offsets keeps LEFT/RIGHT paths tighter than +-1.45m
        starts = [((0.0, 0.0, rt), 0.0, "AC_START_0")]
        offs, _ = make_aiw.start_grid_path_offsets(
            wps_nar, starts, wp_meta=meta_nar, narrow=True, lane_spacing=1.8,
        )
        self.assertLessEqual(max(abs(l) for _f, l, _r in offs), 1.45)
        self.assertLessEqual(max(abs(r) for _f, _l, r in offs), 1.45)

    def test_multilevel_pit_lane_ai(self):
        import make_aiw

        class _FlatGround:
            def on_road(self, x, z):
                return True

            def height(self, x, z, ref=0.0):
                return ref

        # Two-level main track:
        #   wp 0..19: ground floor (y=0.0) running +Z at x=0 (z=0..57)
        #   wp 20..39: upper deck (y=3.0) running -Z right above the pit area at x=12 (z=57..0)
        wps = []
        for i in range(20):
            wps.append((0.0, 0.0, float(i * 3), 2.5))
        for i in range(20):
            wps.append((12.0, 3.0, float((19 - i) * 3), 2.5))

        pits = [((10.0, 0.0, float(15 + i * 5)), 0.0, "AC_PIT_%d" % i) for i in range(5)]
        pit_ai_pts = [
            (0.2, 0.0, 0.0),
            (0.5, 0.0, 3.0),
            (5.0, 0.0, 6.0),
            (10.0, 0.0, 10.0),
            (10.0, 0.0, 20.0),
            (10.0, 0.0, 30.0),
            (10.0, 0.0, 40.0),
            (10.0, 0.0, 48.0),
            (5.0, 0.0, 54.0),
            (0.4, 0.0, 57.0),
        ]

        pl = make_aiw.pitlane_from_ac(pits, wps, _FlatGround(), pit_ai_pts=pit_ai_pts)
        self.assertIsNotNone(pl)
        self.assertTrue(pl.get("from_pit_ai"))
        self.assertLess(pl["entry"], 20)
        self.assertLess(pl["exit"], 20)
        self.assertLess(pl["boxes"][0][2], pl["boxes"][-1][2])

        pl_fb = make_aiw.pitlane_from_ac(pits, wps, _FlatGround(), pit_ai_pts=None)
        self.assertIsNotNone(pl_fb)
        self.assertLess(pl_fb["entry"], 20)
        self.assertLess(pl_fb["exit"], 20)
        self.assertLess(pl_fb["boxes"][0][2], pl_fb["boxes"][-1][2])

    def test_non_ascii_gmt_names_are_sanitized_for_blender_and_finalize(self):
        import json
        import shutil
        import finalize_track

        bs_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "blender_stage.py",
        )
        with open(bs_path, encoding="utf-8") as f:
            src = f.read()
        ns = {}
        start = src.index("def sanitize(")
        end = src.index("\n\n", start)
        exec(src[start:end], ns)
        self.assertEqual(ns["sanitize"]("mini_poste_señal"), "mini_poste_se_al")
        self.assertEqual(ns["sanitize"]("mini_poste_se\uffc3\uffb1al"), "mini_poste_se__al")
        self.assertTrue(ns["sanitize"]("señales_de_curva").isascii())

        with tempfile.TemporaryDirectory() as root:
            venue = "españa_test"
            out_dir = os.path.join(root, venue)
            gmt_dir = os.path.join(out_dir, "gmt")
            os.makedirs(gmt_dir)

            bad_gmt = "mini_poste_se\uffc3\uffb1al.gmt"
            collide_gmt = "mini_poste_se__al.gmt"
            rows = []
            for fn, timing in (
                ("xfinish.gmt", True),
                ("xsector1.gmt", True),
                ("xsector2.gmt", True),
                (collide_gmt, False),
                (bad_gmt, False),
            ):
                with open(os.path.join(gmt_dir, fn), "wb") as f:
                    f.write(b"GMT_DUMMY")
                rows.append({
                    "gmt": fn, "mesh": os.path.splitext(fn)[0],
                    "physical": timing, "timing": timing,
                    "blend": False, "radius": 1.0,
                })
            with open(os.path.join(gmt_dir, "exported.json"), "w", encoding="utf-8") as f:
                json.dump(rows, f)

            def fake_dedup(src_p, dst_p, mesh_coarsening=0.0):
                shutil.copy2(src_p, dst_p)
                return 0, 0, 0, 0

            with mock.patch.object(sys, "argv", ["finalize_track.py", out_dir, "--road-smoothness", "0"]), \
                    mock.patch("gmt_dedup.dedup_file", side_effect=fake_dedup):
                finalize_track.main()

            vdir = finalize_track.venue_dir_name(venue)
            self.assertTrue(vdir.isascii())
            staged_gmts = os.listdir(os.path.join(out_dir, "rf2", vdir, "Assets", "GMTs"))
            self.assertTrue(all(n.isascii() for n in staged_gmts))
            self.assertIn("mini_poste_se__al.gmt", staged_gmts)
            self.assertIn("mini_poste_se__al_2.gmt", staged_gmts)
            scn_path = os.path.join(out_dir, "rf2", vdir, vdir, vdir + ".scn")
            with open(scn_path, encoding="utf-8") as f:
                scn = f.read()
            self.assertIn("MeshFile=mini_poste_se__al_2.gmt", scn)
            self.assertNotIn("\uffc3", scn)

    def test_backwards_grid_and_wall_aware_pit_bay(self):
        import math
        import make_aiw

        wps = []
        for i in range(20):
            wps.append((10.0 - i * 1.5, 0.0, 14.0, 2.0))
        for i in range(20):
            wps.append((-18.5 + i * 1.5, 0.0, -14.0, 2.0))

        backwards = [((8.0 - i * 2.0, 0.0, 14.0), -math.pi / 2.0, "AC_START_%d" % i) for i in range(6)]
        fixed = make_aiw.normalize_start_grid_order(backwards, wps)
        self.assertLess(fixed[0][0][0], fixed[-1][0][0])
        self.assertEqual(make_aiw.normalize_start_grid_order(fixed, wps), fixed)

        class _BayGround:
            def on_road(self, x, z):
                return (-20.0 <= x <= 12.0 and 12.0 <= z <= 15.8) or (-11.0 <= x <= 9.0 and 16.0 <= z <= 23.8)
            def height(self, x, z, ref=0.0):
                return ref

        class _BayWall:
            def raycast(self, x, y, z, dx, dz, max_dist=20.0):
                d = 0.0
                while d <= max_dist:
                    px, pz = x + dx * d, z + dz * d
                    if 15.8 <= pz <= 16.0 and not (-10.5 <= px <= -7.5):
                        return max(0.0, d)
                    if pz >= 24.0 or (pz > 16.0 and (px <= -11.5 or px >= 10.0)):
                        return max(0.0, d)
                    d += 0.25
                return max_dist

        on_track_pits = [((8.0 - i * 2.0, 0.0, 14.0), -math.pi / 2.0, "AC_PIT_%d" % i) for i in range(6)]
        pl = make_aiw.pitlane_from_ac(
            on_track_pits, wps, _BayGround(), wall_probe=_BayWall(), is_open=False,
        )
        self.assertIsNotNone(pl)
        self.assertTrue(pl.get("from_bay"))
        for bx, _by, bz, _byaw in pl["boxes"]:
            self.assertGreaterEqual(bz, 17.5)
            self.assertLessEqual(bz, 23.0)
        self.assertNotIn(pl["entry"], (0, 1))

    def test_road_spec_map_preserves_uniform_nonzero_alpha_on_specular_roads(self):
        import numpy as np
        import bake_layers

        with tempfile.TemporaryDirectory() as root:
            tex_dir = os.path.join(root, "textures")
            tmp_dir = os.path.join(root, "tmp")
            os.makedirs(tex_dir)
            os.makedirs(tmp_dir)
            # Dummy 16x16 DDS header so dds_size() returns (16, 16)
            for fn in ("road_uniform1.dds", "road_uniform0.dds", "road_varied.dds"):
                hdr = bytearray(128)
                hdr[0:4] = b"DDS "
                struct.pack_into("<II", hdr, 12, 16, 16)
                with open(os.path.join(tex_dir, fn), "wb") as f:
                    f.write(hdr)

            written = {}

            def fake_write_dds(stem, rgb, alpha, out_dir, tmp, texconv, keep_coverage=None):
                written[stem] = (rgb.shape, float(rgb.mean()))
                return stem + ".dds"

            def fake_to_rgba(path, tmp, w, h):
                base = os.path.basename(path)
                img = np.full((h, w, 4), 0.5, dtype=np.float32)
                if base == "road_uniform1.dds":
                    img[:, :, 3] = 1.0
                elif base == "road_uniform0.dds":
                    img[:, :, 3] = 0.0
                else:
                    img[:, :, 3] = 1.0
                    img[0, :, 3] = 0.0
                return img

            files = {
                "road_uniform1.dds": "road_uniform1.dds",
                "road_uniform0.dds": "road_uniform0.dds",
                "road_varied.dds": "road_varied.dds",
            }
            with mock.patch.object(bake_layers, "to_rgba", side_effect=fake_to_rgba), \
                    mock.patch.object(bake_layers, "write_dds", side_effect=fake_write_dds):
                # 1. Uniform alpha=1.0 with ksSpecular=1.0 (e.g. Melbourne ROADLARG/ROADPITEXIT) -> emits 4x4 white spec map
                m_spec = {
                    "rf2_material": "ROADLARG",
                    "textures": {"txDiffuse": "road_uniform1.dds"},
                    "props": {"ksSpecular": 1.0},
                }
                got = bake_layers.road_spec_map(m_spec, tex_dir, tmp_dir, files, "texconv.exe")
                self.assertEqual(got, "ROADLARG_spec.dds")
                self.assertEqual(written["ROADLARG_spec"][0], (4, 4, 3))
                self.assertAlmostEqual(written["ROADLARG_spec"][1], 1.0, places=3)

                # 2. Uniform alpha=1.0 with low ksSpecular=0.02 -> returns None unless allow_uniform=True
                m_matte = {
                    "rf2_material": "ROAD_MATTE",
                    "textures": {"txDiffuse": "road_uniform1.dds"},
                    "props": {"ksSpecular": 0.02},
                }
                self.assertIsNone(bake_layers.road_spec_map(m_matte, tex_dir, tmp_dir, files, "texconv.exe"))
                got_sib = bake_layers.road_spec_map(
                    m_matte, tex_dir, tmp_dir, files, "texconv.exe", allow_uniform=True,
                )
                self.assertEqual(got_sib, "ROAD_MATTE_spec.dds")

                # 3. Uniform alpha=0.0 -> returns None even with ksSpecular=1.0 / allow_uniform=True
                m_zero = {
                    "rf2_material": "ROAD_ZERO",
                    "textures": {"txDiffuse": "road_uniform0.dds"},
                    "props": {"ksSpecular": 1.0},
                }
                self.assertIsNone(
                    bake_layers.road_spec_map(m_zero, tex_dir, tmp_dir, files, "texconv.exe", allow_uniform=True)
                )

                # 4. Varying alpha -> writes full-size specular map as before
                m_var = {
                    "rf2_material": "ROAD271",
                    "textures": {"txDiffuse": "road_varied.dds"},
                    "props": {"ksSpecular": 1.0},
                }
                got_var = bake_layers.road_spec_map(m_var, tex_dir, tmp_dir, files, "texconv.exe")
                self.assertEqual(got_var, "ROAD271_spec.dds")
                self.assertEqual(written["ROAD271_spec"][0], (16, 16, 3))

    def test_wall_clamped_road_edge_keeps_indoor_lanes_separate(self):
        import math
        import make_aiw

        class _IndoorFloor:
            def nearest(self, x, y, z, max_dy=1.5):
                return 0.0 if (-25.0 <= x <= 25.0 and -15.0 <= z <= 15.0) else None

            def below(self, x, y, z, reach=1.5):
                return self.nearest(x, y, z, max_dy=reach)

        class _IndoorWalls:
            def raycast(self, ox, oy, oz, dx, dz, max_dist=20.0, **kw):
                best = float(max_dist)
                for wz, xlo, xhi in ((-6.0, -20.0, 20.0), (6.0, -20.0, 20.0), (0.0, -14.0, 14.0)):
                    if abs(dz) > 1e-8:
                        t = (wz - oz) / dz
                        if 0.05 < t < best:
                            hx = ox + dx * t
                            if xlo <= hx <= xhi:
                                best = t
                for wx in (-20.0, 20.0):
                    if abs(dx) > 1e-8:
                        t = (wx - ox) / dx
                        if 0.05 < t < best:
                            hz = oz + dz * t
                            if -6.0 <= hz <= 6.0:
                                best = t
                return best

        guide = []
        for i in range(15):
            guide.append((-14.0 + i * 2.0, 0.0, -3.0))
        for k in range(1, 8):
            a = -math.pi / 2.0 + math.pi * k / 8.0
            guide.append((14.0 + 3.0 * math.cos(a), 0.0, 3.0 * math.sin(a)))
        for i in range(15):
            guide.append((14.0 - i * 2.0, 0.0, 3.0))
        for k in range(1, 8):
            a = math.pi / 2.0 + math.pi * k / 8.0
            guide.append((-14.0 + 3.0 * math.cos(a), 0.0, 3.0 * math.sin(a)))

        floor = _IndoorFloor()
        walls = _IndoorWalls()

        ni = make_aiw.analyze_track_narrowness(guide, floor, wall_probe=walls)
        self.assertTrue(ni["is_narrow"])
        self.assertLess(ni["med_width"], 7.5)
        self.assertGreater(ni["med_width"], 5.0)

        wps, wp_meta, length, is_open = make_aiw.build_track_waypoints(
            guide, floor, floor, walls, spacing=ni["spacing"], narrow=True,
        )
        self.assertFalse(is_open)
        self.assertGreater(length, 65.0)
        for i in range(len(wps)):
            a = wps[i]
            b = wps[(i + 1) % len(wps)]
            self.assertFalse(make_aiw._wall_crosses_move(walls, a[0], a[1], a[2], b[0], b[2], min_clear=0.0))
            if -10.0 <= a[0] <= 10.0:
                self.assertGreater(abs(a[2]), 1.8)

    def test_webp_and_tiff_textures_map_to_dds_and_detect_magic(self):
        import convert_track
        import fix_textures

        mapped = convert_track.texture_filenames([
            "dor.webp",
            "Daek-155_70R12C-104_101N-MS-2.w1220.h1220.fill.webp",
            "sign.tif",
            "wall.TIFF",
        ])
        self.assertEqual(mapped["dor.webp"], "dor.dds")
        self.assertTrue(
            mapped["Daek-155_70R12C-104_101N-MS-2.w1220.h1220.fill.webp"].endswith(".dds")
        )
        self.assertEqual(mapped["sign.tif"], "sign.dds")
        self.assertEqual(mapped["wall.TIFF"], "wall.dds")

        with tempfile.TemporaryDirectory() as td:
            webp_p = os.path.join(td, "dor.dds")
            with open(webp_p, "wb") as f:
                f.write(b"RIFF\x24\x00\x00\x00WEBPVP8 \x00\x00\x00\x00")
            self.assertEqual(fix_textures.image_kind(webp_p), ".webp")

            tif_le = os.path.join(td, "sign.dds")
            with open(tif_le, "wb") as f:
                f.write(b"II*\x00\x08\x00\x00\x00\x00\x00\x00\x00")
            self.assertEqual(fix_textures.image_kind(tif_le), ".tif")

            tif_be = os.path.join(td, "wall.dds")
            with open(tif_be, "wb") as f:
                f.write(b"MM\x00*\x00\x00\x00\x08\x00\x00\x00\x00")
            self.assertEqual(fix_textures.image_kind(tif_be), ".tif")

            wav_p = os.path.join(td, "sound.dds")
            with open(wav_p, "wb") as f:
                f.write(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            self.assertIsNone(fix_textures.image_kind(wav_p))

    def test_make_cam_and_read_ini_ignore_stray_divider_lines(self):
        import convert_track
        import make_cam

        with tempfile.TemporaryDirectory() as td:
            cam_path = os.path.join(td, "cameras.ini")
            with open(cam_path, "w", encoding="utf-8") as f:
                f.write(
                    "[HEADER]\nVERSION=3\n\n"
                    "[CAMERA_0]\nNAME=CAM0\nPOSITION=1,2,-10.5DZ104\nFORWARD=0,0,1\nUP=0,1,0\n"
                    "MIN_FOV=30\nMAX_FOV=30\n\n"
                    "-------------------------------------------------------------------------------------\n\n"
                    "[CAMERA_1]\nNAME=CAM1\nPOSITION=4,5,6\nFORWARD=1,0,0\nUP=0,1,0\n"
                    "[CAMERA_2]\nNAME=BAD\nPOSITION=bad,val,here\nFORWARD=1,0,0\nUP=0,1,0\n"
                )
            cams = make_cam.read_cameras(td)
            self.assertEqual(len(cams), 2)
            self.assertEqual(cams[0]["pos"], [-1.0, 2.0, -10.5])
            self.assertEqual(cams[1]["pos"], [-4.0, 5.0, 6.0])

            ini = convert_track.read_ini(cam_path)
            self.assertEqual(ini["CAMERA_1"]["NAME"], "CAM1")

    def test_make_aiw_collect_captures_unmatched_physical_floor_as_fallback_road(self):
        import make_aiw
        import convert_track

        ident = [1.0, 0.0, 0.0, 0.0,
                 0.0, 1.0, 0.0, 0.0,
                 0.0, 0.0, 1.0, 0.0,
                 0.0, 0.0, 0.0, 1.0]

        def _mesh(name):
            return types.SimpleNamespace(
                name=name, type=2, parent=None, matrix=ident,
                raw=None, vertex_count=3,
                verts=[(0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (0.0, 0.0, 5.0)],
                indices=[0, 1, 2],
            )

        fake_kn5 = types.SimpleNamespace(
            walk=lambda: [_mesh("1FLOOR0"), _mesh("1WALL0"), _mesh("1OUT0"), _mesh("1PIT0")]
        )
        valid = {"ROAD", "PIT"}
        known = {"ROAD", "PIT", "OUT"} | set(convert_track.SURFACE_MAP.keys())
        road = make_aiw.TriangleBuffer()
        solid = make_aiw.TriangleBuffer()
        unmatched = make_aiw.TriangleBuffer()
        make_aiw.collect(fake_kn5, valid, road, solid,
                         unmatched_road=unmatched, known_keys=known)
        self.assertEqual(len(solid), 4)
        self.assertEqual(len(road), 1)
        self.assertEqual(len(unmatched), 1)

    def test_albedo_cap_options_config_bake_and_material_stage(self):
        import bake_layers
        import steam_paths

        with tempfile.TemporaryDirectory() as root:
            cfg = steam_paths.load_config(root)
            self.assertEqual(cfg["surface_albedo"], 115.0)
            self.assertEqual(cfg["cutout_albedo"], 115.0)
            self.assertEqual(cfg["ground_albedo"], 115.0)
            self.assertEqual(cfg["surface_albedo_source"], "default")
            self.assertEqual(cfg["cutout_albedo_source"], "default")
            self.assertEqual(cfg["ground_albedo_source"], "default")

            ini = os.path.join(root, "ac2rf2.ini")
            with open(ini, "w", encoding="utf-8") as f:
                f.write("[track]\nsurface_albedo=185\ncutout_albedo=170\nground_albedo=145\n")
            cfg = steam_paths.load_config(root)
            self.assertEqual(cfg["surface_albedo"], 185.0)
            self.assertEqual(cfg["cutout_albedo"], 170.0)
            self.assertEqual(cfg["ground_albedo"], 145.0)
            self.assertEqual(cfg["surface_albedo_source"], "ini")

            for bad in ("0", "-10", "256", "nan", "abc"):
                with open(ini, "w", encoding="utf-8") as f:
                    f.write("[track]\nsurface_albedo=%s\n" % bad)
                with self.assertRaises(ValueError):
                    steam_paths.load_config(root)

        drawn = {
            "wall_white": {"shader": "ksPerPixel", "ac_material": "wall", "flatness": 0.0, "track_surface": False},
            "fence_at": {"shader": "ksPerPixelAT", "ac_material": "fence", "flatness": 0.0, "track_surface": False},
            "road_line": {"shader": "ksPerPixel", "ac_material": "whiteline", "flatness": 1.0, "track_surface": True, "alpha_test": True},
        }
        lums = {"wall_white": 180.0, "fence_at": 160.0, "road_line": 200.0}
        p90 = {"wall_white": 200.0, "fence_at": 180.0, "road_line": 210.0}
        cutouts = {"fence_at"}

        dim_def = bake_layers.albedo_caps(drawn, lums, p90, cutouts)
        self.assertEqual(set(dim_def), {"wall_white", "fence_at", "road_line"})

        dim_custom = bake_layers.albedo_caps(
            drawn, lums, p90, cutouts,
            surface_albedo=205.0, cutout_albedo=170.0, ground_albedo=145.0,
        )
        self.assertEqual(set(dim_custom), {"road_line"})
        self.assertAlmostEqual(dim_custom["road_line"], 0.70, places=5)

        dim_off = bake_layers.albedo_caps(
            drawn, lums, p90, cutouts,
            surface_albedo=255.0, cutout_albedo=255.0, ground_albedo=255.0,
        )
        self.assertEqual(dim_off, {})

        class _StubMat:
            def __init__(self, *a, **kw):
                pass
            def __matmul__(self, _other):
                return self
            @staticmethod
            def Diagonal(*a, **kw):
                return _StubMat()

        stub_math = types.SimpleNamespace(Matrix=_StubMat, Vector=_StubMat)
        with mock.patch.dict(sys.modules, {"bpy": types.SimpleNamespace(),
                                           "addon_utils": types.SimpleNamespace(),
                                           "mathutils": stub_math}):
            import importlib
            bs = importlib.import_module("blender_stage")
            self.assertEqual(bs.effective_material_albedo_cap(None, 70.0), 70.0)
            self.assertEqual(bs.effective_material_albedo_cap(115.0, 70.0), 70.0)
            self.assertEqual(bs.effective_material_albedo_cap(115.0, 65.0), 65.0)
            self.assertEqual(bs.effective_material_albedo_cap(185.0, 70.0), 185.0)
            self.assertEqual(bs.effective_material_albedo_cap(170.0, 65.0), 170.0)
            self.assertEqual(bs.effective_material_albedo_cap(255.0, 70.0), 255.0)

    def test_fix_textures_expands_a8l8_dds_with_xlum(self):
        import subprocess
        import numpy as np
        import steam_paths

        if not os.path.isfile(steam_paths.TEXCONV):
            self.skipTest("texconv.exe not found")
        with tempfile.TemporaryDirectory() as tmp:
            tex_dir = os.path.join(tmp, "tex")
            os.makedirs(tex_dir)
            a8l8_path = os.path.join(tex_dir, "bridge_shadow.dds")
            hdr = bytearray(128)
            hdr[0:4] = b"DDS "
            struct.pack_into("<I", hdr, 4, 124)
            struct.pack_into("<3I", hdr, 8, 0x1007, 8, 8)
            struct.pack_into("<I", hdr, 76, 32)
            struct.pack_into("<I", hdr, 80, 0x20001)  # DDPF_LUMINANCE | DDPF_ALPHAPIXELS
            struct.pack_into("<I", hdr, 88, 16)       # 16 bpp A8L8
            struct.pack_into("<4I", hdr, 92, 0x000000FF, 0, 0, 0x0000FF00)
            pixels = np.zeros((8, 8, 2), dtype=np.uint8)
            pixels[:, :, 0] = 0    # L = 0 (black)
            pixels[:, :, 1] = 150  # A = 150 (semi-transparent shadow)
            with open(a8l8_path, "wb") as f:
                f.write(hdr + pixels.tobytes())

            fix_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fix_textures.py")
            r = subprocess.run(
                [sys.executable, fix_py,
                 tex_dir, "--texconv", steam_paths.TEXCONV, "--scale", "1.0", "--jobs", "1"],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with open(a8l8_path, "rb") as f:
                out_raw = f.read()
            self.assertEqual(out_raw[84:88], b"DXT5")
            # Verify RGB565 endpoints in top mip (4 blocks) are pure black (0), NOT green!
            blks = np.frombuffer(out_raw, dtype=np.uint8, offset=128, count=4 * 16).reshape(4, 16)
            c0 = blks[:, 8:10].view("<u2").reshape(4)
            c1 = blks[:, 10:12].view("<u2").reshape(4)
            self.assertTrue(np.all(c0 == 0) and np.all(c1 == 0), f"A8L8 RGB not black: {c0}, {c1}")
            # Verify DXT5 alpha endpoints preserve ~150
            a0 = blks[:, 0]
            a1 = blks[:, 1]
            self.assertTrue(np.all((a0 >= 145) & (a0 <= 155)), f"Bad A8L8 alpha0: {a0}")
            self.assertTrue(np.all((a1 >= 145) & (a1 <= 155)), f"Bad A8L8 alpha1: {a1}")

    def test_grass_brightness_and_green_two_stage_ground_cap(self):
        import ast
        import bake_layers
        import steam_paths

        with tempfile.TemporaryDirectory() as root:
            cfg = steam_paths.load_config(root)
            self.assertEqual(cfg["grass_brightness"], 1.0)
            self.assertEqual(cfg["grass_brightness_source"], "default")

            ini = os.path.join(root, steam_paths.INI_NAME)
            with open(ini, "w", encoding="utf-8") as f:
                f.write("[track]\ngrass_brightness=1.35\n")
            cfg = steam_paths.load_config(root)
            self.assertAlmostEqual(cfg["grass_brightness"], 1.35, places=6)
            self.assertEqual(cfg["grass_brightness_source"], "ini")

            for bad in ("0", "0.05", "3.5", "nan", "abc"):
                with open(ini, "w", encoding="utf-8") as f:
                    f.write("[track]\ngrass_brightness=%s\n" % bad)
                with self.assertRaises(ValueError):
                    steam_paths.load_config(root)

        self.assertAlmostEqual(bake_layers.grass_card_scale(1.0), 0.8, places=5)
        self.assertAlmostEqual(bake_layers.grass_card_scale(1.25), 1.0, places=5)
        self.assertAlmostEqual(bake_layers.grass_card_scale(0.5), 0.4, places=5)

        lawn = {
            "render": True, "two_stage": {"base": "grass_shad_base.dds", "detail": "grass_shad_detail.dds"},
            "flatness": 0.98, "ac_material": "grass-shad", "rf2_material": "grass_shad",
            "surface": "GRASS", "track_surface": True, "grass_fx": False,
        }
        self.assertTrue(bake_layers.is_green_two_stage_ground(lawn, [175.5, 197.7, 105.7]))
        self.assertFalse(bake_layers.is_green_two_stage_ground(lawn, [180.0, 165.0, 130.0]))
        self.assertFalse(bake_layers.is_green_two_stage_ground(dict(lawn, grass_fx=True), [175.5, 197.7, 105.7]))
        road = dict(lawn, ac_material="ROAD", rf2_material="road_main", surface="ROAD")
        self.assertFalse(bake_layers.is_green_two_stage_ground(road, [90.0, 95.0, 90.0]))
        self.assertFalse(bake_layers.is_green_two_stage_ground(dict(lawn, flatness=0.2), [175.5, 197.7, 105.7]))

        self.assertEqual(bake_layers.ground_two_stage_cap_scale(110.0, 115.0), 1.0)
        self.assertAlmostEqual(bake_layers.ground_two_stage_cap_scale(188.0, 115.0), 0.60, places=5)
        self.assertAlmostEqual(bake_layers.ground_two_stage_cap_scale(160.0, 140.0), 0.90, places=5)
        self.assertEqual(bake_layers.ground_two_stage_cap_scale(220.0, 0.0), 1.0)

        bs_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "blender_stage.py",
        )
        with open(bs_path, encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src, bs_path)
        fn_node = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "track_has_dimmed_grass_ground"
        )
        ns = {}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), bs_path, "exec"), ns)
        has_dimmed = ns["track_has_dimmed_grass_ground"]

        self.assertFalse(has_dimmed(
            [{"render": True, "rf2_material": "grass_shad", "grass_fx": False}],
            {"grass_shad": [175.0, 198.0, 106.0]},
        ))
        self.assertFalse(has_dimmed(
            [{"render": True, "rf2_material": "sand", "grass_fx": True}],
            {"sand": [180.0, 165.0, 130.0]},
        ))
        self.assertTrue(has_dimmed(
            [{"render": True, "rf2_material": "grass_shad", "grass_fx": True}],
            {"grass_shad": [175.0, 198.0, 106.0]},
        ))

    def test_write_sector_polys_clamps_multilevel_and_adjacent_lanes(self):
        import json
        import make_aiw

        # Build a 60-waypoint loop where:
        # - wp 0 (xfinish) sits at (0, 0, 0) heading +Z, with a parallel return lane
        #   at x = +10.0, y = 0.0 (half=2.5) and an overpass directly above at y = +5.0.
        # - pit lane has a point on an upper deck (y = +6.0, x = -25.0) that must be ignored.
        wps = []
        for i in range(20):
            wps.append((0.0, 0.0, float(i * 4.0), 3.0))
        for i in range(20):
            # Return lane at x = +10.0 (right side since perp = (-fz, fx) = (-1, 0) -> wait:
            # heading +Z => fx=0, fz=1 => px=-1, pz=0, so x=+10 is lat=-10 (left_w))
            wps.append((10.0, 0.0, float((19 - i) * 4.0), 2.5))
        for i in range(20):
            # Overpass deck at y = +5.0 crossing over wp 0 (x=0, z=0)
            wps.append((float((i - 10) * 2.0), 5.0, 0.0, 3.0))

        pl = {"lane": [(-25.0, 6.0, 0.0, 0.0)]}
        with tempfile.TemporaryDirectory() as tmp:
            out_json = os.path.join(tmp, "sectors.json")
            make_aiw.write_sector_polys(wps, out_json, pl=pl)
            with open(out_json, encoding="utf-8") as f:
                polys = {p["name"]: p for p in json.load(f)}

        xf = polys["xfinish"]["verts"][:4]
        ys = [v[1] for v in xf]
        xs = [v[0] for v in xf]
        # Overpass at y=+5.0 must clamp top height to <= 4.5 (5.0 - 0.5)
        self.assertLessEqual(max(ys), 4.5 + 1e-6)
        self.assertGreaterEqual(max(ys), 1.8 - 1e-6)
        # Adjacent lane at x=+10.0 (half=2.5) must clamp +X reach to <= 10.0 - 3.3 = 6.7
        self.assertLessEqual(max(xs), 6.7 + 1e-6)
        # Upper-deck pit lane at y=+6.0, x=-25.0 must NOT widen xfinish to -37m
        self.assertGreaterEqual(min(xs), -20.1)

    def test_make_aiw_ac_fast_lane_borders_hairpin_and_pole_zigzag_fixes(self):
        import math
        import make_aiw

        # 1. validate_ac_borders: accepts clean borders, sanitizes raycast blowouts, rejects zeros
        n = 120
        sL = [5.5] * n
        sR = [5.5] * n
        sL[40] = 500.0
        cl, cr = make_aiw.validate_ac_borders(sL, sR, closed=True)
        self.assertIsNotNone(cl)
        self.assertLess(max(cl), 10.0)
        self.assertAlmostEqual(cl[40], 5.5, delta=0.5)
        bad_l, bad_r = make_aiw.validate_ac_borders([0.0] * n, [5.0] * n, closed=True)
        self.assertIsNone(bad_l)
        self.assertIsNone(bad_r)

        # 2. Wide oval circuit with +18m pit apron and authored AC racing line
        class _OvalApronProbe:
            def nearest(self, x, y, z, max_dy=2.5):
                if -60.0 <= x <= 60.0 and 44.0 <= z <= 74.0:
                    return 0.0
                if -60.0 <= x <= 60.0 and -56.0 <= z <= -44.0:
                    return 0.0
                if x > 60.0 and abs(math.hypot(x - 60.0, z) - 50.0) <= 6.0:
                    return 0.0
                if x < -60.0 and abs(math.hypot(x + 60.0, z) - 50.0) <= 6.0:
                    return 0.0
                return None

            def below(self, x, y, z, reach=1.5):
                cx = max(-60.0, min(60.0, x))
                return 0.0 if abs(math.hypot(x - cx, z) - 50.0) <= 15.0 else None

        fast_pts, f_sL, f_sR = [], [], []
        for k in range(80):
            x = -60.0 + 120.0 * k / 80.0
            lat = -3.5
            fast_pts.append((x, 0.0, 50.0 - lat))
            f_sL.append(6.0 + lat)
            f_sR.append(6.0 - lat)
        for k in range(80):
            ang = 0.5 * math.pi - math.pi * k / 80.0
            cx, cz = 60.0 + 50.0 * math.cos(ang), 50.0 * math.sin(ang)
            lat = -3.5 + 7.5 * math.sin(math.pi * k / 80.0)
            fast_pts.append((cx - math.cos(ang) * lat, 0.0, cz - math.sin(ang) * lat))
            f_sL.append(6.0 + lat)
            f_sR.append(6.0 - lat)
        for k in range(80):
            x = 60.0 - 120.0 * k / 80.0
            lat = -3.5
            fast_pts.append((x, 0.0, -50.0 + lat))
            f_sL.append(6.0 + lat)
            f_sR.append(6.0 - lat)
        for k in range(80):
            ang = -0.5 * math.pi - math.pi * k / 80.0
            cx, cz = -60.0 + 50.0 * math.cos(ang), 50.0 * math.sin(ang)
            lat = -3.5 + 7.5 * math.sin(math.pi * k / 80.0)
            fast_pts.append((cx - math.cos(ang) * lat, 0.0, cz - math.sin(ang) * lat))
            f_sL.append(6.0 + lat)
            f_sR.append(6.0 - lat)

        probe = _OvalApronProbe()
        ac_data = {"pts": fast_pts, "side_l": f_sL, "side_r": f_sR, "speed": None}
        wps, meta, _tot, is_open = make_aiw.build_track_waypoints(
            fast_pts, probe, probe, None, spacing=4.5, narrow=False, ac_fast_data=ac_data,
        )
        self.assertFalse(is_open)
        top_zs = [w[2] for w in wps if -40.0 <= w[0] <= 40.0 and w[2] > 0.0]
        self.assertTrue(len(top_zs) >= 10)
        self.assertLess(max(abs(z - 50.0) for z in top_zs), 0.5)
        drys = [m["dry_lat"] for m in meta]
        self.assertGreater(max(drys), 3.5)
        self.assertLess(min(drys), -3.0)
        drv_pts = [
            (wps[i][0] + meta[i]["perp"][0] * meta[i]["dry_lat"],
             wps[i][1],
             wps[i][2] + meta[i]["perp"][2] * meta[i]["dry_lat"])
            for i in range(len(wps))
        ]
        lt = make_aiw.estimate_lap_time(drv_pts, closed=True, narrow=False)
        self.assertGreater(lt, 10.0)
        self.assertLess(lt, 22.0)

        # 3. Narrow mode tight zero-runoff hairpin slows down further than open-runoff hairpin
        hp_pts = [(float(k * 2.5), 0.0, 8.0) for k in range(12)]
        for k in range(1, 13):
            ang = 0.5 * math.pi - math.pi * k / 12.0
            hp_pts.append((30.0 + 8.0 * math.cos(ang), 0.0, 8.0 * math.sin(ang)))
        for k in range(1, 13):
            hp_pts.append((30.0 - float(k * 2.5), 0.0, -8.0))
        n_hp = len(hp_pts)
        sp_open = make_aiw.compute_narrow_test_speeds(hp_pts, closed=False)
        sp_walled = make_aiw.compute_narrow_test_speeds(
            hp_pts, closed=False,
            coll_l=[3.2] * n_hp, coll_r=[3.2] * n_hp,
            road_l=[3.1] * n_hp, road_r=[3.1] * n_hp, dry_lat=[0.0] * n_hp,
        )
        self.assertLess(min(sp_walled), min(sp_open) * 0.90)

        # 4. Isolated roadside poles must NOT create zigzags even in narrow=True
        class _StraightWideRoad:
            def __init__(self, half_w=7.5):
                self.hw = half_w
            def below(self, x, y, z, reach=3.0):
                return 0.0 if (-20.0 <= x <= 220.0 and abs(z) <= self.hw) else None
            def nearest(self, x, y, z, max_dy=2.0):
                return self.below(x, y, z)

        class _SpikyPoleWalls:
            def raycast(self, ox, oy, oz, dx, dz, max_dist=20.0, **kw):
                if dz > 0.5 and any(abs(ox - px) < 1.5 for px in (40.0, 70.0, 100.0)):
                    return max(0.5, 4.0 - oz)
                return max_dist

        guide = [(float(x), 0.0, 0.0) for x in range(0, 180, 3)]
        wps_p, meta_p, _tlen_p, _open_p = make_aiw.build_track_waypoints(
            guide, _StraightWideRoad(7.5), _StraightWideRoad(7.5), _SpikyPoleWalls(),
            spacing=2.5, narrow=True,
        )
        drivable_n = sum(1 for m in meta_p if not m.get("is_return"))
        max_ang = 0.0
        for i in range(5, drivable_n - 5):
            p0, p1, p2 = wps_p[i - 1], wps_p[i], wps_p[i + 1]
            v1x, v1z = p1[0] - p0[0], p1[2] - p0[2]
            v2x, v2z = p2[0] - p1[0], p2[2] - p1[2]
            l1, l2 = math.hypot(v1x, v1z), math.hypot(v2x, v2z)
            if l1 > 0.2 and l2 > 0.2:
                ang = math.degrees(math.acos(max(-1.0, min(1.0, (v1x * v2x + v1z * v2z) / (l1 * l2)))))
                max_ang = max(max_ang, ang)
        self.assertLess(max_ang, 4.0, "Isolated roadside poles induced %.1f deg zigzag" % max_ang)

        # 5. Wide 15 m road with one tight hairpin must NOT auto-activate narrow mode
        wide_with_hairpin = [(float(k * 4.5), 0.0, 0.0) for k in range(30)]
        cx, cz = 30 * 4.5, 7.0
        for k in range(1, 7):
            a = -0.5 * math.pi + math.pi * k / 6.0
            wide_with_hairpin.append((cx + 7.0 * math.cos(a), 0.0, cz + 7.0 * math.sin(a)))
        for k in range(1, 30):
            wide_with_hairpin.append((cx - float(k * 4.5), 0.0, 14.0))

        class _AlwaysWideRoad:
            def below(self, x, y, z, reach=3.0):
                return 0.0
            def nearest(self, x, y, z, max_dy=2.0):
                return 0.0

        info = make_aiw.analyze_track_narrowness(wide_with_hairpin, _AlwaysWideRoad())
        self.assertFalse(info["is_narrow"])
        self.assertGreater(info["med_width"], 12.0)

    def test_road_brightness_and_road_albedo_options(self):
        import bake_layers
        import steam_paths

        with tempfile.TemporaryDirectory() as root:
            cfg = steam_paths.load_config(root)
            self.assertEqual(cfg["road_brightness"], 1.0)
            self.assertEqual(cfg["road_brightness_source"], "default")
            self.assertTrue(cfg["preserve_road_brightness"])
            self.assertEqual(cfg["preserve_road_brightness_source"], "default")
            self.assertEqual(cfg["road_albedo"], 0.0)
            self.assertEqual(cfg["road_albedo_source"], "default")

            ini = os.path.join(root, steam_paths.INI_NAME)
            with open(ini, "w", encoding="utf-8") as f:
                f.write("[track]\nroad_brightness=2.5\npreserve_road_brightness=false\nroad_albedo=105\n")
            cfg = steam_paths.load_config(root)
            self.assertEqual(cfg["road_brightness"], 2.5)
            self.assertEqual(cfg["road_brightness_source"], "ini")
            self.assertFalse(cfg["preserve_road_brightness"])
            self.assertEqual(cfg["preserve_road_brightness_source"], "ini")
            self.assertEqual(cfg["road_albedo"], 105.0)
            self.assertEqual(cfg["road_albedo_source"], "ini")

            for bad in ("0", "0.05", "-1", "10.5", "nan", "abc"):
                with open(ini, "w", encoding="utf-8") as f:
                    f.write("[track]\nroad_brightness=%s\n" % bad)
                with self.assertRaises(ValueError):
                    steam_paths.load_config(root)

            for bad in ("-1", "256", "inf", "abc"):
                with open(ini, "w", encoding="utf-8") as f:
                    f.write("[track]\nroad_albedo=%s\n" % bad)
                with self.assertRaises(ValueError):
                    steam_paths.load_config(root)

        self.assertTrue(bake_layers.is_road_tarmac({
            "rf2_material": "road_ROAD_TRACKWIDE_WET_",
            "ac_material": "ROAD_TRACKWIDE_WET.",
            "flatness": 1.0, "under_rubber": True, "two_stage": {"base": "a.dds"},
        }))
        self.assertTrue(bake_layers.is_road_tarmac({
            "rf2_material": "NEWROAD", "ac_material": "NEWROAD",
            "flatness": 1.0, "track_surface": True, "two_stage": {"base": "b.dds"},
        }))
        for non_road in (
            {"rf2_material": "rmbl_curb", "ac_material": "CURB", "flatness": 1.0, "track_surface": True},
            {"rf2_material": "road_VT_YELLOW", "ac_material": "VT_YELLOW", "flatness": 1.0, "surface": "ROAD"},
            {"rf2_material": "r_linemain", "ac_material": "whiteline", "flatness": 1.0, "track_surface": True},
            {"rf2_material": "gras_terrain", "ac_material": "terrain", "flatness": 1.0, "two_stage": {"base": "g.dds"}},
            {"rf2_material": "road_groove", "ac_material": "GROOVE", "flatness": 1.0, "under_rubber": True},
            {"rf2_material": "road_wall", "ac_material": "WALL", "flatness": 0.0, "surface": "ROAD"},
            {"rf2_material": "road_decal", "ac_material": "ROAD_DECAL", "flatness": 1.0, "decal": True, "under_rubber": True},
        ):
            self.assertFalse(bake_layers.is_road_tarmac(non_road), non_road)

        self.assertEqual(bake_layers.road_tarmac_scale(22.0, 1.0, 0.0), 1.0)
        self.assertAlmostEqual(bake_layers.road_tarmac_scale(22.0, 4.0, 0.0), 4.0, places=5)
        self.assertAlmostEqual(bake_layers.road_tarmac_scale(22.0, 1.0, 110.0), 5.0, places=5)
        self.assertEqual(bake_layers.road_tarmac_scale(120.0, 1.0, 110.0), 1.0)
        self.assertAlmostEqual(bake_layers.road_tarmac_scale(25.0, 1.25, 100.0), 5.0, places=5)
        self.assertEqual(bake_layers.road_tarmac_scale(5.0, 1.0, 200.0), bake_layers.ROAD_ALBEDO_MAX_GAIN)

        dark_road = {
            "rf2_material": "road_ROAD_TRACKWIDE_WET_",
            "ac_material": "ROAD_TRACKWIDE_WET.",
            "flatness": 1.0, "under_rubber": True,
            "props": {"ksDiffuse": 0.80, "ksAmbient": 0.70},
        }
        self.assertAlmostEqual(
            bake_layers.road_ac_lift(dark_road, preserve_road_brightness=False),
            bake_layers.ROAD_LIFT, places=5,
        )
        self.assertGreater(
            bake_layers.road_ac_lift(dark_road, preserve_road_brightness=True), 2.0
        )

    def test_tree_brightness_and_tree_albedo_options(self):
        import bake_layers
        import steam_paths

        with tempfile.TemporaryDirectory() as root:
            cfg = steam_paths.load_config(root)
            self.assertEqual(cfg["tree_brightness"], 1.0)
            self.assertEqual(cfg["tree_brightness_source"], "default")
            self.assertEqual(cfg["tree_albedo"], 0.0)
            self.assertEqual(cfg["tree_albedo_source"], "default")

            ini = os.path.join(root, steam_paths.INI_NAME)
            with open(ini, "w", encoding="utf-8") as f:
                f.write("[track]\ntree_brightness=0.75\ntree_albedo=85\n")
            cfg = steam_paths.load_config(root)
            self.assertEqual(cfg["tree_brightness"], 0.75)
            self.assertEqual(cfg["tree_brightness_source"], "ini")
            self.assertEqual(cfg["tree_albedo"], 85.0)
            self.assertEqual(cfg["tree_albedo_source"], "ini")

            for bad in ("0", "0.05", "-0.5", "3.5", "nan", "abc"):
                with open(ini, "w", encoding="utf-8") as f:
                    f.write("[track]\ntree_brightness=%s\n" % bad)
                with self.assertRaises(ValueError):
                    steam_paths.load_config(root)

            for bad in ("-1", "256", "inf", "abc"):
                with open(ini, "w", encoding="utf-8") as f:
                    f.write("[track]\ntree_albedo=%s\n" % bad)
                with self.assertRaises(ValueError):
                    steam_paths.load_config(root)

        for tree_row in (
            {"shader": "ksTree", "ac_material": "trees2", "textures": {"txDiffuse": "trees2_B.dds"}},
            {"shader": "ksPerPixelAT", "alpha_test": True, "ac_material": "bushes", "textures": {"txDiffuse": "trees2.dds"}, "card_height": 2.0},
            {"shader": "ksGrass", "alpha_test": True, "ac_material": "treesline_C", "textures": {"txDiffuse": "treesline_E.dds"}, "card_height": 6.0},
        ):
            self.assertTrue(bake_layers.is_tree_foliage(tree_row), tree_row)

        for non_tree in (
            {"shader": "ksGrass", "alpha_test": True, "ac_material": "BUSHES", "textures": {"txDiffuse": "BBGRASS_D.dds"}, "card_height": 0.5},
            {"shader": "ksPerPixelAT", "alpha_test": True, "ac_material": "tree_shadow", "textures": {"txDiffuse": "tree_shadow.dds"}, "card_height": 3.0},
            {"shader": "ksPerPixelAT", "alpha_test": True, "ac_material": "fence2_at", "textures": {"txDiffuse": "fence-2.dds"}, "card_height": 2.0},
        ):
            self.assertFalse(bake_layers.is_tree_foliage(non_tree), non_tree)

        self.assertEqual(bake_layers.tree_foliage_scale(140.0, 1.0, 0.0), 1.0)
        self.assertAlmostEqual(bake_layers.tree_foliage_scale(140.0, 0.7, 0.0), 0.7, places=5)
        self.assertAlmostEqual(bake_layers.tree_foliage_scale(160.0, 1.0, 80.0), 0.5, places=5)
        self.assertAlmostEqual(bake_layers.tree_foliage_scale(160.0, 0.8, 80.0), 0.4, places=5)

    def test_effective_ini_writer_and_grouped_check_setup_output(self):
        import io
        import contextlib
        import check_setup
        import steam_paths

        with tempfile.TemporaryDirectory() as root:
            eff_path = os.path.join(root, steam_paths.INI_NAME)
            vals = dict(steam_paths.TRACK_CONFIG_DEFAULTS)
            vals["road_albedo"] = 105.0
            vals["tree_brightness"] = 0.75
            steam_paths.write_effective_config(eff_path, vals)

            reloaded = steam_paths.load_config(root)
            self.assertEqual(reloaded["road_albedo"], 105.0)
            self.assertEqual(reloaded["tree_brightness"], 0.75)
            self.assertEqual(reloaded["surface_albedo"], 115.0)
            self.assertEqual(reloaded["preserve_road_brightness"], True)

            buf = io.StringIO()
            with mock.patch.object(steam_paths, "load_config", return_value=reloaded):
                with contextlib.redirect_stdout(buf):
                    check_setup.check(need_blender=False, road_brightness=1.5)
            out = buf.getvalue()
            self.assertIn("(from CLI)", out)
            self.assertIn("  road_brightness=1.5\n", out)
            self.assertIn("(from INI)", out)
            self.assertIn("  road_albedo=105\n", out)
            self.assertIn("  surface_albedo=115 (default)\n", out)
            self.assertNotIn("(disabled)", out)


if __name__ == "__main__":
    unittest.main()
