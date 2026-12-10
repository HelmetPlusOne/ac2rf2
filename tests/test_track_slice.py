"""Unit tests for point-to-point track slicing (track_slice.py & rF2 pipeline hooks)."""
import json
import os
import struct
import tempfile
import unittest

import numpy as np

import make_aiw
import track_slice
from fix_textures import expected_dds_bytes


class TrackSliceTests(unittest.TestCase):
    def _make_open_stage(self, length_m=6000.0, step_m=5.0):
        n = int(length_m / step_m) + 1
        s = np.linspace(0.0, length_m, n)
        x = 60.0 * np.sin(s / 450.0)
        y = 15.0 * np.sin(s / 900.0)
        z = s
        return np.column_stack((x, y, z))

    def test_no_auto_split_in_rf2(self):
        self.assertFalse(hasattr(track_slice, "estimate_auto_slices"))

    def test_plan_slices_three_parts_layout_ids_and_display_names(self):
        pts = self._make_open_stage(6000.0, 5.0)
        slices = track_slice.plan_slices(
            pts, num_slices=3, track_name="targa_tas_21_s1_high_plains"
        )
        self.assertEqual(len(slices), 3)
        self.assertAlmostEqual(slices[0]["s_start"], 0.0, places=1)
        self.assertAlmostEqual(slices[-1]["s_end"], slices[-1]["total_track_length_m"], places=1)
        self.assertAlmostEqual(slices[0]["s_end"], slices[1]["s_start"], places=2)
        self.assertAlmostEqual(slices[1]["s_end"], slices[2]["s_start"], places=2)

        ids = [s["layout_id"] for s in slices]
        lows = [s.lower() for s in ids]
        for lid in ids:
            self.assertLessEqual(len(lid), 16)
        self.assertEqual(len({s[:3] for s in lows}), 3)
        self.assertEqual(len({s[:4] for s in lows}), 3)
        for i in range(3):
            for j in range(3):
                if i != j:
                    self.assertFalse(lows[j].startswith(lows[i]))

        names12 = track_slice.assign_slice_display_names("LongRoad", 12)
        for i in range(12):
            for j in range(12):
                if i != j:
                    self.assertFalse(names12[j].lower().startswith(names12[i].lower()))

    def test_plan_slices_closed_circuit_wraps_seam_and_prestart(self):
        theta = np.linspace(0.0, 2.0 * np.pi, 600, endpoint=False)
        pts = np.column_stack((1000.0 * np.cos(theta), np.zeros_like(theta), 1000.0 * np.sin(theta)))
        slices = track_slice.plan_slices(pts, num_slices=2, track_name="bremgarten")
        self.assertEqual(len(slices), 2)
        self.assertTrue(all(s["is_closed_source"] for s in slices))
        self.assertGreater(slices[0]["pre_start_m"], 50.0)
        self.assertEqual(slices[1]["pre_start_m"], 0.0)
        self.assertAlmostEqual(slices[0]["s_start"], 0.0, places=1)
        self.assertAlmostEqual(slices[0]["s_end"], slices[1]["s_start"], places=2)
        self.assertAlmostEqual(slices[1]["s_end"], slices[1]["total_track_length_m"], places=1)
        tail_last = np.asarray(slices[1]["tail_pts_ac"], dtype=np.float64)
        tail_len = float(track_slice._cum_arc_length(tail_last)[-1])
        self.assertAlmostEqual(tail_len, 180.0, delta=5.0)
        ai_p1 = np.asarray(slices[0]["ai_pts_ac"], dtype=np.float64)
        self.assertLess(ai_p1[0, 2], -50.0)

    def test_clip_mesh_to_corridor_filters_and_compacts(self):
        corr_pts = np.array([[0.0, 0.0, float(z)] for z in range(0, 1001, 20)])
        corridor = track_slice.prepare_corridor(corr_pts, lat_radius=100.0)

        verts = [
            (0.0, 0.0, 200.0), (10.0, 0.0, 200.0), (5.0, 0.0, 210.0),
            (0.0, 0.0, 2500.0), (10.0, 0.0, 2500.0), (5.0, 0.0, 2510.0),
            (-150.0, 0.0, 500.0), (150.0, 0.0, 500.0), (0.0, 0.0, 520.0),
        ]
        uvs = [(float(i) * 0.1, 0.5) for i in range(len(verts))]
        norms = [(0.0, 1.0, 0.0) for _ in verts]
        faces = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]
        ident = np.eye(4)

        nv, nu, nf, nn = track_slice.clip_mesh_to_corridor(
            verts, uvs, faces, norms, ident, corridor, is_backdrop=False
        )
        self.assertEqual(len(nf), 2)
        self.assertEqual(len(nv), 6)
        self.assertEqual(len(nu), 6)
        self.assertEqual(len(nn), 6)
        _, _, nf_bd, _ = track_slice.clip_mesh_to_corridor(
            verts, uvs, faces, norms, ident, corridor, is_backdrop=True
        )
        self.assertEqual(len(nf_bd), 3)

    def test_render_slice_preview_png_writes_valid_png(self):
        pts = self._make_open_stage(3000.0, 10.0)
        with tempfile.TemporaryDirectory() as td:
            out_png = os.path.join(td, "preview.png")
            track_slice.render_slice_preview_png(pts, pts[:100], out_png, size=(256, 192))
            with open(out_png, "rb") as f:
                head = f.read(24)
            self.assertEqual(head[:8], b"\x89PNG\r\n\x1a\n")
            w, h = struct.unpack_from(">II", head, 16)
            self.assertEqual((w, h), (256, 192))

    def test_synthesize_slice_spawns_narrow_and_wide(self):
        class DummyGround:
            def on_road(self, x, z):
                return True
            def height(self, x, z, ref=None):
                return 10.0

        wps = [(0.0, 10.0, float(z), 3.0) for z in range(0, 500, 4)]
        meta_narrow = [{"road_l": 3.0, "road_r": 3.0} for _ in wps]
        starts, pits = make_aiw.synthesize_slice_spawns(wps, meta_narrow, DummyGround(), count=6)
        self.assertEqual(len(starts), 6)
        self.assertEqual(len(pits), 6)
        self.assertGreater(starts[0][0][2], starts[-1][0][2])
        self.assertGreater(starts[-1][0][2], max(p[0][2] for p in pits))

    def test_open_stage_ai_braking_and_end_barrier_pose(self):
        tri_buf = make_aiw.TriangleBuffer()
        recs = []
        for z0 in range(-20, 480, 10):
            z1 = z0 + 10
            recs.append((-4.0, z0, 4.0, z0, 4.0, z1, 0.0, 0.0, 0.0))
            recs.append((-4.0, z0, 4.0, z1, -4.0, z1, 0.0, 0.0, 0.0))
        tri_buf.extend(np.asarray(recs, dtype=np.float64))
        probe = make_aiw.SurfaceProbe(tri_buf, cell=8.0)
        wall_probe = make_aiw.WallProbe(tri_buf, cell=8.0)

        guide = [(0.0, 0.0, float(z)) for z in range(0, 401, 5)]
        tail = [(0.0, 0.0, float(z)) for z in range(400, 476, 5)]
        barrier_out = {}
        wps, wp_meta, _length, is_open = make_aiw.build_track_waypoints(
            guide, probe, probe, wall_probe, spacing=4.0,
            tail_pts=tail, barrier_offset=50.0, stop_margin=7.0,
            end_barrier_out=barrier_out,
        )
        self.assertTrue(is_open)
        self.assertTrue(barrier_out)
        self.assertAlmostEqual(barrier_out["pos"][2], 450.0, delta=3.0)
        self.assertAlmostEqual(barrier_out["s_barrier"] - barrier_out["s_finish"], 50.0, delta=3.0)

        road_meta = [m for m in wp_meta if not m.get("is_return")]
        ret_meta = [m for m in wp_meta if m.get("is_return")]
        self.assertGreater(len(ret_meta), 2)
        self.assertGreater(road_meta[len(road_meta) // 2]["ev_mult"], 0.9)
        self.assertLessEqual(road_meta[-1]["ev_mult"], 0.05)
        self.assertLessEqual(road_meta[-1]["test_speed"], 2.0)
        self.assertTrue(all(m["ev_mult"] <= 0.02 for m in ret_meta))
        self.assertTrue(all(m["test_speed"] <= 1.5 for m in ret_meta))
        last_road_z = wps[len(road_meta) - 1][2]
        self.assertGreater(wps[len(road_meta)][2], last_road_z + 5.0)
        self.assertGreater(wps[len(road_meta) + 1][2], wps[len(road_meta)][2] + 5.0)

    def test_end_barrier_and_finish_meshes_and_dds(self):
        spec = {
            "is_open": True,
            "pos": [0.0, 10.0, 520.0],
            "fwd": [0.0, 1.0],
            "right": [1.0, 0.0],
            "road_l": 3.0,
            "road_r": 3.0,
            "s_finish": 400.0,
            "s_barrier": 520.0,
            "finish_pos": [0.0, 10.0, 400.0],
            "finish_fwd": [0.0, 1.0],
            "finish_right": [1.0, 0.0],
            "finish_road_l": 3.0,
            "finish_road_r": 3.0,
            "finish_y_left": 10.0,
            "finish_y_right": 10.0,
            "show_finish_line": True,
        }
        vis_geom, wall_geom = track_slice.build_end_barrier_meshes(spec)
        self.assertIsNotNone(vis_geom)
        self.assertIsNotNone(wall_geom)
        self.assertGreater(len(vis_geom[2]), 20)
        self.assertEqual(len(wall_geom[2]), 4)

        fin_geom = track_slice.build_end_finish_mesh(spec)
        self.assertIsNotNone(fin_geom)
        ys = [v[1] for v in fin_geom[0]]
        self.assertLess(max(ys) - min(ys), 0.5)

        spec["show_finish_line"] = False
        self.assertIsNone(track_slice.build_end_finish_mesh(spec))

        with tempfile.TemporaryDirectory() as td:
            b_dds = os.path.join(td, track_slice.END_BARRIER_TEXTURE)
            f_dds = os.path.join(td, track_slice.END_FINISH_TEXTURE)
            track_slice.write_end_barrier_dds(b_dds)
            track_slice.write_end_finish_dds(f_dds)
            for p, exp_dim in ((b_dds, (128, 128)), (f_dds, (256, 256))):
                with open(p, "rb") as fh:
                    raw = fh.read()
                self.assertEqual(raw[:4], b"DDS ")
                h, w = struct.unpack_from("<II", raw, 12)
                mips = struct.unpack_from("<I", raw, 28)[0]
                self.assertEqual((w, h), exp_dim)
                self.assertEqual(len(raw), expected_dds_bytes(w, h, raw[84:88], mips))

    def test_write_sector_polys_places_xfinish_at_open_stage_finish(self):
        wps = [(0.0, 0.0, i * 10.0, 4.0) for i in range(60)]
        with tempfile.TemporaryDirectory() as td:
            sec_path = os.path.join(td, "sectors.json")
            make_aiw.write_sector_polys(
                wps, sec_path, sector_indices={0: 45, 1: 15, 2: 30}, is_open_finish=True
            )
            with open(sec_path, encoding="utf-8") as sf:
                specs = {s["name"]: s for s in json.load(sf)}
            self.assertEqual(sorted(specs.keys()), ["xfinish", "xsector1", "xsector2"])
            zs = [v[2] for v in specs["xfinish"]["verts"]]
            self.assertAlmostEqual(0.5 * (min(zs) + max(zs)), 450.0, delta=1.0)

    def test_track_split_ini_config_and_validation_no_auto(self):
        import steam_paths
        with tempfile.TemporaryDirectory() as td:
            cfg_def = steam_paths.load_config(td)
            self.assertEqual(cfg_def["track_split_distance_km"], 0.0)
            self.assertEqual(cfg_def["track_split_distance_km_source"], "default")
            self.assertEqual(steam_paths.format_ini_value(cfg_def["track_split_distance_km"]), "0")
            self.assertEqual(cfg_def["track_split_crop_distance_m"], 400.0)
            self.assertEqual(cfg_def["track_split_crop_distance_m_source"], "default")
            self.assertEqual(steam_paths.format_ini_value(cfg_def["track_split_crop_distance_m"]), "400")

            ini = os.path.join(td, steam_paths.INI_NAME)
            with open(ini, "w", encoding="utf-8") as f:
                f.write("[track]\ntrack_split_distance_km=3.0\ntrack_split_crop_distance_m=250\n")
            cfg_on = steam_paths.load_config(td)
            self.assertAlmostEqual(cfg_on["track_split_distance_km"], 3.0, places=6)
            self.assertEqual(cfg_on["track_split_distance_km_source"], "ini")
            self.assertAlmostEqual(cfg_on["track_split_crop_distance_m"], 250.0, places=6)
            self.assertEqual(cfg_on["track_split_crop_distance_m_source"], "ini")

            for legacy_key in ("track_split_distance", "split_distance"):
                with open(ini, "w", encoding="utf-8") as f:
                    f.write("[track]\n%s=2.5\n" % legacy_key)
                cfg_leg = steam_paths.load_config(td)
                self.assertAlmostEqual(cfg_leg["track_split_distance_km"], 2.5, places=6)
                self.assertEqual(cfg_leg["track_split_distance_km_source"], "ini")

            # 'auto' must be rejected in rF2 (64-bit; only 0 or >= 0.25 km)
            for bad in ("auto", "-1", "0.1", "nan", "abc"):
                with open(ini, "w", encoding="utf-8") as f:
                    f.write("[track]\ntrack_split_distance_km=%s\n" % bad)
                with self.assertRaises(ValueError):
                    steam_paths.load_config(td)

            for bad_crop in ("0", "-10", "49", "nan", "abc"):
                with open(ini, "w", encoding="utf-8") as f:
                    f.write("[track]\ntrack_split_crop_distance_m=%s\n" % bad_crop)
                with self.assertRaises(ValueError):
                    steam_paths.load_config(td)


if __name__ == "__main__":
    unittest.main()
