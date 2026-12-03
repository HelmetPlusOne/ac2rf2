import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

import bake_layers
import convert_track


def _rgba(w, h, rgb=(0.6, 0.6, 0.6), alpha=1.0):
    arr = np.empty((h, w, 4), dtype=np.float32)
    arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = rgb
    arr[:, :, 3] = alpha
    return arr


class MultiMapAlphaTests(unittest.TestCase):
    def test_needs_blend_uses_txNormal_for_multimap_shaders(self):
        # Union Island wooden house walls: ksPerPixelMultiMap_AT_NMDetail with
        # txDiffuse.a = 0 (detail mask, 3.8% opaque) and txNormal = null_nrm.dds.
        wall = types.SimpleNamespace(
            shader="ksPerPixelMultiMap_AT_NMDetail",
            alpha_tested=1,
            blend=0,
            textures={"txDiffuse": "buildings_ao_01.dds", "txNormal": "null_nrm.dds"},
        )
        alpha = {"buildings_ao_01.dds": 3.8, "null_nrm.dds": None,
                 "win_nrm_alpha.dds": 20.0, "opaque_nrm.dds": 100.0}
        self.assertFalse(convert_track.needs_blend(wall, alpha))

        # Opaque real normal map also needs no blending.
        wall_opaque_nrm = types.SimpleNamespace(
            shader="ksPerPixelMultiMap_AT_NMDetail",
            alpha_tested=1,
            blend=0,
            textures={"txDiffuse": "buildings_ao_01.dds", "txNormal": "opaque_nrm.dds"},
        )
        self.assertFalse(convert_track.needs_blend(wall_opaque_nrm, alpha))

        # Blended MultiMap_AT with transparent alpha in txNormal (e.g. windows) keeps blending.
        window = types.SimpleNamespace(
            shader="ksPerPixelMultiMap_AT",
            alpha_tested=0,
            blend=1,
            textures={"txDiffuse": "win_diff.dds", "txNormal": "win_nrm_alpha.dds"},
        )
        self.assertTrue(convert_track.needs_blend(window, alpha))

        # Standard ksPerPixelAT still inspects txDiffuse.
        tree = types.SimpleNamespace(
            shader="ksPerPixelAT",
            alpha_tested=1,
            blend=0,
            textures={"txDiffuse": "buildings_ao_01.dds"},
        )
        self.assertTrue(convert_track.needs_blend(tree, alpha))

    def test_blend_alpha_ignores_txDiffuse_detail_mask_on_multimap(self):
        # txDiffuse has 96% alpha=0 (detail mask) and 4% alpha=1 (doors): std > 0.01.
        base = _rgba(8, 8, alpha=0.0)
        base[0, :3, 3] = 1.0

        wall_null_nrm = {
            "shader": "ksPerPixelMultiMap_AT_NMDetail",
            "alpha_test": True,
            "transparent": False,
            "needs_blend": False,
            "textures": {"txDiffuse": "ao.dds", "txNormal": "null_nrm.dds"},
        }
        self.assertIsNone(
            bake_layers.blend_alpha(wall_null_nrm, base, ".", ".", {}, 8, 8)
        )

        # When txNormal actually carries a cut-out mask, blend_alpha returns txNormal.a.
        nrm_mask = _rgba(8, 8, rgb=(0.5, 0.5, 1.0), alpha=0.0)
        nrm_mask[:4, :, 3] = 1.0
        wall_masked_nrm = {
            "shader": "ksPerPixelMultiMap_AT_NMDetail",
            "alpha_test": True,
            "transparent": False,
            "needs_blend": False,
            "textures": {"txDiffuse": "ao.dds", "txNormal": "grille_nrm.dds"},
        }
        with mock.patch.object(bake_layers, "to_rgba", return_value=nrm_mask):
            got = bake_layers.blend_alpha(wall_masked_nrm, base, ".", ".", {}, 8, 8)
        self.assertIsNotNone(got)
        np.testing.assert_array_equal(got, nrm_mask[:, :, 3])

        # Non-MultiMap shader still takes alpha from base (txDiffuse).
        plain_at = {
            "shader": "ksPerPixelAT",
            "alpha_test": True,
            "transparent": False,
            "needs_blend": False,
            "textures": {"txDiffuse": "fence.dds"},
        }
        got_plain = bake_layers.blend_alpha(plain_at, base, ".", ".", {}, 8, 8)
        self.assertIsNotNone(got_plain)
        np.testing.assert_array_equal(got_plain, base[:, :, 3])

    def test_bake_layers_main_excludes_multimap_null_normal_from_alpha_ref(self):
        ao = _rgba(16, 16, rgb=(0.6, 0.6, 0.6), alpha=0.0)
        ao[0, :2, 3] = 1.0  # tiny opaque region, 99% alpha=0 detail mask
        detail = _rgba(16, 16, rgb=(0.9, 0.8, 0.1), alpha=1.0)
        grille_nrm = _rgba(16, 16, rgb=(0.5, 0.5, 1.0), alpha=0.0)
        grille_nrm[:8, :, 3] = 1.0  # real cutout: half transparent, half opaque
        tree_diff = _rgba(16, 16, rgb=(0.1, 0.6, 0.1), alpha=0.0)
        tree_diff[:8, :, 3] = 1.0

        images = {
            "buildings_ao_01.dds": ao,
            "wall_color_yellow1.dds": detail,
            "null_nrm.dds": _rgba(4, 4, rgb=(0.5, 0.5, 1.0), alpha=1.0),
            "grille_diff.dds": _rgba(16, 16, rgb=(0.2, 0.2, 0.2), alpha=1.0),
            "grille_nrm.dds": grille_nrm,
            "tree.dds": tree_diff,
        }

        def fake_dds_size(path):
            name = os.path.basename(path)
            if name in images:
                return (images[name].shape[1], images[name].shape[0])
            return (16, 16)

        def fake_to_rgba(path, tmp, w, h):
            name = os.path.basename(path)
            if name in images:
                src = images[name]
                if src.shape[0] == h and src.shape[1] == w:
                    return src.copy()
                ys = np.linspace(0, src.shape[0] - 1, h).astype(np.intp)
                xs = np.linspace(0, src.shape[1] - 1, w).astype(np.intp)
                return src[np.ix_(ys, xs)].copy()
            return _rgba(w, h)

        written_alphas = {}

        def fake_write_dds(stem, rgb, alpha, tex_dir, tmp, texconv, keep_coverage=None):
            fname = stem + ".dds"
            written_alphas[fname] = None if alpha is None else np.asarray(alpha).copy()
            h, w = rgb.shape[:2]
            out = np.empty((h, w, 4), dtype=np.float32)
            out[:, :, :3] = rgb
            out[:, :, 3] = 1.0 if alpha is None else alpha
            images[fname] = out
            return fname

        def fake_run(cmd, **_kwargs):
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as root:
            tex_dir = os.path.join(root, "textures")
            os.makedirs(tex_dir)
            for fname, arr in list(images.items()):
                with open(os.path.join(tex_dir, fname), "wb") as f:
                    f.write(b"DDS ")

            mmap = {
                "kn5": [],
                "textures": {k: k for k in images},
                "meshes": [
                    {
                        "mesh": "House_Yellow",
                        "rf2_material": "BAKED_archi1_yellow",
                        "ac_material": "archi1_yellow",
                        "material_key": "archi1_yellow",
                        "shader": "ksPerPixelMultiMap_AT_NMDetail",
                        "alpha_test": True,
                        "transparent": False,
                        "needs_blend": False,
                        "render": True,
                        "upward": 0.0,
                        "flatness": 0.0,
                        "props": {"ksAlphaRef": 0.5, "useDetail": 1.0},
                        "textures": {
                            "txDiffuse": "buildings_ao_01.dds",
                            "txNormal": "null_nrm.dds",
                            "txMaps": "buildings_ao_01.dds",
                            "txDetail": "wall_color_yellow1.dds",
                        },
                    },
                    {
                        "mesh": "House_White",
                        "rf2_material": "BAKED_archi1_white",
                        "ac_material": "archi1_white",
                        "material_key": "archi1_white",
                        "shader": "ksPerPixelMultiMap_AT_NMDetail",
                        "alpha_test": True,
                        "transparent": False,
                        "needs_blend": False,
                        "render": True,
                        "upward": 0.0,
                        "flatness": 0.0,
                        "props": {"ksAlphaRef": 0.5, "useDetail": 0.0},
                        "textures": {
                            "txDiffuse": "buildings_ao_01.dds",
                            "txNormal": "null_nrm.dds",
                            "txMaps": "buildings_ao_01.dds",
                        },
                    },
                    {
                        "mesh": "Grille_Mesh",
                        "rf2_material": "grille_multimap",
                        "ac_material": "grille_multimap",
                        "material_key": "grille_multimap",
                        "shader": "ksPerPixelMultiMap_AT",
                        "alpha_test": True,
                        "transparent": False,
                        "needs_blend": True,
                        "render": True,
                        "upward": 0.0,
                        "flatness": 0.0,
                        "props": {"ksAlphaRef": 0.5},
                        "textures": {
                            "txDiffuse": "grille_diff.dds",
                            "txNormal": "grille_nrm.dds",
                        },
                    },
                    {
                        "mesh": "Tree_Mesh",
                        "rf2_material": "tree_at",
                        "ac_material": "tree_at",
                        "material_key": "tree_at",
                        "shader": "ksPerPixelAT",
                        "alpha_test": True,
                        "transparent": False,
                        "needs_blend": True,
                        "render": True,
                        "upward": 0.0,
                        "flatness": 0.0,
                        "props": {"ksAlphaRef": 0.5},
                        "textures": {"txDiffuse": "tree.dds"},
                    },
                ],
            }
            map_path = os.path.join(root, "material_map.json")
            with open(map_path, "w") as f:
                json.dump(mmap, f)

            with mock.patch.object(bake_layers, "dds_size", side_effect=fake_dds_size), \
                    mock.patch.object(bake_layers, "to_rgba", side_effect=fake_to_rgba), \
                    mock.patch.object(bake_layers, "write_dds", side_effect=fake_write_dds), \
                    mock.patch.object(bake_layers, "run", side_effect=fake_run), \
                    mock.patch.object(sys, "argv", ["bake_layers.py", root, "--jobs", "1"]):
                bake_layers.main()

            with open(map_path) as f:
                out = json.load(f)
            # Wooden house walls must NOT be alpha-tested, and their flat-colour
            # txDetail tint must be baked directly into an opaque texture instead
            # of being cancelled to grey by two-stage write_base().
            self.assertNotIn("BAKED_archi1_yellow", out["alpha_ref"])
            self.assertNotIn("BAKED_archi1_white", out["alpha_ref"])
            self.assertIn("BAKED_archi1_yellow", out["no_alpha_test"])
            self.assertIn("BAKED_archi1_white", out["no_alpha_test"])
            self.assertEqual(out["baked"]["BAKED_archi1_yellow"], "BAKED_archi1_yellow_baked.dds")
            self.assertNotIn("BAKED_archi1_yellow", out["two_stage"])
            self.assertIsNone(written_alphas["BAKED_archi1_yellow_baked.dds"])
            baked_rgb = images["BAKED_archi1_yellow_baked.dds"][:, :, :3]
            # Wall pixels (txDiffuse.a == 0) get tinted: [0.6, 0.6, 0.6] * [0.9, 0.8, 0.1]
            np.testing.assert_allclose(baked_rgb[8, 8], [0.54, 0.48, 0.06], atol=1e-3)
            # Door pixels (txDiffuse.a == 1) stay untinted: [0.6, 0.6, 0.6]
            np.testing.assert_allclose(baked_rgb[0, 0], [0.6, 0.6, 0.6], atol=1e-3)
            # Real cutouts (both MultiMap with txNormal.a and ksPerPixelAT with txDiffuse.a) keep alpha_ref.
            self.assertEqual(out["alpha_ref"]["grille_multimap"], bake_layers.CUTOUT_REF)
            self.assertEqual(out["alpha_ref"]["tree_at"], bake_layers.CUTOUT_REF)
            # grille_multimap's cutout texture took its 50/50 mask from grille_nrm.dds, not buildings_ao_01.dds.
            grille_tex = out["cutout_tex"]["grille_multimap"]
            self.assertAlmostEqual(float((written_alphas[grille_tex] >= 0.74).mean()), 0.5, places=2)

    def test_wants_bake_includes_plain_multimap_only_when_useDetail_enabled(self):
        ashton_blue = {
            "shader": "ksPerPixelMultiMap",
            "props": {"useDetail": 1.0},
            "textures": {"txDiffuse": "ashton_gi.dds", "txMaps": "NULL.dds",
                         "txDetail": "wall_color_blue3.dds"},
        }
        self.assertTrue(bake_layers.wants_bake(ashton_blue))

        unused_detail = {
            "shader": "ksPerPixelMultiMap",
            "props": {"useDetail": 0.0},
            "textures": {"txDiffuse": "curb.dds", "txMaps": "curb_map.dds",
                         "txDetail": "wall_color_blue3.dds"},
        }
        self.assertFalse(bake_layers.wants_bake(unused_detail))

        maps_copy = {
            "shader": "ksPerPixelMultiMap",
            "props": {"useDetail": 1.0},
            "textures": {"txDiffuse": "curb.dds", "txMaps": "curb_map.dds",
                         "txDetail": "curb_map.dds"},
        }
        self.assertFalse(bake_layers.wants_bake(maps_copy))

    def test_two_stage_cutout_and_blend_strip_detail_alpha_and_remap_base(self):
        # Reproduce ks_nordschleife's grail_new (ksPerPixelMultiMap_AT, useDetail=1,
        # ksAlphaRef=0.075) and sand_brd (needs_blend=True) where AC detail textures
        # carry non-opaque alpha noise that gMotor's T0xT1 multiplies into pixel alpha.
        grail_diff = _rgba(16, 16, rgb=(0.4, 0.4, 0.4), alpha=0.25)
        grail_nm = _rgba(16, 16, rgb=(0.5, 0.5, 1.0), alpha=1.0)
        grail_nm[:, 0, 3] = 0.0   # 6.25% true slit cutout (< 0.075)
        grail_nm[:, 1, 3] = 0.40  # solid in AC (>= 0.075), would fail unremapped at 191/255
        # Spatially varying detail RGB (std >= 0.01 so it stays two-stage) with alpha < 0.75
        grail_det = _rgba(16, 16, rgb=(0.8, 0.8, 0.8), alpha=0.60)
        grail_det[:8, :, :3] = 0.65
        grail_det[:8, :, 3] = 0.90

        sand_diff = _rgba(16, 16, rgb=(0.5, 0.45, 0.35), alpha=1.0)
        sand_nm = _rgba(16, 16, rgb=(0.5, 0.5, 1.0), alpha=0.5)
        sand_nm[:8, :, 3] = 1.0
        sand_det = _rgba(16, 16, rgb=(0.7, 0.65, 0.6), alpha=0.13)
        sand_det[:8, :, :3] = 0.85

        opaque_diff = _rgba(16, 16, rgb=(0.5, 0.5, 0.5), alpha=0.5)
        opaque_det = _rgba(16, 16, rgb=(0.7, 0.7, 0.7), alpha=0.20)
        opaque_det[:8, :, :3] = 0.85

        images = {
            "grail.dds": grail_diff,
            "grail_NM.dds": grail_nm,
            "grail_detail.dds": grail_det,
            "sand.dds": sand_diff,
            "sand_NM.dds": sand_nm,
            "sand_det.dds": sand_det,
            "armco.dds": opaque_diff,
            "metal_det.dds": opaque_det,
        }

        def fake_dds_size(path):
            name = os.path.basename(path)
            if name in images:
                return (images[name].shape[1], images[name].shape[0])
            return (16, 16)

        def fake_to_rgba(path, tmp, w, h):
            name = os.path.basename(path)
            if name in images:
                src = images[name]
                if src.shape[0] == h and src.shape[1] == w:
                    return src.copy()
                ys = np.linspace(0, src.shape[0] - 1, h).astype(np.intp)
                xs = np.linspace(0, src.shape[1] - 1, w).astype(np.intp)
                return src[np.ix_(ys, xs)].copy()
            return _rgba(w, h)

        written_alphas = {}

        def fake_write_dds(stem, rgb, alpha, tex_dir, tmp, texconv, keep_coverage=None):
            fname = stem + ".dds"
            written_alphas[fname] = None if alpha is None else np.asarray(alpha).copy()
            h, w = rgb.shape[:2]
            out = np.empty((h, w, 4), dtype=np.float32)
            out[:, :, :3] = rgb
            out[:, :, 3] = 1.0 if alpha is None else alpha
            images[fname] = out
            with open(os.path.join(tex_dir, fname), "wb") as fh:
                fh.write(b"DDS ")
            return fname

        def fake_write_base(mat, det_name, tex_dir, tmp, cap, files, texconv):
            stem = bake_layers.fit_tex_stem(mat["rf2_material"], "_base")
            base = fake_to_rgba(os.path.join(tex_dir, mat["textures"]["txDiffuse"]), tmp, 16, 16)
            alpha = bake_layers.blend_alpha(mat, base, tex_dir, tmp, files, 16, 16)
            return fake_write_dds(stem, base[:, :, :3], alpha, tex_dir, tmp, texconv)

        with tempfile.TemporaryDirectory() as root:
            tex_dir = os.path.join(root, "textures")
            os.makedirs(tex_dir)
            for fname in list(images):
                with open(os.path.join(tex_dir, fname), "wb") as f:
                    f.write(b"DDS ")

            mmap = {
                "kn5": [],
                "texture_files": {k: k for k in images},
                "meshes": [
                    {
                        "mesh": "grail67",
                        "rf2_material": "grail_new",
                        "ac_material": "grail-new",
                        "material_key": "grail-new",
                        "shader": "ksPerPixelMultiMap_AT",
                        "alpha_test": True,
                        "transparent": False,
                        "needs_blend": True,
                        "render": True,
                        "upward": 0.0,
                        "flatness": 0.0,
                        "props": {"ksAlphaRef": 0.075, "useDetail": 1.0},
                        "textures": {
                            "txDiffuse": "grail.dds",
                            "txNormal": "grail_NM.dds",
                            "txDetail": "grail_detail.dds",
                        },
                    },
                    {
                        "mesh": "sand_border",
                        "rf2_material": "sand_brd",
                        "ac_material": "sand_brd",
                        "material_key": "sand_brd",
                        "shader": "ksPerPixelMultiMap_AT_NMDetail",
                        "alpha_test": False,
                        "transparent": True,
                        "needs_blend": True,
                        "render": True,
                        "upward": 1.0,
                        "flatness": 1.0,
                        "props": {"ksAlphaRef": 0.0, "useDetail": 1.0},
                        "textures": {
                            "txDiffuse": "sand.dds",
                            "txNormal": "sand_NM.dds",
                            "txDetail": "sand_det.dds",
                        },
                    },
                    {
                        "mesh": "armco_solid",
                        "rf2_material": "armco",
                        "ac_material": "armco",
                        "material_key": "armco",
                        "shader": "ksPerPixelMultiMap",
                        "alpha_test": False,
                        "transparent": False,
                        "needs_blend": False,
                        "render": True,
                        "upward": 0.0,
                        "flatness": 0.0,
                        "props": {"ksAlphaRef": 0.0, "useDetail": 1.0},
                        "textures": {
                            "txDiffuse": "armco.dds",
                            "txDetail": "metal_det.dds",
                        },
                    },
                ],
            }
            map_path = os.path.join(root, "material_map.json")
            with open(map_path, "w") as f:
                json.dump(mmap, f)

            with mock.patch.object(bake_layers, "dds_size", side_effect=fake_dds_size), \
                    mock.patch.object(bake_layers, "to_rgba", side_effect=fake_to_rgba), \
                    mock.patch.object(bake_layers, "write_dds", side_effect=fake_write_dds), \
                    mock.patch.object(bake_layers, "write_base", side_effect=fake_write_base), \
                    mock.patch.object(sys, "argv", ["bake_layers.py", root, "--jobs", "1"]):
                bake_layers.main()

            with open(map_path) as f:
                out = json.load(f)

            # 1. grail_new: two_stage detail is stripped to BC1 opaque (alpha=None)
            ts_grail = out["two_stage"]["grail_new"]
            self.assertNotEqual(ts_grail["detail"], "grail_detail.dds")
            self.assertIsNone(written_alphas[ts_grail["detail"]])
            # 2. grail_new: two_stage base uses the AC-19 -> 191 coverage-remapped texture
            self.assertEqual(out["alpha_ref"]["grail_new"], bake_layers.CUTOUT_REF)
            self.assertEqual(ts_grail["base"], out["cutout_tex"]["grail_new"])
            remapped_a = written_alphas[ts_grail["base"]]
            # Col 0 (0.0 < 0.075) stays cut out; col 1 (0.40 >= 0.075) is lifted >= 191/255
            self.assertTrue(np.all(remapped_a[:, 0] < bake_layers.CUTOUT_REF / 255.0))
            self.assertTrue(np.all(remapped_a[:, 1:] >= bake_layers.CUTOUT_REF / 255.0))
            # 3. sand_brd (alpha-blended two-stage): detail alpha stripped to opaque
            ts_sand = out["two_stage"]["sand_brd"]
            self.assertNotEqual(ts_sand["detail"], "sand_det.dds")
            self.assertIsNone(written_alphas[ts_sand["detail"]])
            # 4. Opaque two-stage armco: detail texture left untouched
            self.assertEqual(out["two_stage"]["armco"]["detail"], "metal_det.dds")

    def test_hard_cutout_ground_decal_promoted_from_blend_to_alpha_test(self):
        # Reproduce ks_nordschleife's whiteline (80% A=1, 12.5% A=0, 6.25% edge AA)
        # vs groove (soft 0..0.44 gradient) and graffiti (soft 40% mid-alpha gradient).
        wl = _rgba(16, 16, rgb=(0.95, 0.95, 0.95), alpha=1.0)
        wl[:, :2, 3] = 0.0   # 12.5% clear border
        wl[:, 2, 3] = 0.5    # 6.25% edge AA
        groove = _rgba(16, 16, rgb=(0.45, 0.45, 0.45), alpha=0.25)
        groove[:, :4, 3] = 0.0
        graffiti = _rgba(16, 16, rgb=(0.6, 0.6, 0.6), alpha=0.0)
        graffiti[:, :6, 3] = 0.4   # 37.5% mid-alpha gradient
        graffiti[:, 6:8, 3] = 1.0

        images = {
            "whiteline.dds": wl,
            "groove.dds": groove,
            "scritte1.dds": graffiti,
        }

        def fake_dds_size(path):
            name = os.path.basename(path)
            if name in images:
                return (images[name].shape[1], images[name].shape[0])
            return (16, 16)

        def fake_to_rgba(path, tmp, w, h):
            name = os.path.basename(path)
            if name in images:
                src = images[name]
                if src.shape[0] == h and src.shape[1] == w:
                    return src.copy()
                ys = np.linspace(0, src.shape[0] - 1, h).astype(np.intp)
                xs = np.linspace(0, src.shape[1] - 1, w).astype(np.intp)
                return src[np.ix_(ys, xs)].copy()
            return _rgba(w, h)

        def fake_write_dds(stem, rgb, alpha, tex_dir, tmp, texconv, keep_coverage=None):
            fname = stem + ".dds"
            h, w = rgb.shape[:2]
            out = np.empty((h, w, 4), dtype=np.float32)
            out[:, :, :3] = rgb
            out[:, :, 3] = 1.0 if alpha is None else alpha
            images[fname] = out
            with open(os.path.join(tex_dir, fname), "wb") as fh:
                fh.write(b"DDS ")
            return fname

        with tempfile.TemporaryDirectory() as root:
            tex_dir = os.path.join(root, "textures")
            os.makedirs(tex_dir)
            for fname in list(images):
                with open(os.path.join(tex_dir, fname), "wb") as f:
                    f.write(b"DDS ")

            mmap = {
                "kn5": [],
                "texture_files": {k: k for k in images},
                "meshes": [
                    {
                        "mesh": "WhiteLine5",
                        "rf2_material": "whiteline",
                        "ac_material": "whiteline",
                        "material_key": "whiteline",
                        "shader": "ksPerPixelReflection",
                        "decal": True,
                        "alpha_test": False,
                        "transparent": True,
                        "needs_blend": True,
                        "render": True,
                        "upward": 1.0,
                        "flatness": 1.0,
                        "props": {"ksAlphaRef": 0.0},
                        "textures": {"txDiffuse": "whiteline.dds"},
                    },
                    {
                        "mesh": "groove6",
                        "rf2_material": "groove",
                        "ac_material": "groove",
                        "material_key": "groove",
                        "shader": "ksPerPixelAlpha",
                        "decal": True,
                        "alpha_test": False,
                        "transparent": True,
                        "needs_blend": True,
                        "render": True,
                        "upward": 1.0,
                        "flatness": 1.0,
                        "props": {"ksAlphaRef": 0.0},
                        "textures": {"txDiffuse": "groove.dds"},
                    },
                    {
                        "mesh": "graffiti021",
                        "rf2_material": "graffiti1",
                        "ac_material": "graffiti1",
                        "material_key": "graffiti1",
                        "shader": "ksPerPixelNM_UVMult",
                        "decal": True,
                        "alpha_test": False,
                        "transparent": True,
                        "needs_blend": True,
                        "render": True,
                        "upward": 1.0,
                        "flatness": 1.0,
                        "props": {"ksAlphaRef": 0.0},
                        "textures": {"txDiffuse": "scritte1.dds"},
                    },
                ],
            }
            map_path = os.path.join(root, "material_map.json")
            with open(map_path, "w") as f:
                json.dump(mmap, f)

            with mock.patch.object(bake_layers, "dds_size", side_effect=fake_dds_size), \
                    mock.patch.object(bake_layers, "to_rgba", side_effect=fake_to_rgba), \
                    mock.patch.object(bake_layers, "write_dds", side_effect=fake_write_dds), \
                    mock.patch.object(sys, "argv", ["bake_layers.py", root, "--jobs", "1"]):
                bake_layers.main()

            with open(map_path) as f:
                out = json.load(f)

            by_mat = {m["rf2_material"]: m for m in out["meshes"]}
            # Hard-edged whiteline promoted to opaque alpha-test pass and capped into albedo band
            self.assertTrue(by_mat["whiteline"]["alpha_test"])
            self.assertFalse(by_mat["whiteline"]["needs_blend"])
            self.assertEqual(out["alpha_ref"]["whiteline"], bake_layers.CUTOUT_REF)
            self.assertIn("whiteline", out["cutout_tex"])
            self.assertIn("whiteline", out["dim_scale"])
            self.assertLess(out["dim_scale"]["whiteline"], 0.65)
            # Soft gradient groove and graffiti stay alpha-blended
            self.assertFalse(by_mat["groove"]["alpha_test"])
            self.assertTrue(by_mat["groove"]["needs_blend"])
            self.assertNotIn("groove", out["alpha_ref"])
            self.assertFalse(by_mat["graffiti1"]["alpha_test"])
            self.assertTrue(by_mat["graffiti1"]["needs_blend"])
            self.assertNotIn("graffiti1", out["alpha_ref"])

        grainy_nmdetail = {
            "shader": "ksPerPixelMultiMap_NMDetail",
            "props": {"useDetail": 1.0},
            "textures": {"txDiffuse": "sand_trap.dds", "txMaps": "sand_map.dds",
                         "txDetail": "gravel.dds"},
        }
        self.assertTrue(bake_layers.wants_bake(grainy_nmdetail))
        # Non-flat grainy detail returns None from bake_multimap_tint so it stays two-stage.
        grainy = _rgba(16, 16, rgb=(0.5, 0.5, 0.5), alpha=1.0)
        grainy[:8, :, :3] = 0.7
        grainy[8:, :, :3] = 0.3
        with mock.patch.object(bake_layers, "dds_size", return_value=(16, 16)), \
                mock.patch.object(bake_layers, "to_rgba", return_value=grainy):
            self.assertIsNone(
                bake_layers.bake_multimap_tint(grainy_nmdetail, "gravel.dds", ".", ".", 2048, {}, "texconv")
            )

    def test_zero_alpha_groove_and_ksperpixel_alpha_and_stacked_overlays(self):
        import struct
        import types
        import gmt_dedup
        import mesh_coarsen
        import road_smooth

        # 1. CURB surface mapping & alpha=0 hiding / groove.ini MIN
        self.assertEqual(convert_track.SURFACE_MAP.get("CURB"), "rmbl")
        self.assertIn("alpha", convert_track.CARRIED_PROPS)
        with tempfile.TemporaryDirectory() as root:
            data_dir = os.path.join(root, "data")
            os.makedirs(data_dir)
            with open(os.path.join(data_dir, "groove.ini"), "w", encoding="utf-8") as f:
                f.write("[GROOVE_0]\nNAME=DARKGROOVE\nMIN=0.4\n[GROOVE_1]\nNAME=GROOVE1\nMIN=0\n")
            gmins = convert_track.load_groove_mins(root)
            self.assertAlmostEqual(gmins["darkgroove"], 0.4)
            self.assertAlmostEqual(gmins["groove1"], 0.0)
            _m = lambda sh, pr: types.SimpleNamespace(shader=sh, props=pr)
            self.assertTrue(convert_track.is_invisible_alpha_material(
                _m("ksPerPixelAlpha", {"alpha": 0.0}), "GROOVE1", gmins))
            self.assertFalse(convert_track.is_invisible_alpha_material(
                _m("ksPerPixelAlpha", {"alpha": 0.0}), "DARKGROOVE", gmins))
            self.assertFalse(convert_track.is_invisible_alpha_material(
                _m("ksPerPixelAlpha", {"alpha": 0.3}), "DARKGROOVE", gmins))

        # 2. ksPerPixelAlpha opacity scalar extraction
        self.assertAlmostEqual(
            bake_layers.ksperpixel_alpha_scale({
                "render": True, "shader": "ksPerPixelAlpha",
                "props": {"alpha": 0.3},
            }),
            0.3,
        )
        self.assertIsNone(bake_layers.ksperpixel_alpha_scale({
            "render": True, "shader": "ksPerPixelAlpha",
            "props": {"alpha": 1.0},
        }))

        # 3. Flat blended overlay qualification, stacking order, and bisection
        groove = {
            "mesh": "DARKGROOVE", "ac_material": "DARK_GROOVES",
            "rf2_material": "DARK_GROOVES", "render": True, "physical": False,
            "backdrop": False, "needs_blend": True, "alpha_test": False,
            "upward": 1.0, "lod_in": 0.0, "lod_out": 0.0,
        }
        skid = dict(groove, mesh="SKIDS_SUB1", ac_material="SKIDS05", rf2_material="SKIDS05")
        crack = dict(groove, mesh="pPlane6216", ac_material="CRACK01", rf2_material="CRACK01")
        moss = dict(groove, mesh="pPlane6224_SUB4", ac_material="MOSS02",
                    rf2_material="MOSS02", needs_blend=False, alpha_test=True)
        river = dict(groove, mesh="WATER_01", ac_material="RIVERWATER", rf2_material="RIVERWATER")
        self.assertTrue(mesh_coarsen.is_flat_blended_overlay(groove))
        self.assertTrue(mesh_coarsen.is_flat_blended_overlay(moss, gradients={"MOSS02"}))
        self.assertFalse(mesh_coarsen.is_flat_blended_overlay(moss, cutout={"MOSS02"}))
        self.assertFalse(mesh_coarsen.is_flat_blended_overlay(river))
        self.assertLess(
            mesh_coarsen.overlay_layer_priority(groove),
            mesh_coarsen.overlay_layer_priority(crack),
        )
        self.assertLess(
            mesh_coarsen.overlay_layer_priority(crack),
            mesh_coarsen.overlay_layer_priority(skid),
        )
        self.assertLess(
            mesh_coarsen.overlay_layer_priority(skid),
            mesh_coarsen.overlay_layer_priority(moss),
        )
        verts = [(10.0, 10.0, 0.0), (20.0, 10.0, 0.0), (20.0, 20.0, 0.0),
                 (300.0, 10.0, 0.0), (310.0, 10.0, 0.0), (310.0, 20.0, 0.0)]
        uvs = [(0.0, 0.0)] * 6
        faces = [(0, 1, 2), (3, 4, 5)]
        norms = [(0.0, 0.0, 1.0)] * 6
        chunks = mesh_coarsen.split_overlay_tile_layers(
            [(verts, uvs, faces, norms, "groove"), (verts, uvs, faces, norms, "skid")],
            max_tris=2,
        )
        self.assertEqual(len(chunks), 2)
        for ch in chunks:
            self.assertEqual([layer[4] for layer in ch], ["groove", "skid"])

        # 4. Road smoothing skips steep curbs and rendered patches overlapping visual road
        def _write_grid_rf2_gmt(path, mat_name, y_fn):
            xs = [float(i) for i in range(6)]
            zs = [float(j) for j in range(6)]
            vs = [(x, float(y_fn(x, z)), z) for z in zs for x in xs]
            tris = []
            for j in range(5):
                for i in range(5):
                    a = j * 6 + i
                    tris.extend((a, a + 1, a + 7, a, a + 7, a + 6))
            vcount, tcount = len(vs), len(tris)
            out = bytearray(gmt_dedup.RF2_HEADER_SIZE)
            struct.pack_into("<I", out, 4, 0x04000020)
            ys = [p[1] for p in vs]
            struct.pack_into("<3f", out, 0x0C8, min(xs), min(ys), min(zs))
            struct.pack_into("<3f", out, 0x0D4, max(xs), max(ys), max(zs))
            out[0x1BC:0x1CC] = gmt_dedup.RF2_GMT_MAGIC
            moff = len(out)
            mesh = bytearray(gmt_dedup.RF2_MESH_SIZE)
            struct.pack_into("<10I", mesh, 0, 0x20004011, vcount, 0, tcount, 0, 0, 0, 0, 0, 0)
            out.extend(mesh)
            voff = len(out)
            for x, y, z in vs:
                v = bytearray(gmt_dedup.RF2_VERTEX_SIZE)
                struct.pack_into("<6fI", v, 0, x, y, z, 0.0, 1.0, 0.0, 0xFFFFFFFF)
                out.extend(v)
            toff = len(out)
            out.extend(struct.pack("<%dH" % tcount, *tris))
            mat_off = len(out)
            out.extend(struct.pack("<I", 1))
            mat = bytearray(260)
            enc = mat_name.encode("ascii")[:63]
            mat[0:len(enc)] = enc
            out.extend(mat)
            struct.pack_into("<I", out, 0, mat_off - 4)
            struct.pack_into("<12I", out, 0x13C,
                             vcount, voff - 4, tcount, toff - 4,
                             1, moff - 4, 0, 0, 0, 0, 0, 0)
            with open(path, "wb") as f:
                f.write(out)

        with tempfile.TemporaryDirectory() as root:
            noisy = lambda x, z, b=0.0: b + (0.04 if (int(x) == 2 and int(z) == 2) else 0.0)
            p_phys = os.path.join(root, "1ROAD.gmt")
            p_vis = os.path.join(root, "vis_road.gmt")
            p_patch = os.path.join(root, "3ROAD.gmt")
            p_steep = os.path.join(root, "2CURB.gmt")
            _write_grid_rf2_gmt(p_phys, "road_1", lambda x, z: noisy(x, z, 0.0))
            _write_grid_rf2_gmt(p_vis, "ASPHALT01", lambda x, z: noisy(x, z, 0.0))
            _write_grid_rf2_gmt(p_patch, "road_ASPHALT04", lambda x, z: noisy(x, z, 0.005))
            _write_grid_rf2_gmt(p_steep, "road_CURB", lambda x, z: noisy(x, z, 0.0))
            y_patch_before = road_smooth._read_rf2_gmt_geom(p_patch)[3][:, 1].copy()
            y_steep_before = road_smooth._read_rf2_gmt_geom(p_steep)[3][:, 1].copy()
            exported = [
                {"id": "0:0", "mesh": "1ROAD", "gmt": "1ROAD.gmt", "physical": True, "render": False},
                {"id": "0:1", "mesh": "vis_road", "gmt": "vis_road.gmt", "physical": False, "render": True},
                {"id": "0:2", "mesh": "3ROAD", "gmt": "3ROAD.gmt", "physical": True, "render": True},
                {"id": "0:3", "mesh": "2CURB", "gmt": "2CURB.gmt", "physical": True, "render": True},
            ]
            mdata = {"meshes": [
                {"id": "0:0", "mesh": "1ROAD", "rf2_material": "road_1", "upward": 1.0},
                {"id": "0:1", "mesh": "vis_road", "rf2_material": "ASPHALT01", "upward": 1.0},
                {"id": "0:2", "mesh": "3ROAD", "rf2_material": "road_ASPHALT04", "upward": 1.0},
                {"id": "0:3", "mesh": "2CURB", "rf2_material": "road_CURB", "upward": 0.2},
            ]}
            st = road_smooth.smooth_staged_road_gmts(root, exported, mdata=mdata, sigma=2.0)
            self.assertEqual(st["meshes"], 1)
            self.assertLess(float(road_smooth._read_rf2_gmt_geom(p_phys)[3][:, 1].max()), 0.035)
            self.assertTrue(np.allclose(road_smooth._read_rf2_gmt_geom(p_patch)[3][:, 1], y_patch_before))
            self.assertTrue(np.allclose(road_smooth._read_rf2_gmt_geom(p_steep)[3][:, 1], y_steep_before))

    def test_split_double_sided_faces_preserves_back_side_and_drops_exact_dups(self):
        import mesh_coarsen

        verts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
        uvs = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        norms = [(0.0, 0.0, 1.0)] * 4
        single_faces = [(0, 1, 2), (1, 3, 2)]
        ov, ouv, of, on = mesh_coarsen.split_double_sided_faces(verts, uvs, single_faces, norms)
        self.assertIs(ov, verts)
        self.assertEqual(of, single_faces)

        ds_faces = [
            (0, 1, 2), (1, 3, 2),  # front
            (2, 3, 1), (2, 1, 0),  # back (opposite winding, shared indices)
            (1, 2, 0),             # exact same-winding cyclic dup -> drop
            (0, 0, 1),             # degenerate -> drop
        ]
        ov, ouv, of, on = mesh_coarsen.split_double_sided_faces(verts, uvs, ds_faces, norms)
        self.assertEqual(len(ov), 8)
        self.assertEqual(len(ouv), 8)
        self.assertEqual(len(on), 8)
        self.assertEqual(len(of), 4)
        self.assertEqual(of[:2], [(0, 1, 2), (1, 3, 2)])
        self.assertTrue(all(vi >= 4 for f in of[2:] for vi in f))
        tri_keys = [tuple(sorted(f)) for f in of]
        self.assertEqual(len(tri_keys), len(set(tri_keys)))
        for bi, (a, b, c) in enumerate(of[2:]):
            orig = ds_faces[2 + bi]
            for ci, oi in zip((a, b, c), orig):
                self.assertEqual(ov[ci], verts[oi])
                self.assertEqual(ouv[ci], uvs[oi])
                self.assertEqual(on[ci], norms[oi])

    def test_rf2_aiw_side_road_suppression_right_perp_and_start_grid_lanes(self):
        import convert_track
        import make_aiw

        # 1. rF2 RIGHT perpendicular (+fz, -fx) and face_out heading match LochDrummond/Joesville
        self.assertEqual(make_aiw.rf2_right_xz(1.0, 0.0), (0.0, -1.0))
        self.assertEqual(make_aiw.rf2_right_xz(0.0, 1.0), (1.0, 0.0))

        # 2. Paved surface filter excludes side roads, driveways, dust, drain, parking
        surf = {
            "ROAD": {"valid": True, "friction": 0.97},
            "COBBLES": {"valid": True, "friction": 0.95},
            "MANSIONROAD": {"valid": True, "friction": 0.96},
            "DRIVEWAY": {"valid": True, "friction": 0.93},
            "GASROAD": {"valid": True, "friction": 0.92},
            "DUST": {"valid": True, "friction": 0.80},
            "DRAIN": {"valid": True, "friction": 0.90},
        }
        self.assertEqual(
            make_aiw.paved_surface_keys(surf, convert_track.key_stem),
            {"ROAD", "COBBLES"},
        )

        # 3. Side-road spike suppression eliminates 25 m side-road mouth (4.5 -> 20.0 -> 4.5 m)
        widths = [4.5] * 80
        for i in range(35, 41):  # 6 wps * 4.5m = 27m side road mouth (like PCH)
            widths[i] = 20.0
        cleaned = make_aiw.suppress_side_road_spikes(widths, max_above_median=1.0, closed=False)
        self.assertLessEqual(max(cleaned), 5.55)
        self.assertGreaterEqual(min(cleaned), 4.45)

        # 4. 2-1-2 start grid (like Battenbergring): LEFT <= FASTEST <= RIGHT non-crossing
        #    and FASTEST stays centered during launch even if racing line wants +2.0 m right
        wps = [(float(i * 5), 0.0, 0.0, 4.0) for i in range(60)]
        wp_meta = [{
            "perp": (0.0, 0.0, -1.0), "normal": (0.0, 1.0, 0.0),
            "road_l": 4.0, "road_r": 4.0, "far_l": 5.0, "far_r": 5.0,
            "coll_l": 5.0, "coll_r": 5.0, "dry_lat": 2.0, "lo_env": -2.5, "hi_env": 2.5,
        } for _ in range(60)]
        # Facing +X, driver's RIGHT is -Z, LEFT is +Z!
        starts = [
            ((50.0, 0.0, +2.2), 0.0, "AC_START_0"),  # left (-2.2m along RIGHT)
            ((50.0, 0.0, -2.2), 0.0, "AC_START_1"),  # right (+2.2m along RIGHT)
            ((40.0, 0.0,  0.0), 0.0, "AC_START_2"),  # center
            ((30.0, 0.0, +2.2), 0.0, "AC_START_3"),  # left
            ((30.0, 0.0, -2.2), 0.0, "AC_START_4"),  # right
        ]
        paths, anchor = make_aiw.start_grid_path_offsets(wps, starts, wp_meta=wp_meta)
        self.assertEqual(anchor, 10)
        # At launch anchor (wp 10), FASTEST is centered (~0.0), LEFT <= -1.8, RIGHT >= +1.8
        f0, l0, r0 = paths[10]
        self.assertAlmostEqual(f0, 0.0, delta=0.1)
        self.assertLessEqual(l0, -1.8)
        self.assertGreaterEqual(r0, 1.8)
        # Strict non-crossing invariant across entire lap
        for f, l, r in paths:
            self.assertLessEqual(l, f + 1e-6)
            self.assertLessEqual(f, r + 1e-6)

        # 5. Exact 3D WallProbe ignores a steep cliff underneath a bridge deck
        #    while still hitting the actual bridge parapet at x = +4.5 m.
        buf = make_aiw.TriangleBuffer()
        # Bridge deck at y = 0.0, real vertical parapet wall at x = +4.5 m (y = 0..1.5)
        buf.extend(np.array([
            [4.5, -5.0, 4.5, 5.0, 4.5, 5.0, 0.0, 0.0, 1.5],
            [4.5, -5.0, 4.5, 5.0, 4.5, -5.0, 0.0, 1.5, 1.5],
            # Steep coastal cliff triangle passing UNDER the bridge at x = 1.0 m (y = -8 m)
            # and rising up to y = +2.0 m only far out at x = 10.0 m
            [1.0, -5.0, 1.0, 5.0, 10.0, 0.0, -8.0, -8.0, 2.0],
        ], dtype=np.float64).ravel())
        wp_probe = make_aiw.WallProbe(buf, cell=8.0)
        hit_d = wp_probe.raycast(0.0, 0.0, 0.0, 1.0, 0.0, max_dist=15.0)
        self.assertAlmostEqual(hit_d, 4.5, delta=0.05)

        # 6. Duplicate [SURFACE_N] headers in surfaces.ini (e.g. Battenbergring's
        #    two [SURFACE_8] blocks for PATCH and PITLANE) both survive load_surfaces.
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "data"))
            with open(os.path.join(root, "data", "surfaces.ini"), "w", encoding="utf-8") as f:
                f.write(
                    "[SURFACE_8]\nKEY=PATCH\nFRICTION=0.99\nIS_VALID_TRACK=1\nIS_PITLANE=0\n"
                    "[SURFACE_8]\nKEY=PITLANE\nFRICTION=0.99\nIS_VALID_TRACK=1\nIS_PITLANE=1\n"
                )
            loaded = convert_track.load_surfaces(root, ac_root=root)
            self.assertIn("PATCH", loaded)
            self.assertIn("PITLANE", loaded)
            self.assertTrue(loaded["PATCH"]["valid"])
            self.assertIn("PATCH", make_aiw.paved_surface_keys(loaded, convert_track.key_stem))

        # 7. 2-row staggered parallel pit lane stays smooth and clear of main track.
        class _PitGround:
            def on_road(self, x, z):
                return -12.0 <= x <= 5.0 and -20.0 <= z <= 120.0
            def height(self, x, z, fb):
                return fb

        main_wps = [(0.0, 0.0, float(z), 3.9) for z in range(-20, 120, 5)]
        staggered_pits = (
            [((-9.5, 0.0, float(i * 5)), 0.0, "AC_PIT_%d" % i) for i in range(10)]
            + [((-7.0, 0.0, float(i * 5)), 0.0, "AC_PIT_%d" % (10 + i)) for i in range(10)]
        )
        pl = make_aiw.pitlane_from_ac(staggered_pits, main_wps, _PitGround())
        self.assertIsNotNone(pl)
        lane_xs = [pt[0] for pt in pl["lane"]]
        self.assertLess(max(lane_xs) - min(lane_xs), 0.05)
        self.assertLessEqual(max(lane_xs), -4.4)


if __name__ == "__main__":
    unittest.main()
