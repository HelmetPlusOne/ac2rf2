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


if __name__ == "__main__":
    unittest.main()
