"""AC track -> rFactor 2 converter, stage 1.

Reads an Assetto Corsa track folder and produces the rF2 side of everything
that is not mesh geometry: surface mapping, terrain definition, scene file,
track database, extracted textures, and a mapping file for the Blender stage.

Geometry export itself needs Traveller's io_rf2_gmt addon in Blender.
"""
import os
import re
import sys
import json
import hashlib
import argparse
import configparser
import shutil
import steam_paths
import struct
from collections import OrderedDict, defaultdict

from kn5 import KN5, embedded_textures

# AC surface key -> rF2 TDF material prefix. The rF2 terrain definition matches
# the FIRST PART of a material name, so the prefix is what selects the surface.
SURFACE_MAP = {
    "ROAD": "road",
    "KERB": "rmbl",
    "CURB": "rmbl",
    "GRASS": "gras",
    "SAND": "grvl",
    "GRAVEL": "grvl",
    "DIRT": "dstg",
    "WALL": "wall",
    "CONCRETE": "cem",
    "TYREWALL": "twal",
    "GUARDRAIL": "grdr",
    "SAFER": "safer",
}
# AC names its functional markers with an AC_ prefix: grid slots, pit stalls,
# timing gates, audio emitters. They carry real geometry, often a small box,
# and are never meant to be drawn.
DEFAULT_PREFIX = "road"
DIGIT_PREFIX = re.compile(r"^(\d+)(.*)$")



# Alpha blending costs correct depth sorting, so it is only worth paying where
# a texture is genuinely see-through. A distant backdrop is a mostly opaque
# panel with a soft edge: blend it and it paints over the trees in front of it.
# A backdrop is mostly opaque but its sky region must still be see-through,
# so the test is whether a real portion of the texture is transparent.
MIN_TRANSPARENT_PCT = 5.0
# A transparent panel this large is a painted horizon backdrop. It cannot be
# depth sorted against the scene, so it always paints over the trees. rF2
# draws its own sky, so the panel is dropped rather than drawn wrongly.
BACKDROP_RADIUS = 1000.0
# ...unless it lies along the lap. AC tracks mark their rubber as decals, but
# Lapwerks lays its rubber marks, patches and cracks as plain blended meshes,
# and rubber that follows the whole lap is as big as any horizon. Filed as a
# backdrop it was drawn opaque: near-black strips down the racing line. Every
# real backdrop on seven tracks has at most 36% of itself within LAP_REACH of
# the racing line (Nagao's flat tree wall beside the road); those overlays 100%.
ALONG_LAP = 0.75
LAP_REACH = 25.0
# Real images rather than DDS; see texture_filenames.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff")


def texture_alpha_stats(kn5_paths, sizes_out=None):
    """Percentage of each embedded DXT5 texture that is fully opaque.

    When ``sizes_out`` is provided, also records each embedded texture's byte
    length keyed by lowercased texture name (matching ``extract_textures``
    overwrite order) so CSP external textures can replace tiny embedded stubs
    in-place without duplicating large files.
    """
    stats = {}
    for path in kn5_paths:
        if not os.path.exists(path):
            continue
        for name, blob in embedded_textures(path):
            stats[name] = opaque_percent(blob)
            if sizes_out is not None:
                sizes_out[name.lower()] = len(blob)
    return stats


def opaque_percent(blob):
    """100 means no transparency anywhere; None if we cannot tell."""
    if len(blob) < 132 or blob[:4] != b"DDS " or blob[84:88] != b"DXT5":
        return None
    import numpy as np
    h, w = struct.unpack_from("<II", blob, 12)
    blocks = max(1, (w + 3) // 4) * max(1, (h + 3) // 4)
    # Every block of the full-size image. This used to stop after 60,000,
    # which is under half of Imola's 2048 x 1024 grandstand atlas (85
    # meshes): opaque that far, 18.5% see-through as a whole, so it was drawn
    # solid. The answer changes sides of MIN_TRANSPARENT_PCT on four of 79
    # tracks (Imola, Mugello, Abu Dhabi, Nurburgring) and on none of the
    # seven built so far; every texture of up to 60,000 blocks reads the same.
    raw = np.frombuffer(blob, np.uint8)
    a1 = raw[129:129 + blocks * 16:16]          # each block's two alpha
    a0 = raw[128:128 + blocks * 16:16][:len(a1)]   # endpoints, 16 bytes apart
    if not len(a1):
        return None
    opaque = int(np.count_nonzero((a0 >= 250) & (a1 >= 250)))
    return 100.0 * opaque / len(a1)



REACTIONS = [
    "Reaction=tiresmoke Tex=SMOKETire.tga Max=1024 Scale=(0.5,0.5,0.5) "
    "Growth=(2.5,2.0,2.0) ASDEnvelope=(0.1,0.7,3.8) Suspension=0.98 "
    "DestBlend=InvSrcAlpha SrcBlend=SrcAlpha",
    "Reaction=skid Tex=skidhard.tga Max=2500 Pixel=NoReduceDetail "
    "Particle=Plane+Deformable+SingleSided DestBlend=InvSrcAlpha SrcBlend=SrcAlpha",
    "Reaction=wetskid Tex=skidwet.tga Max=1024 Duration=0.40 Pixel=NoReduceDetail "
    "Particle=Plane+Deformable+SingleSided DestBlend=One SrcBlend=SrcAlpha",
]

LOOSE = [
    "Reaction=spark Tex=spark.tga Max=256 Duration=0.6 Scale=(.08,.05,.05) "
    "Particle=Plane+Deformable DestBlend=InvSrcAlpha SrcBlend=SrcAlpha "
    "Shader=AlphaChannel+NoShade",
    "Reaction=whitesmoke Tex=smokewhite.tga Max=256 Scale=(1.0,1.0,1.0) "
    "Growth=(2.5,2.0,2.0) ASDEnvelope=(1.0,1.2,3.3) DriftMult=0.15 "
    "Suspension=0.999 DestBlend=InvSrcAlpha SrcBlend=SrcAlpha",
    "Reaction=blacksmoke Tex=smokeblack.tga Max=1024 Scale=(1.5,1.5,1.5) "
    "Growth=(2.0,2.0,2.0) ASDEnvelope=(0.5,3.8,1.2) DriftMult=0.3 "
    "Suspension=0.99 DestBlend=Zero SrcBlend=SrcAlpha",
    "Reaction=wallskid Tex=skidwall.tga Max=128 Scale=(3.25,1.10,1.0) "
    "Pixel=NoReduceDetail Particle=Plane+Deformable+SingleSided "
    "DestBlend=InvSrcAlpha SrcBlend=SrcAlpha",
]



NEW_BLOCK_NOTE = """
// %s: AC calls this drivable, and rF2's own file only lists it among the
// barriers, which define no grip at all.
"""


def patch_tdf(template, grip, drivable=()):
    """Copy rF2's terrain file, swapping Dry/Wet grip for surfaces we use.

    Blocks are delimited by [FEEDBACK] and name their surfaces on a Materials
    line, which may list several comma separated names. Values may be numbers
    or references to names defined in [TRACKVARS], so both forms are replaced.

    Some of rF2's own blocks define no grip at all, because they describe
    things you hit rather than drive on: cem shares a line with wall and cmwl.
    AC calls its concrete IS_VALID_TRACK with a friction of 0.965, so sending
    it there left a drivable surface with no grip whatsoever -- which is what
    the concrete outside the corkscrew felt like. Any surface AC says is
    drivable gets a block of its own, taken off the barrier line first so
    there is no question which one matches.
    """
    with open(template, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    chunks = re.split(r"(?m)^(?=\[FEEDBACK\])", text)
    value = re.compile(r"(Dry|Wet)=([A-Za-z_][A-Za-z0-9_]*|[\d.]+)")
    applied = {}
    out = []
    for chunk in chunks:
        m = re.search(r"(?m)^Materials=(.+)$", chunk)
        if m:
            names = [n.strip().lower() for n in m.group(1).split(",")]
            hit = next((p for p in grip if p.lower() in names), None)
            if hit is not None:
                dry = grip[hit]

                def swap(mo, d=dry):
                    return "%s=%.3f" % (mo.group(1),
                                        d if mo.group(1) == "Dry" else d * 0.85)

                new_chunk, n = value.subn(swap, chunk)
                if n:
                    applied[hit] = dry
                    chunk = new_chunk
        out.append(chunk)

    stranded = [p for p in drivable if p not in applied and p in grip]
    if stranded:
        # Take the name off whatever gripless block claimed it.
        for i, chunk in enumerate(out):
            m = re.search(r"(?m)^Materials=(.+)$", chunk)
            if not m:
                continue
            names = [n.strip() for n in m.group(1).split(",")]
            keep = [n for n in names if n.lower() not in stranded]
            # If the stranded name was the only one there, the block really is
            # that surface's and stripping it would leave an empty line.
            if keep and len(keep) != len(names):
                out[i] = chunk.replace(m.group(0), "Materials=" + ",".join(keep))
        # Clone the road block, which is the one that describes a surface you
        # drive on, and give each stranded surface its own.
        road = next((c for c in out
                     if re.search(r"(?m)^Materials=road\s*$", c)), None)
        for prefix in stranded:
            if road is None:
                break
            block = value.sub(
                lambda mo, d=grip[prefix]: "%s=%.3f" % (
                    mo.group(1), d if mo.group(1) == "Dry" else d * 0.85), road)
            block = re.sub(r"(?m)^Materials=road\s*$",
                           "Materials=" + prefix, block)
            out.append(NEW_BLOCK_NOTE % prefix + block)
            applied[prefix] = grip[prefix]
    return "".join(out), applied



# GMT texture records store a 64-byte ASCII filename and Blender IDs cap at 63
# chars (io_rf2_gmt_release truncates texture names at 62 chars, chopping off
# ".dds" and causing rF2 "Error loading texture ..."). Capping every
# texture filename (including extension) to 58 chars keeps room for Blender's
# ".001" suffixes and GMT's 64-byte buffer.
MAX_TEX_FILENAME = 58


def fit_tex_stem(stem, suffix="", ext=".dds", max_len=MAX_TEX_FILENAME):
    """Shorten stem+suffix deterministically so stem+suffix+ext <= max_len.

    Preserves the trailing suffix (e.g. _baked, _base, _a102, _d80) so later
    stages that match suffixes continue to work while keeping names unique.
    """
    full = stem + suffix
    limit = max_len - len(ext)
    if len(full) <= limit:
        return full
    digest = hashlib.sha1(full.casefold().encode("utf-8")).hexdigest()[:8]
    keep = limit - len(suffix) - 9  # "_" + 8-char hash + suffix
    if keep >= 1:
        prefix = stem[:keep].rstrip("_") or "tex"
        return "%s_%s%s" % (prefix, digest, suffix)
    return "tex_%s%s" % (digest, suffix[:max(0, limit - 12)])


def texture_filenames(names):
    """Map each AC texture name to a unique, safe filename on disk.

    Sanitising alone is not enough: Laguna Seca ships both
    "laguna_seca_terrain_4k.dds" and "laguna-seca-terrain-4k.dds", which
    collapse onto the same name and silently overwrite each other.

    Images AC loads as they are (PNG, JPEG, BMP, GIF) get a .dds name, so
    fix_textures re-encodes them like an image hidden behind a .dds name: block
    compressed with a full mip chain. Left as PNG they had no mips, so a
    track's distant tarmac kept every light stone as a sharp dot
    (td_helvetic_national_circuit: all 82 textures PNG), and every later step
    that reads DDS skipped them, tree cut-outs included.
    """
    out, taken = {}, set()
    for name in names:
        base, ext = os.path.splitext(name)
        if ext.lower() in IMAGE_EXTENSIONS:
            ext = ".dds"
        clean = safe(base)
        if clean.upper() in {"NULL", "NONE", "NIL", "EMPTY"}:
            clean = "tex_" + clean.lower()
        cand = fit_tex_stem(clean, ext=ext) + ext
        if cand.lower() in taken:
            i = 2
            while (fit_tex_stem(clean, "_%d" % i, ext=ext) + ext).lower() in taken:
                i += 1
            cand = fit_tex_stem(clean, "_%d" % i, ext=ext) + ext
        taken.add(cand.lower())
        out[name] = cand
    return out



# The level is not always a suffix. Laguna's trunks are trunk3d_DHI_001,
# trunk3d_DMID_001, trunk3d_DLOW_001 -- the level sits in the middle, between
# the group letter and the instance number. Anchoring this at the end of the
# name caught trunk3d_B_HI003 and missed every one of those, which left three
# trunks stacked in the same place.
LOD_TOKEN = re.compile(r"(?i)(LOD-FULL|LOD-FAR|MID|HI|LOW)")


def mesh_centre(node):
    """Rough middle of a mesh, for telling detail levels from separate objects."""
    if not getattr(node, "verts", None):
        return None
    n = len(node.verts)
    return [sum(v[i] for v in node.verts) / n for i in range(3)]


def world_points(node, samples=300):
    """A sample of this mesh's triangle centroids, in world space.

    AC stores a node's matrix for row vectors with the translation in the last
    row, and a node inherits its parents', so the product runs child first.
    Getting that backwards leaves every instanced prop sitting at the origin,
    where all 66 pit lane cones look perfectly coplanar with each other and
    the whole measurement is worthless.
    """
    idx, verts = node.indices, node.verts
    total = (node.index_count or 0) // 3
    if not total or not verts or not idx:
        return None
    m = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
         [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    n = node
    while n is not None:
        if n.matrix and len(n.matrix) == 16:
            b = [n.matrix[i * 4:(i + 1) * 4] for i in range(4)]
            m = [[sum(m[r][k] * b[k][c] for k in range(4))
                  for c in range(4)] for r in range(4)]
        n = n.parent
    step = max(1, total // samples)
    out = []
    for t in range(0, total, step):
        try:
            p0, p1, p2 = (verts[idx[t * 3]], verts[idx[t * 3 + 1]],
                          verts[idx[t * 3 + 2]])
        except (IndexError, ValueError):
            continue
        cx = (p0[0] + p1[0] + p2[0]) / 3.0
        cy = (p0[1] + p1[1] + p2[1]) / 3.0
        cz = (p0[2] + p1[2] + p2[2]) / 3.0
        out.append((cx * m[0][0] + cy * m[1][0] + cz * m[2][0] + m[3][0],
                    cx * m[0][1] + cy * m[1][1] + cz * m[2][1] + m[3][1],
                    cx * m[0][2] + cy * m[1][2] + cz * m[2][2] + m[3][2]))
    return out or None


def lap_share(points, line_pts, reach=LAP_REACH):
    """Share of world points within reach metres of the racing line (ground plane)."""
    if not points or not line_pts:
        return 0.0
    cells = defaultdict(list)
    for q in line_pts:
        cells[(int(q[0] // reach), int(q[2] // reach))].append(q)
    close = 0
    for x, _y, z in points:
        cx, cz = int(x // reach), int(z // reach)
        if any((q[0] - x) ** 2 + (q[2] - z) ** 2 <= reach * reach
               for i in (-1, 0, 1) for j in (-1, 0, 1)
               for q in cells.get((cx + i, cz + j), ())):
            close += 1
    return close / float(len(points))


def drop_coplanar_duplicates(rows, points, gap=0.01):
    """Stop drawing a surface another copy of itself already covers.

    AC ships a low and a high detail version of each track chunk and its
    numbering does not pair them: track_low_011_SUB2 against track_hi_5_SUB1,
    same material, same ground, median height difference 0.0000 m. Both were
    being drawn, so which one won each pixel came down to floating point
    noise -- that is the flicker, and it showed up wherever two of these
    happen to overlap. No name pattern groups them, but geometry does: two
    meshes of one material lying on the same surface means one is redundant
    whatever it is called, and the thinner one stops drawing.

    Deliberately same-material only. Two different materials on one surface
    is a decal doing its job, which is what DECAL_LIFT is for.
    """
    import collections
    import numpy as np
    cell = 2.0                      # metres, the grid footprints are compared on
    # AC's own detail convention, as a token rather than a substring: "hi" on
    # its own inside track_hi_1_SUB7, but not the "hi" in whiteline.
    level_of = re.compile(r"(?i)(?:^|[_.\-])(lod-full|lod-far|hi|mid|low)(?:$|[_.\-0-9])")
    RANK = {"lod-full": 0, "hi": 0, "mid": 1, "low": 2, "lod-far": 2}

    def rank(name):
        m = level_of.search(name)
        return RANK[m.group(1).lower()] if m else None

    live = [r for r in rows
            if r.get("render", True) and not r.get("lod_of")
            and points.get(r["id"]) and not has_lod_range(r)]
    # By the mesh's id, never its name: names repeat (see mesh ids in main).
    arr, grid, box = {}, {}, {}
    for row in live:
        p_ = np.asarray(points[row["id"]], dtype=float)
        arr[row["id"]] = p_
        grid[row["id"]] = set(zip((p_[:, 0] // cell).astype(int).tolist(),
                                  (p_[:, 2] // cell).astype(int).tolist()))
        box[row["id"]] = (p_[:, 0].min(), p_[:, 0].max(),
                          p_[:, 2].min(), p_[:, 2].max())
    fine = [r for r in live if rank(r["mesh"]) == 0]
    coarse = [r for r in live if (rank(r["mesh"]) or 0) > 0]
    dropped = 0
    # Across every material, not within one. AC splits its materials
    # differently between the two detail sets: one low chunk runs over
    # asphalt, gravel and curb while the high chunks are cut up per material,
    # so a low sheet is only ever part covered by the high meshes that happen
    # to share its material, and matching per material left two thirds of
    # them drawing. What matters is whether the high detail surface already
    # occupies that ground at that height, whatever it paints it with.
    for b_row in sorted(coarse, key=lambda r: -(rank(r["mesh"]) or 0)):
        pb = arr[b_row["id"]]
        bx0, bx1, bz0, bz1 = box[b_row["id"]]
        over = [r for r in fine
                if not (box[r["id"]][1] < bx0 or box[r["id"]][0] > bx1
                        or box[r["id"]][3] < bz0 or box[r["id"]][2] > bz1)]
        if not over:
            continue
        union = set()
        for r in over:
            union |= grid[r["id"]]
        bi = (pb[:, 0] // cell).astype(int)
        bk = (pb[:, 2] // cell).astype(int)
        inside = np.fromiter(
            ((int(x), int(z)) in union for x, z in zip(bi, bk)),
            dtype=bool, count=len(pb))
        # Covered ground, not a shared edge: AC's neighbouring chunks are
        # coplanar along their seam and must survive.
        if inside.mean() < 0.7:
            continue
        sel = pb[inside]
        pool = np.concatenate([arr[r["id"]] for r in over])
        dx = sel[:, 0][:, None] - pool[:, 0][None, :]
        dz = sel[:, 2][:, None] - pool[:, 2][None, :]
        d2 = dx * dx + dz * dz
        k = d2.argmin(axis=1)
        near = d2[np.arange(len(sel)), k] < (cell * cell)
        if int(near.sum()) < 8:
            continue
        dy = np.abs(sel[near, 1] - pool[k[near], 1])
        # Only a surface that truly shares the plane flickers. The jersey
        # barrier's far copy sits 3.5 cm off its near one and the curbs 1.3 to
        # 5 cm: wasteful to draw twice, but they do not fight for pixels, so
        # they are left alone rather than guessed at.
        if float(np.median(dy)) < gap:
            b_row["render"] = False
            b_row["lod_of"] = over[0]["mesh"]
            dropped += 1
    if dropped:
        print("   coplanar duplicates: stopped drawing %d surfaces already "
              "covered by a richer copy of themselves" % dropped)
    return dropped


_CLONE_SUFFIX_RE = re.compile(r"^(.*?)(?:[._]\d{3})$")


def _clone_base_name(name):
    """Strip a Blender/FBX numeric clone suffix (.001, _001) when present."""
    m = _CLONE_SUFFIX_RE.match(name or "")
    return m.group(1) if m else (name or "")


def _has_clone_suffix(name):
    return bool(_CLONE_SUFFIX_RE.match(name or ""))


def _lod_ranges_overlap(ra, rb):
    """Return True when two meshes can be visible simultaneously by LOD range."""
    a_in = float(ra.get("lod_in") or 0.0)
    a_out = float(ra.get("lod_out") or 0.0)
    b_in = float(rb.get("lod_in") or 0.0)
    b_out = float(rb.get("lod_out") or 0.0)
    if a_out > 0.0 and b_in >= a_out:
        return False
    if b_out > 0.0 and a_in >= b_out:
        return False
    return True


def extract_world_triangles(node):
    """Return world-space non-degenerate triangle arrays for a KN5 mesh node.

    Returns ``(p0, p1, p2, centroids, normals, face_indices)`` as compact
    float32/int32 numpy arrays, or ``None`` if the node has no valid triangles.
    Normals follow the rendered front-face winding (including any negative
    determinant mirror transform on the node chain).
    """
    import numpy as np
    verts, idx = node.verts, node.indices
    ntri = (node.index_count or 0) // 3
    if not ntri or not verts or not idx:
        return None
    m = np.eye(4, dtype=np.float64)
    cur = node
    while cur is not None:
        if cur.matrix and len(cur.matrix) == 16:
            m = m @ np.asarray(cur.matrix, dtype=np.float64).reshape(4, 4)
        cur = cur.parent
    pts = np.asarray(verts, dtype=np.float64)
    if not np.allclose(m, np.eye(4)):
        ones = np.ones((len(pts), 1), dtype=np.float64)
        pts = (np.hstack([pts, ones]) @ m)[:, :3]
    tri_idx = np.asarray(idx[:ntri * 3], dtype=np.int32).reshape(ntri, 3)
    if tri_idx.max() >= len(pts) or tri_idx.min() < 0:
        return None
    p0 = pts[tri_idx[:, 0]]
    p1 = pts[tri_idx[:, 1]]
    p2 = pts[tri_idx[:, 2]]
    cr = np.cross(p1 - p0, p2 - p0)
    ln = np.linalg.norm(cr, axis=1)
    valid = ln > 1e-5
    if not np.any(valid):
        return None
    vi = np.nonzero(valid)[0].astype(np.int32)
    sign = 1.0 if float(np.linalg.det(m[:3, :3])) >= 0.0 else -1.0
    norms = ((sign * cr[vi]) / ln[vi, None]).astype(np.float32)
    vp0 = p0[vi].astype(np.float32)
    vp1 = p1[vi].astype(np.float32)
    vp2 = p2[vi].astype(np.float32)
    cent = ((p0[vi] + p1[vi] + p2[vi]) / 3.0).astype(np.float32)
    return (vp0, vp1, vp2, cent, norms, vi)


def _tris_match_vertices(pa, pb, tol):
    """Return True when the 3 corners of triangle pa match pb 1-to-1 within tol."""
    used = 0
    for i in range(3):
        matched = False
        for j in range(3):
            if used & (1 << j):
                continue
            if (abs(float(pa[i][0]) - float(pb[j][0])) <= tol
                    and abs(float(pa[i][1]) - float(pb[j][1])) <= tol
                    and abs(float(pa[i][2]) - float(pb[j][2])) <= tol):
                used |= (1 << j)
                matched = True
                break
        if not matched:
            return False
    return True


def _pick_front_vs_back(ra, rb, opp_pairs, tri_a, tri_b, line_pts):
    """Decide which mesh of a front/back sign clone pair stays front vs flips.

    Returns ``(front_idx, back_idx)`` as ``(0, 1)`` to keep ``ra`` and flip
    ``rb``, or ``(1, 0)`` to keep ``rb`` and flip ``ra``.
    """
    import numpy as np
    if ra.get("physical") and not rb.get("physical"):
        return 0, 1
    if rb.get("physical") and not ra.get("physical"):
        return 1, 0

    # On mixed front/back pairs (e.g. melbourne_1998 obj6347 vs obj6347.001),
    # the front mesh faces oncoming traffic along the racing line on the
    # already-flipped triangles while the backside mesh faces away.
    if opp_pairs and line_pts and len(line_pts) >= 2:
        lp = np.asarray(line_pts, dtype=np.float64)
        ldirs = np.roll(lp, -1, axis=0) - lp
        ldirs /= np.maximum(np.linalg.norm(ldirs, axis=1, keepdims=True), 1e-9)
        c_a, n_a, fi_a = tri_a[3], tri_a[4], tri_a[5]
        c_b, n_b, fi_b = tri_b[3], tri_b[4], tri_b[5]
        pos_a = {int(f): k for k, f in enumerate(fi_a)}
        pos_b = {int(f): k for k, f in enumerate(fi_b)}
        score_a = score_b = 0
        for fa, fb in opp_pairs:
            ka, kb = pos_a.get(fa), pos_b.get(fb)
            if ka is None or kb is None:
                continue
            pt = c_a[ka].astype(np.float64)
            wi = int(np.argmin(np.sum((lp - pt) ** 2, axis=1)))
            oncoming = -ldirs[wi]
            if float(np.dot(n_a[ka], oncoming)) > 0.25:
                score_a += 1
            if float(np.dot(n_b[kb], oncoming)) > 0.25:
                score_b += 1
        if score_a != score_b:
            return (0, 1) if score_a > score_b else (1, 0)

    a_clone = _has_clone_suffix(ra.get("mesh", ""))
    b_clone = _has_clone_suffix(rb.get("mesh", ""))
    if a_clone != b_clone:
        return (1, 0) if a_clone else (0, 1)
    return 0, 1


def fix_coincident_triangles(rows, world_tris, line_pts=None, tol=0.002):
    """Detect and repair exact coincident same-normal triangles across meshes.

    Handles two exact-vertex Z-fighting bugs found in AC tracks:
      1. Same-material exact duplicates: drops the duplicate triangle(s) from
         the secondary non-physical mesh.
      2. Front/back sign clone pairs (e.g. melbourne_1998's ``obj6347`` vs
         ``obj6347.001`` where some backside quads were left with unflipped
         normals): marks the unflipped triangles on the backside mesh in
         ``row["flip_faces"]`` so ``blender_stage`` reverses their winding and
         vertex normals.

    Only non-physical, non-decal, non-blended rendered meshes are modified.
    Returns ``(flipped_count, dropped_count)``.
    """
    import numpy as np

    active = [
        r for r in rows
        if r.get("render", True)
        and not r.get("lod_of")
        and not r.get("decal")
        and not r.get("needs_blend")
        and r.get("id") in world_tris
        and world_tris[r["id"]] is not None
    ]
    if len(active) < 2:
        return 0, 0

    all_p0, all_p1, all_p2, all_c, all_n, all_mi, all_ti = [], [], [], [], [], [], []
    for mi, r in enumerate(active):
        vp0, vp1, vp2, cent, norms, vi = world_tris[r["id"]]
        all_p0.append(vp0)
        all_p1.append(vp1)
        all_p2.append(vp2)
        all_c.append(cent)
        all_n.append(norms)
        all_mi.append(np.full(len(vi), mi, dtype=np.int32))
        all_ti.append(vi)

    p0 = np.concatenate(all_p0, axis=0)
    p1 = np.concatenate(all_p1, axis=0)
    p2 = np.concatenate(all_p2, axis=0)
    c = np.concatenate(all_c, axis=0)
    n = np.concatenate(all_n, axis=0)
    mi_arr = np.concatenate(all_mi, axis=0)
    ti_arr = np.concatenate(all_ti, axis=0)
    total = len(c)
    if total < 2:
        return 0, 0

    cell = max(tol * 2.5, 0.005)
    seen_pairs = set()
    pair_same = defaultdict(list)
    pair_opp = defaultdict(list)

    # Two half-cell shifted grids guarantee any two centroids within tol
    # collide in at least one pass, in O(T log T) vectorized numpy.
    for shift in (0.0, cell * 0.5):
        q = np.floor((c.astype(np.float64) + shift) / cell).astype(np.int64)
        q_view = np.ascontiguousarray(q).view(
            np.dtype((np.void, q.dtype.itemsize * 3))).ravel()
        order = np.argsort(q_view, kind="mergesort")
        qs = q_view[order]
        neq = np.empty(total + 1, dtype=bool)
        neq[0] = True
        neq[-1] = True
        neq[1:-1] = qs[1:] != qs[:-1]
        starts = np.nonzero(neq)[0]
        lengths = np.diff(starts)
        multi = np.nonzero(lengths >= 2)[0]
        for idx_run in multi:
            s = int(starts[idx_run])
            e = int(starts[idx_run + 1])
            if e - s > 64:
                continue
            grp = order[s:e]
            g_mi = mi_arr[grp]
            if np.all(g_mi == g_mi[0]):
                continue
            for a_k in range(len(grp)):
                ia = int(grp[a_k])
                ma = int(mi_arr[ia])
                for b_k in range(a_k + 1, len(grp)):
                    ib = int(grp[b_k])
                    mb = int(mi_arr[ib])
                    if ma == mb:
                        continue
                    if ma > mb:
                        ia_, ib_, ma_, mb_ = ib, ia, mb, ma
                    else:
                        ia_, ib_, ma_, mb_ = ia, ib, ma, mb
                    if not _lod_ranges_overlap(active[ma_], active[mb_]):
                        continue
                    key = (ma_, int(ti_arr[ia_]), mb_, int(ti_arr[ib_]))
                    if key in seen_pairs:
                        continue
                    if float(np.max(np.abs(c[ia_] - c[ib_]))) > tol:
                        continue
                    dot = float(np.dot(n[ia_], n[ib_]))
                    if abs(dot) < 0.99:
                        continue
                    va3 = (p0[ia_], p1[ia_], p2[ia_])
                    vb3 = (p0[ib_], p1[ib_], p2[ib_])
                    if _tris_match_vertices(va3, vb3, tol):
                        seen_pairs.add(key)
                        if dot > 0.0:
                            pair_same[(ma_, mb_)].append(
                                (int(ti_arr[ia_]), int(ti_arr[ib_])))
                        else:
                            pair_opp[(ma_, mb_)].append(
                                (int(ti_arr[ia_]), int(ti_arr[ib_])))

    flip_by_id = defaultdict(set)
    drop_by_id = defaultdict(set)

    for (ma, mb), same_pairs in pair_same.items():
        ra, rb = active[ma], active[mb]
        if ra.get("physical") and rb.get("physical"):
            continue
        opp_pairs = pair_opp.get((ma, mb), [])
        same_mat = (ra.get("material_key") == rb.get("material_key"))

        if same_mat:
            if ra.get("physical"):
                sec = 1
            elif rb.get("physical"):
                sec = 0
            elif _has_clone_suffix(ra.get("mesh", "")) and not _has_clone_suffix(rb.get("mesh", "")):
                sec = 0
            else:
                sec = 1
            target = rb if sec == 1 else ra
            for fa, fb in same_pairs:
                drop_by_id[target["id"]].add(fb if sec == 1 else fa)
            continue

        # Different materials: only repair clear front/back clone pairs
        # (either mixed front/back faces already exist, or one mesh is a
        # numeric clone covering at least half of the base mesh).
        is_clone = (
            _clone_base_name(ra.get("mesh", "")).lower()
            == _clone_base_name(rb.get("mesh", "")).lower()
        )
        min_tris = max(1, min(int(ra.get("tris") or 0), int(rb.get("tris") or 0)))
        if not opp_pairs and not (is_clone and len(same_pairs) >= 0.5 * min_tris):
            continue

        _front, back = _pick_front_vs_back(
            ra, rb, opp_pairs, world_tris[ra["id"]], world_tris[rb["id"]], line_pts)
        target = rb if back == 1 else ra
        if target.get("physical"):
            continue
        for fa, fb in same_pairs:
            flip_by_id[target["id"]].add(fb if back == 1 else fa)

    flipped_total = 0
    dropped_total = 0
    flipped_meshes = 0
    dropped_meshes = 0
    row_by_id = {r["id"]: r for r in rows}
    for mid in set(flip_by_id) | set(drop_by_id):
        row = row_by_id.get(mid)
        if row is None:
            continue
        drops = sorted(drop_by_id.get(mid, ()))
        flips = sorted(flip_by_id.get(mid, set()) - set(drops))
        if drops:
            row["drop_faces"] = drops
            dropped_total += len(drops)
            dropped_meshes += 1
            if not row.get("physical") and len(drops) >= int(row.get("tris") or 0):
                row["render"] = False
        if flips:
            row["flip_faces"] = flips
            flipped_total += len(flips)
            flipped_meshes += 1

    if flipped_total or dropped_total:
        parts = []
        if flipped_total:
            parts.append("flipped %d unflipped back-face triangle(s) across %d mesh(es)"
                         % (flipped_total, flipped_meshes))
        if dropped_total:
            parts.append("dropped %d exact duplicate triangle(s) across %d mesh(es)"
                         % (dropped_total, dropped_meshes))
        print("   coincident faces: " + "; ".join(parts))
    return flipped_total, dropped_total


def uv_samples(node, out, key, per_mesh=200):
    """Triangle-centre UVs for this mesh, wrapped into the texture.

    A building's white wall can be a small corner of a large atlas, so the
    atlas as a whole averages dark and the wall was never corrected. Sampling
    where the triangles actually point at gives the albedo that is drawn.
    """
    idx, uvs = node.indices, node.uvs
    total = (node.index_count or 0) // 3
    if not total or not uvs or not idx:
        return
    step = max(1, total // per_mesh)
    pts = []
    for t in range(0, total, step):
        try:
            a, b, c = uvs[idx[t * 3]], uvs[idx[t * 3 + 1]], uvs[idx[t * 3 + 2]]
        except (IndexError, ValueError, TypeError):
            continue
        u = (a[0] + b[0] + c[0]) / 3.0
        v = (a[1] + b[1] + c[1]) / 3.0
        pts.append([round(u % 1.0, 4), round(v % 1.0, 4)])
    out[key] = pts


def surfaces_under_rubber(rows, points, reach=1.5, height=0.3, share=0.08):
    """Materials the racing line rubber lies on, found by asking the rubber.

    "The road underneath the tire marks" is the right definition of the road,
    and the visual meshes carry no surface key to say so. Every sampled point
    of the groove overlays votes for the surface directly beneath it -- the
    nearest point within 1.5 m across and 30 cm of height -- and a material
    that collects a real share of the votes is road.

    Asking from the surfaces' side instead does not work: the groove is long
    and thin, so its samples sit metres apart and a one metre cell rarely
    holds one; widening the cell takes in the barriers and gravel alongside,
    and without the height check a bridge overhead counts as road.
    """
    import collections
    grid = collections.defaultdict(list)
    for r in rows:
        if not r.get("render", True) or r.get("lod_of") or r.get("decal"):
            continue
        if "groove" in r["ac_material"].lower():
            continue
        for x, y, z in points.get(r["id"]) or ():
            grid[(int(x // reach), int(z // reach))].append((x, y, z, r["material_key"]))
    votes = collections.Counter()
    cast = 0
    for r in rows:
        if "groove" not in r["ac_material"].lower() or not r.get("render", True)                 or r.get("lod_of"):
            continue
        for x, y, z in points.get(r["id"]) or ():
            gx, gz = int(x // reach), int(z // reach)
            best = None
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for px, py, pz, mat in grid.get((gx + dx, gz + dz), ()):
                        if abs(py - y) > height:
                            continue
                        d2 = (px - x) ** 2 + (pz - z) ** 2
                        if d2 <= reach * reach and (best is None or d2 < best[0]):
                            best = (d2, mat)
            if best:
                votes[best[1]] += 1
                cast += 1
    if not cast:
        return set()
    return {m for m, n in votes.items() if n / float(cast) >= share}


def _road_detail_signature(row):
    """Return canonical multilayer road detail signature ``(mask, detailR, detailNM)``."""
    tex = row.get("textures") or {}
    mask = (tex.get("txMask") or "").strip().lower()
    det = (tex.get("txDetailR") or tex.get("txDetail") or "").strip().lower()
    nm = (tex.get("txDetailNM") or "").strip().lower()
    if not mask or mask.startswith("null") or not det or det.startswith("null"):
        return None
    return (mask, det, nm)


def expand_under_rubber_family(rows, under, world_pts, line_pts):
    """Propagate ``under_rubber`` to sibling road materials sharing the same
    multilayer detail signature along the lap.

    Tracks that split the circuit across many road materials (e.g. a separate
    start/finish straight material like ``ROADGRD`` alongside ``ROAD271``,
    ``ROAD4L``, ``ROAD271A``, ``ROADLARG``) can leave shorter sections below
    ``surfaces_under_rubber``'s 8% vote threshold even though they are part of
    the exact same road family. Without propagation those sections receive
    different detail tiling (2.0 m vs 0.5 m) and no road lift, creating a
    visible seam on the main straight.
    """
    expanded = set(under or ())
    if not expanded:
        return expanded
    road_sigs = set()
    for r in rows:
        if r.get("material_key") not in expanded:
            continue
        if not r.get("render", True) or r.get("lod_of") or r.get("decal") or r.get("needs_blend"):
            continue
        sig = _road_detail_signature(r)
        if sig is not None:
            road_sigs.add(sig)
    if not road_sigs:
        return expanded
    for r in rows:
        mk = r.get("material_key")
        if mk in expanded:
            continue
        if not r.get("render", True) or r.get("lod_of") or r.get("decal") or r.get("needs_blend"):
            continue
        if "groove" in (r.get("ac_material") or "").lower():
            continue
        if _road_detail_signature(r) not in road_sigs:
            continue
        on_track = bool(r.get("track_surface"))
        if not on_track and line_pts:
            on_track = lap_share(world_pts.get(r["id"]), line_pts) >= 0.5
        elif not on_track and not line_pts:
            on_track = float(r.get("upward", 0.0)) > 0.8
        if on_track:
            expanded.add(mk)
    return expanded


def csp_config_paths(track_dir, ac_root, layout_root=None):
    """The CSP config files that exist for this track."""
    track = os.path.basename(os.path.abspath(track_dir).rstrip("\\/"))
    paths = [os.path.join(ac_root, "extension", "config", "tracks", "loaded", track + ".ini"),
             os.path.join(ac_root, "extension", "config", "tracks", track + ".ini"),
             os.path.join(track_dir, "extension", "ext_config.ini")]
    if layout_root and os.path.normcase(os.path.abspath(layout_root)) != os.path.normcase(os.path.abspath(track_dir)):
        paths.append(os.path.join(layout_root, "extension", "ext_config.ini"))
    return [p for p in paths if os.path.exists(p)]


def _compile_csp_pattern(token):
    """Compile a CSP name pattern (``?`` / ``*`` wildcards) to a case-insensitive regex."""
    return re.compile(
        "^" + re.escape(token).replace(r"\?", ".*").replace(r"\*", ".*") + "$",
        re.I,
    )


def csp_hidden_meshes(track_dir, ac_root, layout_root=None):
    """Return ``(mesh_regexes, material_regexes)`` unconditionally hidden by CSP.

    Many AC mods leave placeholder/physics-bump meshes (e.g. bright pink road
    bumps or replaced 2D crowd billboards) visible in the KN5 and hide them at
    runtime via ``[MESH_ADJUSTMENT_...]`` blocks with ``IS_RENDERABLE = 0``
    (or ``IS_VISIBLE = 0`` / ``IS_ACTIVE = 0``) in ``extension/ext_config.ini``.
    Conditional blocks (with ``CONDITION = ...``) and disabled blocks
    (``ACTIVE = 0``) are ignored.
    """
    blocks = []
    cur = None
    for path in csp_config_paths(track_dir, ac_root, layout_root=layout_root):
        with open(path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.split(";")[0].strip()
                if not line:
                    continue
                if line.startswith("["):
                    head = line.upper()
                    cur = {} if head.startswith("[MESH_ADJUSTMENT") else None
                    if cur is not None:
                        blocks.append(cur)
                    continue
                if cur is not None and "=" in line:
                    k, v = line.split("=", 1)
                    key = k.strip().upper()
                    val = v.strip()
                    if key in ("MESHES", "MATERIALS") and key in cur:
                        cur[key] = cur[key] + "," + val
                    else:
                        cur[key] = val

    mesh_pats = []
    mat_pats = []
    off_vals = {"0", "false", "no", "off"}
    for b in blocks:
        if b.get("ACTIVE", "1").strip().lower() in off_vals:
            continue
        if b.get("CONDITION", "").strip():
            continue
        hidden = any(
            b.get(flag, "").strip().lower() in off_vals
            for flag in ("IS_RENDERABLE", "IS_VISIBLE", "IS_ACTIVE")
        )
        if not hidden:
            continue
        for tok in b.get("MESHES", "").split(","):
            tok = tok.strip()
            if not tok or tok.startswith("{"):
                continue
            if tok.lower().startswith("material:"):
                sub = tok.split(":", 1)[1].strip()
                if sub and ":" not in sub:
                    mat_pats.append(_compile_csp_pattern(sub))
            elif ":" not in tok:
                mesh_pats.append(_compile_csp_pattern(tok))
        for tok in b.get("MATERIALS", "").split(","):
            tok = tok.strip()
            if tok and not tok.startswith("{") and ":" not in tok:
                mat_pats.append(_compile_csp_pattern(tok))
    return mesh_pats, mat_pats


def csp_animated_move_along_nodes(track_dir, ac_root, layout_root=None):
    """Return node-name regexes for CSP ``[ANIMATED_...]`` ``MOVE_ALONG`` actors.

    In CSP, ``[ANIMATED_...]`` blocks with ``MOVE_ALONG = <spline_mesh>``
    teleport ``NODE`` and ``NODES_FOLLOWING`` (trains, trams, ships, balloons)
    onto the spline path at runtime. Inside the KN5 those actors sit at an
    arbitrary origin staging pose (e.g. ``hw_hiroshima``'s trains parked at
    ``Y = 0`` near ``(0, 0, 0)``, poking up through the road in front of the
    starting grid). In-place animations without ``MOVE_ALONG`` (e.g. rotating
    fans or tollbooth arms) and the ``MOVE_ALONG`` path mesh itself are left
    untouched.
    """
    blocks = []
    cur = None
    for path in csp_config_paths(track_dir, ac_root, layout_root=layout_root):
        with open(path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.split(";")[0].strip()
                if not line:
                    continue
                if line.startswith("["):
                    head = line.upper()
                    cur = {} if head.startswith("[ANIMATED") else None
                    if cur is not None:
                        blocks.append(cur)
                    continue
                if cur is not None and "=" in line:
                    k, v = line.split("=", 1)
                    key = k.strip().upper()
                    val = v.strip()
                    if key in ("NODE", "NODES_FOLLOWING") and key in cur:
                        cur[key] = cur[key] + "," + val
                    else:
                        cur[key] = val

    off_vals = {"0", "false", "no", "off"}
    pats = []
    seen = set()
    for b in blocks:
        if b.get("ACTIVE", "1").strip().lower() in off_vals:
            continue
        if not (b.get("MOVE_ALONG") or "").strip():
            continue
        for key in ("NODE", "NODES_FOLLOWING"):
            for tok in b.get(key, "").split(","):
                tok = tok.strip()
                if not tok or tok.startswith("{") or ":" in tok:
                    continue
                low = tok.casefold()
                if low not in seen:
                    seen.add(low)
                    pats.append(_compile_csp_pattern(tok))
    return pats


def _node_or_ancestor_matches(node, regexes):
    """Return True if ``node`` or any ancestor node name matches ``regexes``."""
    if not regexes:
        return False
    cur = node
    while cur is not None:
        name = getattr(cur, "name", "") or ""
        if any(rx.match(name) for rx in regexes):
            return True
        cur = getattr(cur, "parent", None)
    return False


def _is_csp_alpha_test_shader(shader_name):
    """Return True when an AC/CSP shader implies alpha-test cutout."""
    sl = (shader_name or "").strip().lower()
    return (
        sl in ("kstree", "ksgrass", "ksflags")
        or sl.startswith("kstree_")
        or "perpixelat" in sl
        or sl.endswith("_at")
    )


_CSP_TEX_SLOTS = {
    "txdiffuse": "txDiffuse",
    "txmask": "txMask",
    "txdetail": "txDetail",
    "txdetailr": "txDetailR",
    "txdetailg": "txDetailG",
    "txdetailb": "txDetailB",
    "txdetaila": "txDetailA",
    "txdetailnm": "txDetailNM",
    "txnormal": "txNormal",
    "txmaps": "txMaps",
}
_CSP_MULTILAYER_SLOTS = frozenset({
    "txMask", "txDetailR", "txDetailG", "txDetailB", "txDetailA", "txDetailNM",
})
_CSP_PBR_TEX_KEYS = {
    "TEXTUREALBEDO": "txDiffuse",
    "TEXTURENORMAL": "txNormal",
    "TEXTURESPECULAR": "txMaps",
}
# Embedded KN5 textures at or below this size are tiny placeholder stubs
# (e.g. 4x4 DXT1 = 136 B, 1x1 PNG = ~70 B) meant to be replaced by real loose
# textures shipped in extension/ or texture/.
_STUB_TEXTURE_MAX_BYTES = 512


def _resolve_csp_file(rel_path, cfg_dir, track_dir):
    """Resolve an external texture file referenced by CSP ext_config.ini."""
    cleaned = rel_path.strip().strip("\"'")
    if not cleaned:
        return None
    for base in (cfg_dir, track_dir):
        if not base:
            continue
        cand = os.path.normpath(os.path.join(base, cleaned))
        if os.path.isfile(cand):
            return cand
    return None
# Scalar material properties accepted from CSP [SHADER_REPLACEMENT_...] PROP_*
# lines. Deliberately excludes ksAmbient and ksDiffuse: CSP shader replacements
# often set PBR-tuned diffuse values (e.g. ksDiffuse = 0.15) that assume CSP's
# own lighting pipeline; diffuse/ambient tuning is handled separately by
# csp_adjustments() from [MATERIAL_ADJUSTMENT_...] blocks.
_CSP_SHADER_PROPS = {
    "magicmult": "magicMult",
    "ksspecular": "ksSpecular",
    "ksspecularexp": "ksSpecularEXP",
    "fresnelc": "fresnelC",
    "fresnelexp": "fresnelEXP",
    "fresnelmaxlevel": "fresnelMaxLevel",
    "tarmacspecularmultiplier": "tarmacSpecularMultiplier",
    "ksalpharef": "ksAlphaRef",
    "usedetail": "useDetail",
    "detailuvmultiplier": "detailUVMultiplier",
    "multr": "multR",
    "multg": "multG",
    "multb": "multB",
    "multa": "multA",
}


def csp_shader_replacements(track_dir, ac_root, layout_root=None):
    """Parse unconditional CSP ``[SHADER_REPLACEMENT_...]`` and
    ``[Material_PBR]`` shader, alpha, resource, and material-property rules.

    Many modded AC tracks leave foliage, signs, decals, or road segments as
    plain ``ksPerPixel`` (or tiny 4x4 stubs) inside the KN5 and upgrade them at
    runtime via ``[SHADER_REPLACEMENT_...]`` blocks (``SHADER = ksTree`` /
    ``ksMultilayer_fresnel_nm``, ``BLEND_MODE = ALPHA_TEST`` / ``ALPHA_BLEND``,
    ``IS_TRANSPARENT = 1``, ``CAST_SHADOWS = 0``, ``RESOURCE_n`` /
    ``RESOURCE_TEXTURE_n`` / ``RESOURCE_FILE_n``, and ``PROP_...``) or CSP
    ``[Material_PBR]`` template blocks (``TextureAlbedo``, ``TextureNormal``,
    ``TextureSpecular``).
    """
    blocks = []
    cur = None
    for path in csp_config_paths(track_dir, ac_root, layout_root=layout_root):
        cfg_dir = os.path.dirname(os.path.abspath(path))
        with open(path, encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.split(";")[0].strip()
                if not line:
                    continue
                if line.startswith("["):
                    head = line.upper()
                    if head.startswith("[SHADER_REPLACEMENT"):
                        cur = {
                            "_kind": "shader_replacement",
                            "_cfg_dir": cfg_dir,
                            "_props": [],
                            "_res_slots": {},
                            "_res_tex": {},
                            "_res_file": {},
                        }
                        blocks.append(cur)
                    elif head == "[MATERIAL_PBR]" or head.startswith("[MATERIAL_PBR_"):
                        cur = {
                            "_kind": "material_pbr",
                            "_cfg_dir": cfg_dir,
                            "_props": [],
                            "_res_slots": {},
                            "_res_tex": {},
                            "_res_file": {},
                        }
                        blocks.append(cur)
                    else:
                        cur = None
                    continue
                if cur is not None and "=" in line:
                    k, v = line.split("=", 1)
                    key = k.strip().upper()
                    val = v.strip()
                    if key.startswith("PROP_"):
                        cur["_props"].append(val)
                    elif key.startswith("RESOURCE_TEXTURE_"):
                        cur["_res_tex"][key[len("RESOURCE_TEXTURE_"):]] = val
                    elif key.startswith("RESOURCE_FILE_"):
                        cur["_res_file"][key[len("RESOURCE_FILE_"):]] = val
                    elif key.startswith("RESOURCE_"):
                        cur["_res_slots"][key[len("RESOURCE_"):]] = val
                    elif key in ("MESHES", "MATERIALS") and key in cur:
                        cur[key] = cur[key] + "," + val
                    else:
                        cur[key] = val

    off_vals = {"0", "false", "no", "off"}
    on_vals = {"1", "true", "yes", "on"}
    rules = []
    for b in blocks:
        if b.get("ACTIVE", "1").strip().lower() in off_vals:
            continue
        if b.get("CONDITION", "").strip():
            continue

        kind = b.get("_kind", "shader_replacement")
        shader = (b.get("SHADER") or "").strip() or None
        bm_raw = (b.get("BLEND_MODE") or "").strip().upper()
        blend_mode = None
        if bm_raw in ("ALPHA_TEST", "2"):
            blend_mode = "alpha_test"
        elif bm_raw in ("ALPHA_BLEND", "1"):
            blend_mode = "alpha_blend"
        elif bm_raw in ("OPAQUE", "0"):
            blend_mode = "opaque"

        is_trans_raw = (b.get("IS_TRANSPARENT") or "").strip().lower()
        is_transparent = True if is_trans_raw in on_vals else (
            False if is_trans_raw in off_vals else None
        )

        cs_raw = (b.get("CAST_SHADOWS") or "").strip().lower()
        cast_shadows = True if cs_raw in on_vals else (
            False if cs_raw in off_vals else None
        )

        alpha_ref = None
        props = {}
        for pv in b.get("_props", ()):
            parts = [x.strip() for x in pv.split(",")]
            if len(parts) < 2:
                continue
            pname = parts[0].lower()
            canon = _CSP_SHADER_PROPS.get(pname)
            if canon is None and pname.startswith("mult"):
                canon = parts[0]
            if canon is None:
                continue
            try:
                fval = float(parts[1])
            except ValueError:
                continue
            if canon == "ksAlphaRef":
                alpha_ref = fval
            else:
                props[canon] = fval

        resources = {}
        cfg_dir = b.get("_cfg_dir", "")
        for rid, raw_slot in b.get("_res_slots", {}).items():
            # Support both separate RESOURCE_n / RESOURCE_FILE_n /
            # RESOURCE_TEXTURE_n keys and the CSP single-line shorthand
            # ``RESOURCE_n = txSlot, filename.dds``.
            inline_target = ""
            if "," in raw_slot:
                parts = [x.strip() for x in raw_slot.split(",")]
                raw_slot = parts[0]
                if len(parts) >= 2:
                    inline_target = parts[1].strip().strip("\"'")
            slot = _CSP_TEX_SLOTS.get(raw_slot.strip().lower())
            if not slot:
                continue
            rtex = (b.get("_res_tex", {}).get(rid) or "").strip().strip("\"'")
            rfile = (b.get("_res_file", {}).get(rid) or "").strip().strip("\"'")
            if rfile:
                cand = _resolve_csp_file(rfile, cfg_dir, track_dir)
                if cand:
                    resources[slot] = ("file", cand, os.path.basename(cand))
            elif rtex:
                resources[slot] = ("texture", rtex)
            elif inline_target:
                cand = _resolve_csp_file(inline_target, cfg_dir, track_dir)
                if cand:
                    resources[slot] = ("file", cand, os.path.basename(cand))
                else:
                    resources[slot] = ("texture", inline_target)

        if kind == "material_pbr":
            for pbr_key, slot in _CSP_PBR_TEX_KEYS.items():
                val = (b.get(pbr_key) or "").strip().strip("\"'")
                if not val:
                    continue
                cand = _resolve_csp_file(val, cfg_dir, track_dir)
                if cand:
                    resources[slot] = ("file", cand, os.path.basename(cand))
                else:
                    resources[slot] = ("texture", val)
            if resources and shader is None:
                # CSP's common/materials_pbr.ini binds fuPBR (albedo + normal +
                # specular), replacing any KN5 ksPerPixelMultiMap_NMDetail
                # detail-texture pipeline.
                shader = "fuPBR"

        if (shader is None and blend_mode is None and is_transparent is None
                and cast_shadows is None and alpha_ref is None
                and not props and not resources):
            continue

        def _parse_targets(raw_str, default_kind):
            out = []
            for tok in raw_str.split(","):
                tok = tok.strip()
                if not tok or tok.startswith("{"):
                    continue
                if ":" in tok:
                    prefix, rest = tok.split(":", 1)
                    p = prefix.strip().lower()
                    rest = rest.strip()
                    if p in ("material", "mesh", "shader") and rest and ":" not in rest:
                        out.append((p, _compile_csp_pattern(rest)))
                else:
                    out.append((default_kind, _compile_csp_pattern(tok)))
            return out

        mat_targets = _parse_targets(b.get("MATERIALS", ""), "material")
        mesh_targets = _parse_targets(b.get("MESHES", ""), "mesh")
        if not mat_targets and not mesh_targets:
            continue
        rules.append({
            "mat_targets": mat_targets,
            "mesh_targets": mesh_targets,
            "shader": shader,
            "blend_mode": blend_mode,
            "is_transparent": is_transparent,
            "cast_shadows": cast_shadows,
            "alpha_ref": alpha_ref,
            "props": props,
            "resources": resources,
        })
    return rules


def apply_csp_shader_replacements(mat, mesh_name, cast_shadows, rules,
                                  known_textures=None, extra_files=None,
                                  embedded_sizes=None):
    """Apply matching CSP ``[SHADER_REPLACEMENT_...]`` and ``[Material_PBR]``
    rules to a KN5 material.

    Returns ``(effective_mat, effective_cast_shadows, changed)``. Never mutates
    the input ``mat`` in-place so per-mesh rules cannot leak to other meshes.
    """
    eff_shader = mat.shader
    eff_blend = int(bool(mat.blend))
    eff_at = int(bool(mat.alpha_tested))
    eff_aref = mat.props.get("ksAlphaRef")
    eff_props = dict(mat.props)
    eff_textures = dict(mat.textures)
    eff_cs = bool(cast_shadows)
    mat_changed = False
    csp_injected_slots = set()

    def _matches(targets):
        for kind, rx in targets:
            if kind == "material" and rx.match(mat.name):
                return True
            if kind == "mesh" and rx.match(mesh_name):
                return True
            if kind == "shader" and rx.match(eff_shader or ""):
                return True
        return False

    for rule in rules:
        if rule["mat_targets"] and not _matches(rule["mat_targets"]):
            continue
        if rule["mesh_targets"] and not _matches(rule["mesh_targets"]):
            continue

        rule_resources = rule.get("resources") or {}
        if rule["shader"] is not None:
            prev_multi = "multilayer" in (eff_shader or "").lower()
            eff_shader = rule["shader"]
            new_multi = "multilayer" in eff_shader.lower()
            mat_changed = True
            if prev_multi and not new_multi:
                # A later rule (e.g. ksPerPixelAT for a sign inside a VISPIT?
                # group) switched away from a multilayer shader: revert any
                # multilayer slots injected by an earlier CSP rule so it does
                # not enter two-stage/multilayer baking.
                for slot in list(csp_injected_slots):
                    if slot in _CSP_MULTILAYER_SLOTS and slot not in rule_resources:
                        if slot in mat.textures:
                            eff_textures[slot] = mat.textures[slot]
                        else:
                            eff_textures.pop(slot, None)
                        csp_injected_slots.discard(slot)
            if rule["blend_mode"] != "opaque":
                if _is_csp_alpha_test_shader(eff_shader):
                    eff_at = 1
                    eff_blend = 0
                    if not eff_aref or float(eff_aref) <= 0.0:
                        eff_aref = 0.5
                elif eff_shader.lower() == "ksperpixelalpha":
                    eff_blend = 1
                    eff_at = 0

        if rule["blend_mode"] == "alpha_test":
            eff_at = 1
            eff_blend = 0
            if not eff_aref or float(eff_aref) <= 0.0:
                eff_aref = 0.5
            mat_changed = True
        elif rule["blend_mode"] == "alpha_blend":
            eff_blend = 1
            eff_at = 0
            mat_changed = True
        elif rule["blend_mode"] == "opaque":
            eff_blend = 0
            eff_at = 0
            mat_changed = True
        elif rule["is_transparent"] is not None and not eff_at:
            eff_blend = 1 if rule["is_transparent"] else 0
            mat_changed = True

        if rule["alpha_ref"] is not None:
            eff_aref = rule["alpha_ref"]
            mat_changed = True

        for pk, pv in (rule.get("props") or {}).items():
            eff_props[pk] = pv
            mat_changed = True

        for slot, spec in rule_resources.items():
            kind = spec[0]
            if kind == "texture":
                tname = spec[1]
                if known_textures is not None:
                    canon = known_textures.get(tname.lower())
                    if not canon:
                        continue
                    tname = canon
                eff_textures[slot] = tname
                csp_injected_slots.add(slot)
                mat_changed = True
            elif kind == "file":
                abs_path, base_name = spec[1], spec[2]
                if not os.path.isfile(abs_path):
                    continue
                low = base_name.lower()
                tkey = base_name
                if known_textures is not None and low in known_textures:
                    emb_size = (embedded_sizes or {}).get(low)
                    canon = known_textures[low]
                    prev = extra_files.get(canon) if extra_files is not None else None
                    if (emb_size is not None
                            and emb_size <= _STUB_TEXTURE_MAX_BYTES
                            and os.path.getsize(abs_path) > emb_size
                            and (prev is None
                                 or os.path.normcase(prev) == os.path.normcase(abs_path))):
                        # KN5 only embedded a tiny placeholder stub (e.g. 4x4
                        # grey DDS); replace it in-place under its own name so
                        # we do not keep both the stub and a duplicated copy.
                        tkey = canon
                    else:
                        tkey = "csp_" + base_name
                eff_textures[slot] = tkey
                csp_injected_slots.add(slot)
                if extra_files is not None:
                    extra_files[tkey] = abs_path
                mat_changed = True

        if rule["cast_shadows"] is not None:
            eff_cs = rule["cast_shadows"]

    if not mat_changed:
        return mat, eff_cs, False

    from kn5 import Material
    cloned = Material()
    cloned.name = mat.name
    cloned.shader = eff_shader
    cloned.blend = eff_blend
    cloned.alpha_tested = eff_at
    cloned.depth_mode = mat.depth_mode
    cloned.props = eff_props
    if eff_aref is not None:
        cloned.props["ksAlphaRef"] = float(eff_aref)
    cloned.textures = eff_textures
    return cloned, eff_cs, True


def csp_grass_fx(track_dir, ac_root):
    """The ground materials CSP grows GrassFX on, as patterns.

    In AC with CSP the grass the user sees on these is GrassFX's blades,
    shaded and self-shadowed, not the flat ground texture under them, and
    rF2 has nothing like it.
    """
    pats, inside = [], False
    for path in csp_config_paths(track_dir, ac_root):
        for raw in open(path, encoding="utf-8", errors="replace"):
            line = raw.split(";")[0].strip()
            if line.startswith("["):
                inside = line.upper() == "[GRASS_FX]"
                continue
            if inside and "=" in line:
                k, v = line.split("=", 1)
                if k.strip().upper() == "GRASS_MATERIALS":
                    pats += [x.strip() for x in v.split(",") if x.strip()]
    return [re.compile("^" + re.escape(x).replace("\?", ".*") + "$", re.I) for x in pats]


# July 1st: where a race is normally set, and what SEASON_SUMMER means here.
RACE_YEAR_PROGRESS = 0.5


def lut_at(text, x):
    """A CSP LUT like (|0=0|0.14=0.7|1=0|) read at x, linearly."""
    pts = []
    for part in text.strip().strip("()").split("|"):
        if "=" in part:
            a, b = part.split("=", 1)
            try:
                pts.append((float(a), float(b)))
            except ValueError:
                return None
    if not pts:
        return None
    pts.sort()
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * ((x - x0) / (x1 - x0) if x1 > x0 else 1.0)
    return pts[-1][1]


def csp_adjustments(track_dir, ac_root):
    """CSP's own material overrides for this track, as the user sees AC.

    Custom Shaders Patch ships a config per track that rewrites material
    coefficients at runtime, so the AC people actually compare against is not
    the AC in the kn5. Laguna's darkens every piece of vegetation in summer --
    BBgrass from 0.25 to 0.20, the canopies and trunks to 0.10 -- which is why
    our grass and trees stood out bright against the ground.

    Returns {material: {"ksDiffuse": v, "ksAmbient": v}} from every
    MATERIAL_ADJUSTMENT that is unconditional or tied to SEASON_SUMMER (the
    season a race is normally set in). Night and effect conditions are left
    out. CSP's wildcard "?" stands for any run of characters.
    """
    blocks, conds, cur = [], {}, None
    for path in csp_config_paths(track_dir, ac_root):
        for raw in open(path, encoding="utf-8", errors="replace"):
            line = raw.split(";")[0].strip()
            if not line:
                continue
            if line.startswith("["):
                head = line.upper()
                cur = {} if head.startswith(("[MATERIAL_ADJUSTMENT", "[CONDITION_")) else None
                if cur is not None:
                    (blocks if head.startswith("[MATERIAL") else conds.setdefault(path, [])).append(cur)
                continue
            if cur is not None and "=" in line:
                k, v = line.split("=", 1)
                cur[k.strip().upper()] = v.strip()
    # How far into each condition a midsummer race sits. A seasonal config
    # (Spa's) does not switch summer on: SEASON_SUMMER is a curve over the
    # year that tops out at 0.7 and sits near 0.5 all summer, and CSP blends
    # OFF_VALUE towards VALUE by it. Taking VALUE outright gave Spa's bbgrass
    # ksDiffuse 0.0 where AC shows it 0.10, and the grass lit by sky alone.
    weight = {}
    for cs in conds.values():
        for c in cs:
            name = c.get("NAME", "").strip().upper()
            if c.get("INPUT", "").strip().upper() == "YEAR_PROGRESS" and c.get("LUT"):
                w = lut_at(c["LUT"], RACE_YEAR_PROGRESS)
                if w is not None:
                    weight[name] = w
    out = {}
    for b in blocks:
        if b.get("ACTIVE", "1").strip() == "0":
            continue
        cond = b.get("CONDITION", "").strip().upper()
        if cond and cond != "SEASON_SUMMER" and cond not in weight:
            continue
        if cond in weight and not cond.startswith("SEASON_"):
            continue
        w = weight.get(cond, 1.0) if cond else 1.0
        pats = [x.strip() for x in b.get("MATERIALS", "").split(",") if x.strip()]
        if not pats:
            continue
        rx = [re.compile("^" + re.escape(x).replace("\?", ".*") + "$", re.I) for x in pats]
        for k, key in b.items():
            if not k.startswith("KEY_"):
                continue
            if key not in ("ksDiffuse", "ksAmbient"):
                continue
            try:
                val = float(b.get("VALUE_" + k[4:], "").split(",")[0])
                off = b.get("OFF_VALUE_" + k[4:])
                if cond and off is not None:
                    off = float(off.split(",")[0])
                    val = off + (val - off) * w
            except ValueError:
                continue
            out.setdefault(tuple(x.pattern for x in rx), {})[key] = val
    return [(tuple(re.compile(p, re.I) for p in pats), vals) for pats, vals in out.items()]


def drop_far_lods(rows):
    """Remove the levels AC only shows in the distance, and draw the rest always.

    Carrying AC's lod_in/lod_out across stopped the flicker but traded it for
    pop-in, because AC fades between levels and rF2 switches hard. AC's own
    numbers are brutal without a fade: the tree trunks are culled at 15 m, the
    canopies at 30, the tyre walls at 100, the marshals at 150 and the grass at
    200, so everything visibly snaps in as you drive at it.

    A mesh with lod_in > 0 only ever appears beyond that distance, which makes
    it the far stand-in for something already drawn from zero. Dropping those
    and giving everything else no range at all means one set of geometry, drawn
    at every distance: no switch to pop and no second copy to fight over
    pixels. Laguna's eleven green billboard panels go with them, since they
    are the only thing their material draws.
    """
    dropped = 0
    primary = {}
    for row in rows:
        if not row.get("render", True) or row.get("lod_of"):
            continue
        if (row.get("lod_in") or 0.0) == 0.0:
            primary.setdefault(row["ac_material"], 0)
            primary[row["ac_material"]] += 1
    for row in rows:
        if not row.get("render", True) or row.get("lod_of"):
            continue
        if (row.get("lod_in") or 0.0) <= 0.0:
            continue
        row["render"] = False
        row["lod_of"] = "(far detail level)"
        dropped += 1
    # Whatever survives is drawn at every distance.
    for row in rows:
        if row.get("render", True) and not row.get("lod_of"):
            row["lod_in"] = 0.0
            row["lod_out"] = 0.0
    return dropped


def has_lod_range(row):
    """Does AC give this mesh a distance range of its own?

    If it does, rF2 can switch between the detail levels exactly as AC does
    and every level should be kept: dropping them loses the far geometry, and
    drawing them all at once is what made them fight. Only meshes AC leaves
    unbounded still need one of each picking.
    """
    return (row.get("lod_out") or 0.0) > 0.0


def drop_extra_lods(rows):
    """AC ships several detail levels of an object and picks one by distance.

    Drawing them all puts identical geometry in the same place: Laguna's trees
    arrive as trunk3d_B_HI and trunk3d_B_LOW six centimetres apart, and B3HI,
    B3MID and B3LOW all on the same spot. Coincident surfaces fight over every
    pixel, which is the low detail billboard flickering against the full tree.

    Keep the richest level of each group and stop drawing the rest. Grouped by
    the name with its detail suffix removed, and only where the meshes really
    do sit on top of each other, so two genuinely separate objects that happen
    to be named alike are left alone.

    This is now only the fallback for meshes AC leaves unbounded. Anything
    carrying a lod_in/lod_out pair keeps all of its levels and is separated by
    distance instead, which is both faithful and what stops the flicker.
    """
    groups = defaultdict(list)
    for row in rows:
        m = LOD_TOKEN.search(row["mesh"])
        if not m or row.get("centre") is None:
            continue
        # Where AC states a distance range, rF2 can switch exactly as AC does
        # and every level is worth keeping: deleting the far ones throws away
        # the geometry that should appear in the distance, and it was only
        # drawing them all at once that made them fight.
        if has_lod_range(row):
            continue
        # Blank the level out wherever it sits, so every level of one object
        # collapses onto the same stem.
        stem = row["mesh"][:m.start()] + "<level>" + row["mesh"][m.end():]
        groups[stem].append(row)
    dropped = 0

    for stem, members in groups.items():
        if len(members) < 2:
            continue
        best = max(members, key=lambda r: r["tris"])
        bc = best["centre"]
        for row in members:
            if row is best or not row.get("render", True):
                continue
            c = row["centre"]
            span = max(best.get("radius", 0.0), 1.0)
            if sum((a - b) ** 2 for a, b in zip(c, bc)) ** 0.5 <= span:
                row["render"] = False
                row["lod_of"] = best["mesh"]
                dropped += 1
    return dropped


def layout_models(track_dir, layout=None):
    """The models a track or layout loads, with where models.ini puts each.

    Returns (list of (kn5 path, placement or None), layout root holding data/
    and ai/, warnings). A placement is (position, rotation) as kn5.KN5 takes
    it. A model listed twice is loaded once -- Highlands' drift layout lists
    9.kn5 twice, which would draw everything in it twice and z-fight.
    """
    folder = os.path.basename(os.path.normpath(os.path.abspath(track_dir)))
    if layout:
        ini = os.path.join(track_dir, "models_%s.ini" % layout)
        root = os.path.join(track_dir, layout)
    else:
        ini = os.path.join(track_dir, "models.ini")
        root = track_dir
    models = read_ini(ini)
    out, warn, seen = [], [], set()
    for sec in models.sections():
        if not sec.startswith("MODEL_"):
            continue
        f = (models[sec].get("FILE") or "").strip()
        if not f:
            continue
        if f.lower() in seen:
            warn.append("%s listed more than once, loaded once" % f)
            continue
        seen.add(f.lower())

        def vec(key):
            raw = (models[sec].get(key) or "0,0,0").replace(" ", "").split(",")
            v = [float(x) if x else 0.0 for x in raw[:3]]
            return v + [0.0] * (3 - len(v))
        pos, rot = vec("POSITION"), vec("ROTATION")
        place = None
        if any(pos) or any(rot):
            place = (pos, rot)
            if rot[1] or rot[2]:
                # Only the turn about the vertical has a stock model to
                # measure the convention on (kn5.placement_matrix).
                warn.append("%s ROTATION=%s: only the first number (heading) is "
                            "applied, the other two are not" % (f, rot))
        path = os.path.join(track_dir, f)
        if os.path.exists(path):
            out.append((path, place))
    if not out and os.path.exists(os.path.join(track_dir, folder + ".kn5")):
        out = [(os.path.join(track_dir, folder + ".kn5"), None)]
    return out, root, warn


def layout_files(track_dir, layout=None):
    """layout_models without the placements: (kn5 paths, layout root, warnings)."""
    models, root, warn = layout_models(track_dir, layout)
    return [p for p, _ in models], root, warn


def placements(track_dir, layout=None):
    """{kn5 path: placement} for the models models.ini moves, for kn5.KN5."""
    return {p: pl for p, pl in layout_models(track_dir, layout)[0] if pl}


def lighting(track_dir):
    """AC's own sun for this track, in degrees above the horizon and around.

    Authored per track: Laguna asks for 30 degrees, drift for 35 at a heading
    of 45. Ours sat at 72, nearly overhead, which lights a flat road and a
    banked gravel trap almost equally -- the reason the run off read dark
    against the road when AC has it the brighter of the two, and the reason
    the hills came out flat enough to look like mud.
    """
    path = os.path.join(track_dir, "data", "lighting.ini")
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8", errors="replace"):
        key, _, value = line.partition("=")
        key = key.strip().upper()
        if key in ("SUN_PITCH_ANGLE", "SUN_HEADING_ANGLE"):
            try:
                out[key.lower()] = float(value.strip())
            except ValueError:
                pass
    return out


def uv_metres(node, cap=2000):
    """How many world metres one UV unit covers, along u and along v.

    Solves the triangle's UV to world Jacobian, which is the only way to see
    that a road is mapped 171 metres to a unit one way and 12 the other.
    """
    import math
    out = []
    idx = node.indices
    ntri = node.index_count // 3
    if ntri < 1:
        return out
    step = max(1, ntri // cap)
    m = world_scale(node)
    for t in range(0, ntri, step):
        i0, i1, i2 = idx[t * 3], idx[t * 3 + 1], idx[t * 3 + 2]
        try:
            p0, p1, p2 = node.verts[i0], node.verts[i1], node.verts[i2]
            (u0, v0), (u1, v1) = node.uvs[i0], node.uvs[i1]
            (u2, v2) = node.uvs[i2]
        except (IndexError, ValueError):
            continue
        e1 = [(p1[k] - p0[k]) * m for k in range(3)]
        e2 = [(p2[k] - p0[k]) * m for k in range(3)]
        du1, dv1 = u1 - u0, v1 - v0
        du2, dv2 = u2 - u0, v2 - v0
        det = du1 * dv2 - du2 * dv1
        if abs(det) < 1e-12:
            continue
        r = 1.0 / det
        lu = math.sqrt(sum(((dv2 * e1[k] - dv1 * e2[k]) * r) ** 2
                           for k in range(3)))
        lv = math.sqrt(sum(((du1 * e2[k] - du2 * e1[k]) * r) ** 2
                           for k in range(3)))
        if 1e-3 < lu < 1e5 and 1e-3 < lv < 1e5:
            out.append((lu, lv))
    return out


def world_scale(node):
    """Uniform scale this node inherits, so the metres above are real ones."""
    scale = 1.0
    n = node
    while n is not None:
        if n.matrix:
            row = n.matrix[0:3]
            s = (row[0] ** 2 + row[1] ** 2 + row[2] ** 2) ** 0.5
            if s > 1e-6:
                scale *= s
        n = n.parent
    return scale


def ac_normals_up(node, samples=400):
    """Share of the mesh's authored vertex normals within ~8 degrees of up."""
    ns = node.normals
    if not ns:
        return 0.0
    step = max(1, len(ns) // samples)
    pick = ns[::step]
    return sum(1 for n in pick if n[1] > 0.99) / float(len(pick))


def card_height(node, samples=400):
    """Median vertical extent of a mesh's triangles, in metres.

    Tells grass cards from tree cards where nothing else does: Laguna draws
    its BBgrass on ksPerPixelAT with real face normals, like a tree would.
    """
    idx, verts = node.indices, node.verts
    total = (node.index_count or 0) // 3
    if not total or not idx or not verts:
        return 0.0
    step = max(1, total // samples)
    hs = []
    for t in range(0, total, step):
        ys = [verts[idx[t * 3 + k]][1] for k in range(3)]
        hs.append(max(ys) - min(ys))
    hs.sort()
    return hs[len(hs) // 2]


def upward_fraction(node, samples=200):
    """Share of a mesh's triangles that face upwards.

    Bounding boxes are no good for this: a row of buildings scattered along a
    straight is wide and shallow, and reads as flat. Face normals do not lie.
    """
    idx = node.indices
    verts = node.verts
    total = node.index_count // 3
    if not total:
        return 0.0
    step = max(1, total // samples)
    up = seen = 0
    for t in range(0, total, step):
        a = verts[idx[t * 3]]
        b = verts[idx[t * 3 + 1]]
        c = verts[idx[t * 3 + 2]]
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        length = (nx * nx + ny * ny + nz * nz) ** 0.5
        if length < 1e-9:
            continue
        seen += 1
        if abs(ny) / length > 0.8:
            up += 1
    return (float(up) / seen) if seen else 0.0



def racing_line(track_dir):
    """AC's own lap line, used to tell driving surfaces from scenery."""
    path = os.path.join(track_dir, "ai", "fast_lane.ai")
    if not os.path.exists(path) or os.path.getsize(path) < 64:
        return []
    with open(path, "rb") as f:
        d = f.read()
    ver, count, _a, _b = struct.unpack_from("<4i", d, 0)
    if ver != 7 or count <= 0 or 16 + count * 20 > len(d):
        return []
    step = max(1, count // 400)
    return [struct.unpack_from("<3f", d, 16 + i * 20)
            for i in range(0, count, step)]


def read_ini(path):
    cp = configparser.ConfigParser(
        strict=False, interpolation=None, comment_prefixes=("#", ";", "//"))
    cp.optionxform = str
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            lines = f.readlines()
    except FileNotFoundError:
        return cp
    # AC's own INI reader ignores preamble lines before the first [SECTION]
    # (e.g. Riverside's surfaces.ini starts with a bare "V1.0" line) and stray
    # divider lines without '=' (e.g. "-----"), whereas Python's configparser
    # raises MissingSectionHeaderError or ParsingError.
    first = next((i for i, line in enumerate(lines)
                  if line.lstrip().startswith("[")), len(lines))
    cleaned = []
    for line in lines[first:]:
        s = line.lstrip()
        if not s or s.startswith(("#", ";", "//")):
            continue
        if s.startswith("[") or "=" in s:
            cleaned.append(s)
    cp.read_string("".join(cleaned), source=path)
    return cp


def _iter_ini_sections(path):
    """Yield (section_name, dict_of_kv) in file order without merging duplicate headers.

    AC tracks occasionally duplicate a [SURFACE_N] header by typo (e.g.
    Battenbergring has two [SURFACE_8] sections for PATCH and PITLANE).
    Python's ConfigParser merges duplicate headers and silently drops the
    earlier surface KEY.
    """
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
            lines = f.readlines()
    except FileNotFoundError:
        return
    sec = None
    kv = {}
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(("#", ";", "//")):
            continue
        if line.startswith("[") and "]" in line:
            if sec is not None:
                yield sec, kv
            sec = line[1:line.index("]")].strip()
            kv = {}
        elif sec is not None and "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    if sec is not None:
        yield sec, kv


def load_surfaces(track_dir, ac_root=None, work_dir=None):
    """Global AC surfaces plus the track's own overrides, keyed by KEY."""
    out = OrderedDict()
    paths = [
        steam_paths.resolve_surfaces_ini(ac_root, work_dir=work_dir),
        os.path.join(track_dir, "data", "surfaces.ini"),
    ]
    for path in paths:
        for sec, kv in _iter_ini_sections(path):
            if not sec.startswith("SURFACE_"):
                continue
            key = kv.get("KEY", "").strip()
            if not key:
                continue
            out[key] = {
                "friction": float(kv.get("FRICTION", "1.0") or 1.0),
                "valid": kv.get("IS_VALID_TRACK", "0").strip() == "1",
                "pitlane": kv.get("IS_PITLANE", "0").strip() == "1",
            }
    return out


def key_stem(key):
    """A surface key as a mesh name carries it: upper case, digits taken off.

    Some tracks write the mesh's digit into the key itself: Fuji and COTA
    declare KEY=1ASPHALT, 1CURB, 1OFFTRACK for meshes named 1ASPHALT, 1CURB...
    The mesh name loses its digits before it is compared, so those keys never
    matched: Fuji had no road at all (make_aiw stopped with "no ROAD meshes
    found") and COTA 2,719 drivable triangles where it has 71,286. Seven of
    79 tracks write a key this way. Measured on them, every mesh a digit key
    reaches this way also starts with the key exactly as written, bar 884
    triangles on COTA (01ASPHALT9000 for 1ASPHALT) and 392 on tajo (2PIT for
    1PIT).
    """
    return key.upper().lstrip("0123456789")


def surface_for_mesh(name, keys):
    """AC physics meshes are named <digits><SURFACE_KEY><suffix>.

    Returns (key, is_physical). Longest key wins so KERB beats a shorter match.
    """
    m = DIGIT_PREFIX.match(name)
    if not m:
        return None, False
    rest = m.group(2).upper()
    best = None
    for k in keys:
        stem = key_stem(k)
        if stem and rest.startswith(stem) and (
                best is None or len(stem) > len(key_stem(best))):
            best = k
    if best is not None:
        return best, True
    # AC only lists drivable surfaces in surfaces.ini, but any mesh with a
    # numeric prefix is collidable. Walls and barriers land here, so fall back
    # to the surface names rF2 itself knows about.
    for k in SURFACE_MAP:
        if rest.startswith(k) and (best is None or len(k) > len(best)):
            best = k
    return best, True


def safe(s):
    return re.sub(r"[^A-Za-z0-9_]", "_", s)


# The material coefficients carried into the mapping (plus every mult*).
CARRIED_PROPS = ("magicMult", "ksDiffuse", "ksAmbient", "ksSpecular",
                 "ksSpecularEXP",
                 # AC's grazing angle sheen, which rF2 has fields for and we
                 # were dropping on the floor. The road asks for a 4x boost.
                 "fresnelC", "fresnelEXP", "fresnelMaxLevel",
                 "tarmacSpecularMultiplier", "ksAlphaRef", "alpha",
                 "useDetail", "detailUVMultiplier")


def carried_props(mat):
    return {k: v for k, v in mat.props.items()
            if k.startswith("mult") or k in CARRIED_PROPS}


class Materials:
    """Which material a mesh really has, across all of a layout's files.

    AC materials belong to their kn5; only the name is shared. Every later
    step took the first definition it met under a name, so on Laguna the
    `tyres` of a second file (128 meshes, 2.2M triangles, ksDiffuse 0.3) were
    lit with the first file's 0.5. 37 of 79 tracks define a name differently
    in two files of one layout. A definition that differs in anything the
    converter carries gets a key and an rF2 material of its own; identical
    ones still share one.

    rF2 names are kept apart the same way. Sanitising alone merged names that
    differ only in punctuation or case (6 tracks, Laguna and Spa among them),
    and the textures baked per material are files, where case does not count.
    """

    def __init__(self):
        self.defs = {}          # AC name -> definitions met, in order
        self.keys = {}          # (AC name, definition number) -> key
        self.names = {}         # (key, surface prefix) -> rF2 material name
        self.taken = set()

    def key(self, mat):
        sig = (mat.shader, mat.blend, mat.alpha_tested, mat.depth_mode,
               tuple(sorted(mat.textures.items())),
               tuple(sorted((k, repr(v)) for k, v in carried_props(mat).items())))
        defs = self.defs.setdefault(mat.name, [])
        if sig not in defs:
            defs.append(sig)
        ident = (mat.name, defs.index(sig))
        if ident not in self.keys:
            # The first definition keeps the plain name.
            key = mat.name if not ident[1] else "%s #%d" % (mat.name, ident[1] + 1)
            while key in self.keys.values():
                key += "+"
            self.keys[ident] = key
        return self.keys[ident]

    def rf2_name(self, key, ac_name, prefix=None):
        ident = (key, prefix)
        if ident not in self.names:
            base = safe(ac_name) if prefix is None else "%s_%s" % (prefix, safe(ac_name))
            if base.upper() in {"NULL", "NONE", "NIL", "EMPTY"}:
                base = "mat_" + base.lower()
            name, i = base, 1
            while name.lower() in self.taken:
                i += 1
                name = "%s_%d" % (base, i)
            self.taken.add(name.lower())
            self.names[ident] = name
        return self.names[ident]


def load_groove_mins(layout_root, track_dir=None):
    """Read ``[GROOVE_*]`` minimum opacities from AC's ``data/groove.ini``.

    Returns a dict mapping lowercased groove mesh names to their ``MIN`` alpha
    (default 0.0 when omitted).
    """
    mins = {}
    candidates = []
    for root in (layout_root, track_dir):
        if root:
            p = os.path.join(root, "data", "groove.ini")
            if p not in candidates and os.path.isfile(p):
                candidates.append(p)
    for path in candidates:
        cp = configparser.ConfigParser(strict=False, interpolation=None)
        try:
            cp.read(path, encoding="utf-8-sig")
        except Exception:
            continue
        for sec in cp.sections():
            if not sec.upper().startswith("GROOVE_"):
                continue
            name = (cp.get(sec, "NAME", fallback="") or "").strip()
            if not name:
                continue
            try:
                min_v = float(cp.get(sec, "MIN", fallback="0"))
            except ValueError:
                min_v = 0.0
            mins.setdefault(name.casefold(), min_v)
    return mins


def is_invisible_alpha_material(mat, mesh_name="", groove_mins=None):
    """Return True for AC ``ksPerPixelAlpha`` meshes authored at ``alpha == 0``.

    Tracks such as ``90sgdsp_imosenotaki`` ship secondary dynamic rubber groove
    meshes (e.g. ``GROOVE1`` with ``alpha=0.0`` and ``groove.ini`` ``MIN=0``)
    coplanar with an active groove mesh (``DARKGROOVE``). Exporting an ``alpha=0``
    mesh at full texture alpha causes Z-fighting and brightness flicker across
    the road.
    """
    if (getattr(mat, "shader", None) or "").lower() != "ksperpixelalpha":
        return False
    props = getattr(mat, "props", None) or {}
    if "alpha" not in props:
        return False
    try:
        alpha_val = float(props["alpha"])
    except (TypeError, ValueError):
        return False
    if alpha_val > 0.001:
        return False
    if groove_mins and mesh_name:
        if groove_mins.get(mesh_name.casefold(), 0.0) > 0.01:
            return False
    return True


def node_is_renderable(node):
    """Return True when a KN5 mesh node should be rendered in-game.

    AC skips rendering when a mesh has visible=0, renderable=0, or active=0
    (or an inactive ancestor node), while still using leading-digit meshes
    such as 1ROAD / 1WALL for collision.
    """
    if not (getattr(node, "visible", 1) and getattr(node, "renderable", 1)):
        return False
    if (getattr(node, "name", "") or "").upper().startswith("AC_"):
        return False
    cur = node
    while cur is not None:
        if not getattr(cur, "active", 1):
            return False
        cur = getattr(cur, "parent", None)
    return True


def write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def extract_textures(kn5_paths, tex_dir, names):
    n = 0
    for path in kn5_paths:
        if not os.path.exists(path):
            continue
        for name, blob in embedded_textures(path):
            with open(os.path.join(tex_dir, names.get(name, name)), "wb") as o:
                o.write(blob)
            n += 1
    return n


def loose_textures(track_dir, tex_dir, names, layout_root=None):
    """Use the full textures a track ships beside its kn5 files.

    Some mods embed tiny placeholders in the kn5 (ek_nagao: 1x1 PNGs;
    rsr_scotkart_remaster: 4x4 grey DDS stubs) and ship the real images, up to
    45 MB each, in ``<track>/texture`` or ``<track>/extension`` under the same
    names. Taking the placeholders gave blank grey or 1x1 textures.
    In ``texture/``, any bigger file replaces an embedded one. In
    ``extension/``, only tiny embedded stubs (<= 512 bytes) are replaced so
    per-material CSP overrides never clobber real embedded KN5 textures.
    """
    names_ci = {k.lower(): v for k, v in names.items()}
    folders = [(os.path.join(track_dir, "texture"), False)]
    ext_dirs = [os.path.join(track_dir, "extension")]
    if layout_root:
        lay_ext = os.path.join(layout_root, "extension")
        if os.path.normcase(os.path.abspath(lay_ext)) != os.path.normcase(os.path.abspath(ext_dirs[0])):
            ext_dirs.append(lay_ext)
    for d in ext_dirs:
        folders.append((d, True))

    n = 0
    for folder, stubs_only in folders:
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            src = os.path.join(folder, name)
            if not os.path.isfile(src):
                continue
            mapped = names.get(name) or names_ci.get(name.lower()) or name
            dst = os.path.join(tex_dir, mapped)
            if not os.path.exists(dst):
                continue
            dst_size = os.path.getsize(dst)
            if stubs_only and dst_size > _STUB_TEXTURE_MAX_BYTES:
                continue
            if os.path.getsize(src) > dst_size:
                shutil.copyfile(src, dst)
                n += 1
    return n


def needs_blend(mat, alpha):
    """Blend only where AC blends, and only if there is transparency to show.

    Alpha tested materials count too. rF2 has no separate alpha test blend
    mode: a cut-out is a transparency material with a non-zero Alpha_Reference,
    and the two go together. Dropping the transparency and setting only the
    reference stopped the alpha channel being read at all, and every tree and
    fence drew as the solid rectangle its quad really is.

    In AC's ksPerPixelMultiMap* shaders, txDiffuse.a is the detail-map blend
    mask and pixel output alpha comes from txNormal.a instead.
    """
    if not (mat.alpha_tested or mat.blend):
        return False
    if "multimap" in (getattr(mat, "shader", None) or "").lower():
        tex = mat.textures.get("txNormal")
        if not tex or tex.lower().startswith("null"):
            return False
    else:
        tex = mat.textures.get("txDiffuse")
    pct = alpha.get(tex) if tex else None
    if pct is None:
        return True
    return (100.0 - pct) >= MIN_TRANSPARENT_PCT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("track_dir")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--ac-root",
                    default=steam_paths.AC_DIR)
    ap.add_argument("--textures", action="store_true")
    ap.add_argument("--layout", default=None,
                    help="for a multi-layout track: the part after models_ in models_<layout>.ini")
    ap.add_argument("--tdf-template",
                    default=steam_paths.TERRAIN_TDF,
                    help="known-good terrain file to patch grip values into")
    args = ap.parse_args()

    track_dir = os.path.abspath(args.track_dir)
    track_id = os.path.basename(track_dir.rstrip("\\/"))
    if args.layout:
        track_id = "%s_%s" % (track_id, args.layout)
    kn5_paths, layout_root, warnings = layout_files(track_dir, args.layout)
    placed = placements(track_dir, args.layout)
    for w in warnings:
        print("   WARNING %s" % w)
    out_dir = args.out or os.path.join(steam_paths.WORK_ROOT, track_id)
    os.makedirs(out_dir, exist_ok=True)

    surfaces = load_surfaces(layout_root, args.ac_root, work_dir=out_dir)
    print("surface keys: %s" % ", ".join(surfaces))


    embedded_sizes = {}
    alpha = texture_alpha_stats(kn5_paths, sizes_out=embedded_sizes)
    known_textures = {k.lower(): k for k in alpha}
    csp_extra_files = {}
    hidden_mesh_rx, hidden_mat_rx = csp_hidden_meshes(
        track_dir, args.ac_root, layout_root=layout_root
    )
    anim_move_rx = csp_animated_move_along_nodes(
        track_dir, args.ac_root, layout_root=layout_root
    )
    shader_rules = csp_shader_replacements(
        track_dir, args.ac_root, layout_root=layout_root
    )
    groove_mins = load_groove_mins(layout_root, track_dir)
    csp_hidden_count = 0
    csp_anim_hidden_count = 0
    zero_alpha_hidden_count = 0
    csp_shader_count = 0

    variants = OrderedDict()
    mesh_rows = []
    unmatched = defaultdict(int)
    materials = Materials()

    for fi, path in enumerate(kn5_paths):
        if not os.path.exists(path):
            print("  skip missing %s" % os.path.basename(path))
            continue
        k = KN5(path, geometry=True, placement=placed.get(path))
        print("%s: %d materials, %d textures, version %d"
              % (os.path.basename(path), len(k.materials), len(k.textures), k.version))
        ordinal = -1
        for n in k.walk():
            if n.type not in (2, 3):
                continue
            ordinal += 1
            mat = k.materials[n.material_id]
            eff_cast_shadows = bool(n.cast_shadows)
            if shader_rules:
                mat, eff_cast_shadows, _sr_changed = apply_csp_shader_replacements(
                    mat, n.name, eff_cast_shadows, shader_rules,
                    known_textures=known_textures,
                    extra_files=csp_extra_files,
                    embedded_sizes=embedded_sizes,
                )
                if _sr_changed:
                    csp_shader_count += 1
            mat_key = materials.key(mat)
            key, physical = surface_for_mesh(n.name, list(surfaces.keys()))
            if physical and key is None:
                unmatched[re.sub(r"^\d+", "", n.name)] += 1
            if physical:
                prefix = SURFACE_MAP.get(key_stem(key or ""), DEFAULT_PREFIX)
                rf2_mat = materials.rf2_name(mat_key, mat.name, prefix)
            else:
                rf2_mat = materials.rf2_name(mat_key, mat.name)
            variants[(mat_key, key)] = rf2_mat
            csp_hidden = (
                any(rx.match(n.name) for rx in hidden_mesh_rx)
                or any(rx.match(mat.name) for rx in hidden_mat_rx)
            )
            csp_anim_hidden = _node_or_ancestor_matches(n, anim_move_rx)
            zero_alpha_hidden = is_invisible_alpha_material(mat, n.name, groove_mins)
            base_render = node_is_renderable(n)
            if base_render and csp_hidden:
                csp_hidden_count += 1
            elif base_render and csp_anim_hidden:
                csp_anim_hidden_count += 1
            elif base_render and zero_alpha_hidden:
                zero_alpha_hidden_count += 1
            mesh_rows.append({
                "mesh": n.name,
                # Which mesh this is: its file (index into "kn5") and its
                # place among that file's meshes, in walk order. AC does not
                # keep mesh names unique, and every step used to look a mesh
                # up by name: the last row of a name answered for all of
                # them. Spa's `D` (13,795 triangles of metals1) was exported
                # with the trees2 of another `D`; 25 of 79 tracks have meshes
                # that took another's material, collision or visibility,
                # Battersea 2,383 of them.
                "id": "%d:%d" % (fi, ordinal),
                "ac_material": mat.name,
                # The material's definition, where two files of the layout
                # give one name different ones (see Materials). The AC name
                # for the first; CSP's patterns match "ac_material".
                "material_key": mat_key,
                "shader": mat.shader,
                "surface": key,
                "physical": physical,
                "rf2_material": rf2_mat,
                "tris": n.index_count // 3,
                "transparent": bool(mat.blend),
                "render": (base_render and not csp_hidden
                           and not csp_anim_hidden and not zero_alpha_hidden),
                "alpha_test": bool(mat.alpha_tested),
                # AC's per-mesh flag; the scene file makes these shadow casters.
                "cast_shadows": eff_cast_shadows,
                # AC's depth modes: 0 writes depth normally, anything else is a
                # decal laid onto another surface -- the racing line rubber,
                # the sand trap borders. Coplanar with what they sit on, so
                # they need lifting off it or the two fight over every pixel.
                # Active groove.ini overlays also lift cleanly even if depth_mode=0.
                "decal": bool(mat.depth_mode) or (n.name.casefold() in groove_mins),
                # Big and see-through is a painted backdrop -- unless AC lays
                # it onto another surface. The racing line rubber follows the
                # whole lap, so its radius is as big as any tree line: Spa's
                # groove1/groove2 were filed as backdrops, geometrically cut,
                # overflowed and never exported, and Silverstone's grass
                # border went the same way. Every rubber strip on all three
                # tracks is a decal and no backdrop is.
                "backdrop": bool(needs_blend(mat, alpha) and not mat.depth_mode
                                 and (n.radius or 0.0) > BACKDROP_RADIUS),
                "needs_blend": needs_blend(mat, alpha)
                               and not ((n.radius or 0.0) > BACKDROP_RADIUS
                                        and not mat.depth_mode),
                "radius": float(getattr(n, "radius", 0.0) or 0.0),
                # AC's own switching distances, in metres. track_hi_1_SUB7
                # draws out to 500 and track_low_014_SUB1 from 450 to 1000, so
                # in AC the two coincide only across a 50 m band. We were
                # ignoring both numbers and drawing every detail level at once,
                # which is why coplanar copies fought over pixels: that is the
                # flicker. rF2 takes the same pair as LODIn/LODOut.
                "lod_in": float(getattr(n, "lod_in", 0.0) or 0.0),
                "lod_out": float(getattr(n, "lod_out", 0.0) or 0.0),
                "centre": mesh_centre(n),
                # Which way the surface faces. A grass sheet draped over the
                # terrain is not the same thing as a grass billboard, and they
                # want opposite alpha thresholds, so measure it rather than
                # reading the material name.
                "upward": round(upward_fraction(n), 3),
                # Share of AC's own vertex normals pointing straight up. AC
                # authors grass, crowds and hedges that way so they light
                # like the ground; verify_install uses it to tell that apart
                # from the exporter writing "up" for everything.
                "ac_normals_up": round(ac_normals_up(n), 3),
                "card_height": round(card_height(n), 3),
                "textures": mat.textures,
                "props": carried_props(mat),
            })

    if csp_hidden_count:
        print("csp hidden: %d mesh(es) via ext_config.ini [MESH_ADJUSTMENT]" % csp_hidden_count)
    if csp_anim_hidden_count:
        print("csp animated: hid %d MOVE_ALONG staged actor mesh(es) via ext_config.ini [ANIMATED]"
              % csp_anim_hidden_count)
    if zero_alpha_hidden_count:
        print("zero alpha: hid %d ksPerPixelAlpha mesh(es) with alpha=0" % zero_alpha_hidden_count)
    if csp_shader_count:
        print("csp shader: %d mesh(es) updated via ext_config.ini [SHADER_REPLACEMENT]" % csp_shader_count)

    tex_names = texture_filenames(sorted(set(alpha) | set(csp_extra_files)))

    # How much UV a metre of track covers, per material. A texture only looks
    # sharp if enough of its texels land on each metre, and AC maps some
    # surfaces with one copy stretched over the whole circuit.
    import statistics as _stats
    spans = defaultdict(list)
    per_axis = defaultdict(list)
    small_per_axis = defaultdict(list)
    flatness = defaultdict(list)
    small_flatness = defaultdict(list)
    near = defaultdict(list)
    line_pts = racing_line(layout_root)
    # Sampled in world space so the coplanar test below can tell a second copy
    # of a surface from a separate object that merely sits near it.
    # Each mesh by its id. Looked up by name, a group node named like the
    # mesh under it (Yas Marina: 984 meshes, 65% of the triangles; 21 of 79
    # tracks) was sampled in the mesh's place and, having no geometry, left
    # it without points: out of the coplanar test, the rubber vote and the
    # backdrop test.
    row_at = {m["id"]: m for m in mesh_rows}
    world_pts = {}
    world_tris = {}
    uv_seen = {}
    for fi, path in enumerate(kn5_paths):
        if not os.path.exists(path):
            continue
        model = KN5(path, geometry=True, placement=placed.get(path))
        ordinal = -1
        for n in model.walk():
            if n.type not in (2, 3):
                continue
            ordinal += 1
            row = row_at["%d:%d" % (fi, ordinal)]
            if row.get("render", True):
                world_pts[row["id"]] = world_points(n, samples=1500)
                uv_samples(n, uv_seen, row["id"])
                if not row.get("decal") and not row.get("needs_blend"):
                    world_tris[row["id"]] = extract_world_triangles(n)
            if not n.uvs or not n.verts:
                continue
            us = [u for u, _v in n.uvs]
            vs_uv = [v for _u, v in n.uvs]
            xs = [p2[0] for p2 in n.verts]
            zs = [p2[2] for p2 in n.verts]
            du = max(us) - min(us)
            dv = max(vs_uv) - min(vs_uv)
            span = ((max(xs) - min(xs)) ** 2 + (max(zs) - min(zs)) ** 2) ** 0.5
            if span > 20 and du > 0.05:
                # By the AC name, across its definitions (see Materials).
                # Split per definition these medians rest on too few meshes:
                # Silverstone's Curb_new has two more definitions on one
                # physics mesh each, and without those two its kerbs' median
                # flatness fell from 0.987 to 0.859 -- no longer ground.
                name = row["ac_material"]
                spans[name].append(du / span)
                per_axis[name].extend(uv_metres(n))
                flatness[name].append(upward_fraction(n))
                if line_pts:
                    # Share of the mesh that lies close to the lap line. Using
                    # the mesh centre instead would call a terrain sheet
                    # spanning the whole site a driving surface, because its
                    # middle happens to sit near the track.
                    vs = n.verts
                    step = max(1, len(vs) // 60)
                    close = total = 0
                    for vi in range(0, len(vs), step):
                        vx, vz = vs[vi][0], vs[vi][2]
                        d2 = min((vx - q[0]) ** 2 + (vz - q[2]) ** 2 for q in line_pts)
                        total += 1
                        if d2 < 25.0 ** 2:
                            close += 1
                    near[name].append(float(close) / total if total else 0.0)
            elif span > 1.0 and max(du, dv) > 0.05:
                # Fallback UV scale and flatness for short road strips (e.g.
                # start/finish or sector lines <= 20 m) that have no larger
                # mesh of the same material.
                name = row["ac_material"]
                small_per_axis[name].extend(uv_metres(n))
                small_flatness[name].append(upward_fraction(n))
    uv_per_m = {name: _stats.median(v) for name, v in spans.items() if v}
    # Metres per UV unit along each axis separately. A road is mapped with one
    # unit running the length of the straight and a fraction of a unit across
    # it, so a single figure tiles a detail texture fourteen times too coarsely
    # one way and too finely the other. Both axes, or the grain is smeared.
    axis_m = {}
    for name in set(per_axis) | set(small_per_axis):
        pairs = per_axis.get(name) or small_per_axis.get(name)
        if not pairs:
            continue
        axis_m[name] = (_stats.median([u for u, _v in pairs]),
                        _stats.median([v for _u, v in pairs]))
    ground = {name: _stats.median(v) > 0.9 for name, v in flatness.items() if v}

    # Tiling a texture forces its base to one flat colour, which is fine for a
    # road but destroys terrain, where the colour itself is the content. Only
    # surfaces that lie along the racing line are treated as driving surfaces.
    line = racing_line(layout_root)
    near_line = {}
    if line:
        for name, dists in near.items():
            near_line[name] = _stats.median(dists) > 0.7
    else:
        near_line = dict(ground)
    for m in mesh_rows:
        m["uv_per_m"] = uv_per_m.get(m["ac_material"], 0.0)
        mu, mv = axis_m.get(m["ac_material"], (0.0, 0.0))
        m["m_per_u"], m["m_per_v"] = mu, mv
        # Repeating a texture only makes sense on ground-like surfaces. A
        # building facade carries unique content and must never be tiled.
        m["ground_like"] = bool(ground.get(m["ac_material"], False))
        # The median share of this material's triangles facing up, kept as a
        # number as well as the strict ground_like flag. The exporter needs to
        # tell a flat surface from an upright one: flat ground keeps rF2's
        # plain 1.0, while a wall, a grandstand or a tree trunk has its
        # reflectance aimed at rF2's albedo band.
        _f = flatness.get(m["ac_material"]) or small_flatness.get(m["ac_material"])
        m["flatness"] = round(_stats.median(_f), 3) if _f else 0.0
        m["track_surface"] = bool(near_line.get(m["ac_material"], False))

    extra = drop_extra_lods(mesh_rows)
    if extra:
        print("  detail levels: kept the richest of each, stopped drawing %d" % extra)
    drop_coplanar_duplicates(mesh_rows, world_pts)
    far = drop_far_lods(mesh_rows)
    if far:
        print("   far detail levels: stopped drawing %d (AC only shows these "
              "beyond a distance; rF2 switches hard and it pops)" % far)
    csp = csp_adjustments(track_dir, args.ac_root)
    if not csp_config_paths(track_dir, args.ac_root):
        # CSP fetches a track's config the first time the track is loaded in
        # AC, into extension/config/tracks/loaded. Silverstone was converted
        # before it had been loaded once, so it came out without CSP's
        # darker asphalt, grass and trees and nothing said so.
        print("   WARNING no CSP config for this track: load it once in AC with "
              "CSP enabled, then convert again, or it will not match what you see in AC")
    hit = set()
    for m in mesh_rows:
        for rxs, vals in csp:
            if any(r.match(m["ac_material"]) for r in rxs):
                for key, val in vals.items():
                    m["props"]["csp_" + key] = val
                hit.add(m["ac_material"])
    if hit:
        print("   CSP material overrides found for: %s" % ", ".join(sorted(hit)))
    gfx = csp_grass_fx(track_dir, args.ac_root)
    for m in mesh_rows:
        m["grass_fx"] = any(r.match(m["ac_material"]) for r in gfx)
    if gfx:
        print("   CSP GrassFX grows on: %s" % ", ".join(sorted(
            {m["ac_material"] for m in mesh_rows if m["grass_fx"]})))
    # Road dressing laid along the lap is not a horizon (ALONG_LAP). Only a
    # mesh that needed blending could be a backdrop, so it goes back to that.
    along = [m for m in mesh_rows if m["backdrop"]
             and lap_share(world_pts.get(m["id"]), line_pts) >= ALONG_LAP]
    for m in along:
        m["backdrop"] = False
        m["needs_blend"] = True
    if along:
        print("   blended like AC, not backdrops (they lie along the lap): %s"
              % ", ".join(m["mesh"] for m in along))
    # The far mountains are a painted strip whose sky is clear. They used to
    # be cut by deleting transparent triangles, because the alpha test flag
    # was unknown; a triangle straddling the ridge stayed whole and its sky,
    # stored as pale blue-white [177 208 237], drew as a white band above the
    # mountains. Colour keying is known now, so the backdrop goes through the
    # cut-out path like the trees: opaque, depth writing, sorted behind
    # everything, with the silhouette cut per pixel.
    for m in mesh_rows:
        if m.get("backdrop"):
            m["alpha_test"] = True
    fix_coincident_triangles(mesh_rows, world_tris, line_pts=line_pts)
    world_tris.clear()
    under = surfaces_under_rubber(mesh_rows, world_pts)
    under = expand_under_rubber_family(mesh_rows, under, world_pts, line_pts)
    for m in mesh_rows:
        m["under_rubber"] = m["material_key"] in under
    if under:
        print("   surfaces under the racing line rubber: %s" % ", ".join(sorted(under)))
    by_mat_uv = {}
    for mesh_id, pts in uv_seen.items():
        lst = by_mat_uv.setdefault(row_at[mesh_id]["material_key"], [])
        if len(lst) < 1500:
            lst.extend(pts[:1500 - len(lst)])

    phys = [m for m in mesh_rows if m["physical"]]
    ac_mats = {m["ac_material"] for m in mesh_rows}
    print("meshes: %d total, %d physical" % (len(mesh_rows), len(phys)))
    print("material variants: %d needed from %d AC materials"
          % (len(variants), len(ac_mats)))
    split = defaultdict(set)
    for (mat, key) in variants:
        split[mat].add(key)
    for mat, keys in sorted(split.items()):
        if len(keys) > 1:
            print("  split '%s' across surfaces: %s"
                  % (mat, ", ".join(str(x) for x in sorted(keys, key=str))))
    if unmatched:
        # One line, so build_track's end-of-run summary carries the names.
        top = sorted(unmatched.items(), key=lambda x: -x[1])[:10]
        print("WARNING %d physical mesh name(s) match no AC surface, driven as "
              "plain road: %s" % (len(unmatched), ", ".join(
                  "%s x%d" % (n, c) for n, c in top)))

    # Terrain definition. Rather than author one from scratch, patch rF2's own
    # file: it already defines every surface type correctly, so we only swap in
    # the grip values AC specifies for this track.
    used = OrderedDict()
    for m in phys:
        prefix = m["rf2_material"].split("_", 1)[0]
        used.setdefault(prefix, m["surface"])
    grip, drivable = {}, []
    for prefix, key in used.items():
        info = surfaces.get(key or "", {"friction": 1.0, "valid": False})
        grip[prefix] = info["friction"]
        if info.get("valid"):
            drivable.append(prefix.lower())
    tdf_text, applied = patch_tdf(args.tdf_template, grip, drivable)
    write(os.path.join(out_dir, track_id + ".tdf"), tdf_text)
    for prefix, dry in sorted(applied.items()):
        print("  terrain %-8s dry grip %.3f (from AC)" % (prefix, dry))
    missing = [p for p in grip if p not in applied]
    if missing:
        # Expected for barriers: you hit them, you do not drive on them.
        print("  no grip block for %s (not drivable in AC, so that is right)"
              % ", ".join(missing))

    # scene file, collision only on physical meshes
    scn = ["// generated from %s" % track_id,
           "MASFile=%s.mas" % track_id, "",
           "Environment", "{", "  Fog=(0.0)", "}", ""]
    for m in mesh_rows:
        scn.append("Instance=%s" % safe(m["mesh"]))
        scn.append("{")
        if not m.get("render", True):
            scn.append("  Render=False Change=False")
            scn.append("  MeshFile=%s.gmt CollTarget=%s HATTarget=%s"
                       % (safe(m["mesh"]),
                          "True" if m["physical"] else "False",
                          "True" if m["physical"] else "False"))
        else:
            scn.append("  MeshFile=%s.gmt CollTarget=%s HATTarget=%s ShadowReceiver=True"
                       % (safe(m["mesh"]),
                          "True" if m["physical"] else "False",
                          "True" if m["physical"] else "False"))
        scn.append("}")
    write(os.path.join(out_dir, track_id + ".scn"), "\n".join(scn))

    write(os.path.join(out_dir, track_id + ".gdb"),
          "%s\n{\n  TrackName = %s\n  EventName = %s\n  VenueName = %s\n"
          "  TrackNameShort = %s\n  Latitude = 0.0\n  Longitude = 0.0\n"
          "  Altitude = 0\n}\n" % (track_id, track_id, track_id, track_id, track_id))

    write(os.path.join(out_dir, "material_map.json"), json.dumps({
        "track": track_id,
        "kn5": kn5_paths,
        "placements": placed,
        "meshes": mesh_rows,
        "variants": {"%s|%s" % (a, b): v for (a, b), v in variants.items()},
        "texture_files": tex_names,
        "lighting": lighting(layout_root),
        # Where on its texture each material actually samples, so brightness
        # can be judged from what is drawn rather than from the whole atlas.
        "uv_samples": by_mat_uv,
    }, indent=1))

    rep = ["%-34s %-22s %-10s %-26s %8s"
           % ("MESH", "AC MATERIAL", "SURFACE", "RF2 MATERIAL", "TRIS")]
    for m in sorted(mesh_rows, key=lambda x: (not x["physical"], x["mesh"])):
        rep.append("%-34s %-22s %-10s %-26s %8d"
                   % (m["mesh"][:34], m["ac_material"][:22], m["surface"] or "-",
                      m["rf2_material"][:26], m["tris"]))
    write(os.path.join(out_dir, "report.txt"), "\n".join(rep))

    if args.textures:
        tex_dir = os.path.join(out_dir, "textures")
        # From empty: finalize installs whatever is in here, so a texture left
        # by an earlier build went into rF2 too, and could stand in for one
        # this build failed to make (Helvetic: 82 PNGs beside their new DDS).
        if os.path.isdir(tex_dir):
            shutil.rmtree(tex_dir)
        os.makedirs(tex_dir)
        print("extracted %d textures" % extract_textures(kn5_paths, tex_dir, tex_names))
        n = loose_textures(track_dir, tex_dir, tex_names, layout_root=layout_root)
        if n:
            print("   took %d textures from the track's texture/extension folder over the "
                  "placeholders inside the kn5" % n)
        if csp_extra_files:
            copied = 0
            for key_name, src_path in csp_extra_files.items():
                if os.path.isfile(src_path):
                    dst_path = os.path.join(tex_dir, tex_names.get(key_name, key_name))
                    shutil.copyfile(src_path, dst_path)
                    copied += 1
            if copied:
                print("   copied %d CSP external texture(s) from ext_config.ini" % copied)

    print("\nwrote -> %s" % out_dir)
    for f in sorted(os.listdir(out_dir)):
        print("   %s" % f)


if __name__ == "__main__":
    main()
