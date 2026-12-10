"""Track slicing for long or heavy Assetto Corsa tracks (open or closed).

Splits an AC track (an open point-to-point stage or a closed circuit) into N
consecutive shorter point-to-point stages packaged as separate layouts inside a
single rF2 venue folder:

  Locations/<venue>/
      1<stem>_p1.trk  .gdb  .AIW  .cam  .grd  + menu images
      2<stem>_p2.trk  .gdb  .AIW  .cam  .grd  + menu images
      ...
      gmt_p1/*.gmt
      gmt_p2/*.gmt
      ...
      maps/*.dds   (shared across all parts, brightened once)

Each slice gets:
  - Smart cut points snapped to straight, gentle stretches so the next slice's
    starting grid and pit stalls sit cleanly on paved tarmac.
  - Triangle-level corridor clipping in AC world space with generous lead-in
    and run-off padding (mirrors at the start, safe braking past the finish).
  - Distinct rF2 layout stems (<= 16 chars, unique 3- and 4-char prefixes)
    and non-prefix VenueName display names so rF2 lists and loads every part.
  - Per-slice highlighted track outline PNG for rF2 menu/loading screens.
"""
import hashlib
import math
import os
import re
import struct
import zlib

import numpy as np

OPEN_STAGE_GAP = 25.0
DEFAULT_SLICE_RADIUS = 400.0
DEFAULT_SLICE_LEAD_PAD = 200.0
DEFAULT_SLICE_TAIL_PAD = 250.0
MIN_SLICE_LENGTH_M = 250.0
MAX_LAYOUT_ID_LENGTH = 16
CLOSED_PRE_START_MAX_M = 200.0

# Auto-split sizing budgets for 32-bit rF2 process memory safety.
# Tracks within the single-layout thresholds are kept whole; tracks exceeding
# them are split into the fewest parts whose per-part footprint (including
# corridor overlap) fits comfortably inside the target budgets.
AUTO_MAX_TRIS_SINGLE = 2_500_000
AUTO_TARGET_TRIS_PER_SLICE = 2_200_000
AUTO_MAX_MESH_MB_SINGLE = 450.0
AUTO_TARGET_MESH_MB_PER_SLICE = 400.0
_VISUAL_TRI_BYTES = 160.0
_PHYSICAL_TRI_BYTES = 280.0


def _cum_arc_length(pts):
    """Cumulative 3D arc length along an (N, 3) polyline."""
    if len(pts) < 2:
        return np.zeros(len(pts), dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate(([0.0], np.cumsum(seg)))


def _resample_subpolyline(pts, cum, s0, s1, step=10.0, closed=False):
    """Subsample an (N, 3) polyline on [s0, s1] at ~`step` metre intervals.

    When ``closed=True``, arc-length samples wrap modulo ``cum[-1]`` so
    lead-in and run-off padding seamlessly cross the start/finish seam.
    """
    total = float(cum[-1])
    if total <= 0.0:
        return pts[:1].copy()
    if not closed:
        s0 = max(0.0, float(s0))
        s1 = min(total, float(s1))
        if s1 <= s0:
            idx = int(np.clip(np.searchsorted(cum, s0), 0, len(pts) - 1))
            return pts[idx:idx + 1].copy()
        n = max(2, int(math.ceil((s1 - s0) / float(step))) + 1)
        targets = np.linspace(s0, s1, n)
    else:
        s0 = float(s0)
        s1 = float(s1)
        if s1 <= s0:
            t0 = s0 % total
            out = np.empty((1, 3), dtype=np.float64)
            for axis in range(3):
                out[0, axis] = float(np.interp(t0, cum, pts[:, axis]))
            return out
        n = max(2, int(math.ceil((s1 - s0) / float(step))) + 1)
        targets = np.linspace(s0, s1, n) % total
    out = np.empty((n, 3), dtype=np.float64)
    for axis in range(3):
        out[:, axis] = np.interp(targets, cum, pts[:, axis])
    return out


def _snap_cut_point(pts, cum, target_s, search_radius, grid_zone=90.0):
    """Pick the straightest, gentlest cut index near `target_s`.

    Scores each candidate start of the next slice by heading turn and grade
    variation over the following `grid_zone` metres so synthetic start grids
    and pit stalls land on a clean straight stretch rather than a hairpin.
    """
    total_len = float(cum[-1])
    lo_s = max(100.0, target_s - search_radius)
    hi_s = min(total_len - max(120.0, grid_zone + 30.0), target_s + search_radius)
    if hi_s <= lo_s:
        return int(np.clip(np.searchsorted(cum, target_s), 1, len(pts) - 2))

    # Evaluate candidates every ~10 m in [lo_s, hi_s]
    cand_s = np.arange(lo_s, hi_s + 1e-6, 10.0)
    best_idx = int(np.clip(np.searchsorted(cum, target_s), 1, len(pts) - 2))
    best_cost = float("inf")

    probe_offsets = np.linspace(0.0, grid_zone, 10)
    for s0 in cand_s:
        s_samples = np.clip(s0 + probe_offsets, 0.0, total_len)
        xs = np.interp(s_samples, cum, pts[:, 0])
        ys = np.interp(s_samples, cum, pts[:, 1])
        zs = np.interp(s_samples, cum, pts[:, 2])

        dx = np.diff(xs)
        dz = np.diff(zs)
        dy = np.diff(ys)
        seg_xz = np.hypot(dx, dz)
        if np.any(seg_xz < 1e-3):
            continue
        tx = dx / seg_xz
        tz = dz / seg_xz
        dots = np.clip(tx[:-1] * tx[1:] + tz[:-1] * tz[1:], -1.0, 1.0)
        angles_deg = np.degrees(np.arccos(dots))
        max_turn = float(np.max(angles_deg)) if len(angles_deg) else 0.0
        sum_turn = float(np.sum(angles_deg)) if len(angles_deg) else 0.0

        # Total heading deviation across the full 90 m grid zone
        dot_ends = float(np.clip(tx[0] * tx[-1] + tz[0] * tz[-1], -1.0, 1.0))
        net_turn = math.degrees(math.acos(dot_ends))

        # Slope / grade change penalty
        grades = dy / seg_xz
        grade_span = float(np.max(grades) - np.min(grades)) if len(grades) else 0.0
        max_grade = float(np.max(np.abs(grades))) if len(grades) else 0.0

        dist_pen = 0.015 * abs(s0 - target_s)
        cost = (
            2.5 * max_turn
            + 0.8 * sum_turn
            + 0.6 * net_turn
            + 30.0 * grade_span
            + 12.0 * max_grade
            + dist_pen
        )
        if cost < best_cost:
            best_cost = cost
            best_idx = int(np.clip(np.searchsorted(cum, s0), 1, len(pts) - 2))

    return best_idx


def assign_slice_layout_ids(track_name, count):
    """Assign rF2-safe layout stems (<= 16 chars) with distinct 3/4-char prefixes.

    rF2 maps loading screens via ``<layout[:4]>_LOD.jpg``, thumbnails via
    ``<layout[:3]>Thmb.tga``, and refuses to distinguish multi-layout entries
    that share a 4-char prefix or overlap as prefixes. Leading tags
    (``1..9, A..Z``) guarantee distinct 3- and 4-char prefixes for up to 35
    slices (and two-character tags beyond that), matching stock rF2 venues
    like ``3Monza`` / ``4Monza`` / ``JNMonza``.
    """
    clean = re.sub(r"[^A-Za-z0-9_]", "", (track_name or "").strip()).lower() or "stage"
    tags = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    ids = []
    used = set()
    for i in range(count):
        num = i + 1
        lead = tags[i] if i < len(tags) else ("%02d" % num)
        suffix = "_p%d" % num
        max_mid = MAX_LAYOUT_ID_LENGTH - len(lead) - len(suffix)
        mid = clean[:max(1, max_mid)].rstrip("_") or "s"
        cand = "%s%s%s" % (lead, mid, suffix)
        if cand.lower() in used or len(cand) > MAX_LAYOUT_ID_LENGTH:
            h = hashlib.sha1(("%s:%d" % (track_name, num)).encode("utf-8")).hexdigest()[:6]
            cand = ("%s%s%s" % (lead, h, suffix))[:MAX_LAYOUT_ID_LENGTH]
        used.add(cand.lower())
        ids.append(cand)
    return ids


def assign_slice_display_names(track_name, count):
    """Assign unique, non-prefix rF2 VenueName strings for sliced parts."""
    base = (track_name or "Track").strip() or "Track"
    width = len(str(count)) if count >= 10 else 1
    return ["%s - Part %0*d" % (base, width, i + 1) for i in range(count)]


def plan_slices(pts_ac, num_slices=None, slice_length_m=None,
                lat_radius=DEFAULT_SLICE_RADIUS,
                lead_pad=DEFAULT_SLICE_LEAD_PAD,
                tail_pad=DEFAULT_SLICE_TAIL_PAD,
                track_name=""):
    """Plan consecutive point-to-point slices along an AC fast_lane spline.

    Supports both open point-to-point stages and closed circuits. On closed
    circuits:
      - Part 1 prepends a short pre-start lead-in behind ``pts[0]`` so the
        circuit's native starting grid and pit lane sit on drivable waypoints.
      - Corridor and braking-runoff polylines wrap seamlessly across the
        start/finish seam (so Part 1 gets full rear-mirror geometry and the
        final part gets paved braking runoff past the start/finish line).

    Returns a list of slice dicts (1-based ``slice_index``) ready to serialize
    as ``slice_spec.json`` for ``make_aiw.py``, ``blender_stage.py``, and
    ``finalize_track.py``.
    """
    pts = np.asarray(pts_ac, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 12:
        raise ValueError("fast_lane.ai has too few points to slice (%d)" % len(pts))

    gap_se = float(math.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 2] - pts[0, 2]))
    is_closed = gap_se <= OPEN_STAGE_GAP
    if is_closed and gap_se > 1e-3:
        pts_work = np.vstack((pts, pts[0:1]))
    else:
        pts_work = pts

    cum = _cum_arc_length(pts_work)
    total_len = float(cum[-1])
    if total_len < 2.0 * MIN_SLICE_LENGTH_M:
        raise ValueError("Track is too short to slice (%.1f m)" % total_len)

    if num_slices is None:
        if slice_length_m is None or float(slice_length_m) <= 0.0:
            raise ValueError("Specify either num_slices >= 2 or slice_length_m > 0")
        num_slices = max(2, int(round(total_len / float(slice_length_m))))
    else:
        num_slices = int(num_slices)
    if num_slices < 2:
        raise ValueError("num_slices must be >= 2, got %d" % num_slices)
    if total_len / num_slices < MIN_SLICE_LENGTH_M:
        raise ValueError(
            "Cannot slice %.0f m track into %d parts (average %.0f m < %.0f m minimum)"
            % (total_len, num_slices, total_len / num_slices, MIN_SLICE_LENGTH_M)
        )

    nominal_len = total_len / float(num_slices)
    search_r = min(200.0, 0.15 * nominal_len)

    cut_indices = [0]
    for k in range(1, num_slices):
        target_s = k * nominal_len
        idx = _snap_cut_point(pts_work, cum, target_s, search_r)
        # Ensure strictly increasing cuts with at least MIN_SLICE_LENGTH_M spacing
        prev_s = float(cum[cut_indices[-1]])
        if float(cum[idx]) - prev_s < MIN_SLICE_LENGTH_M:
            idx = int(np.clip(np.searchsorted(cum, prev_s + MIN_SLICE_LENGTH_M),
                              cut_indices[-1] + 2, len(pts_work) - 2))
        cut_indices.append(idx)
    cut_indices.append(len(pts_work) - 1)

    layout_ids = assign_slice_layout_ids(track_name, num_slices)
    display_names = assign_slice_display_names(track_name, num_slices)

    closed_pre_start = min(CLOSED_PRE_START_MAX_M, 0.25 * nominal_len) if is_closed else 0.0

    slices = []
    for k in range(num_slices):
        i0 = cut_indices[k]
        i1 = cut_indices[k + 1]
        s0 = float(cum[i0])
        s1 = float(cum[i1])
        pre_start_m = closed_pre_start if (is_closed and k == 0) else 0.0
        if pre_start_m > 0.0:
            # Prepend the real road behind pts[0] so AC's closed-circuit grid
            # and pit lane sit on drivable waypoints ahead of wp[0].
            i_pre = int(np.clip(
                np.searchsorted(cum, total_len - pre_start_m),
                i1 + 2,
                len(pts_work) - 2,
            ))
            pre_pts = pts_work[i_pre:-1] if (gap_se > 1e-3) else pts_work[i_pre:]
            ai_slice = np.vstack((pre_pts, pts_work[0:i1 + 1]))
            corr_s0 = -max(float(lead_pad), pre_start_m)
        else:
            ai_slice = pts_work[i0:i1 + 1]
            corr_s0 = s0 - float(lead_pad)

        tail_end = (s1 + 180.0) if is_closed else min(total_len, s1 + 180.0)
        tail_pts = _resample_subpolyline(
            pts_work, cum, s1, tail_end, step=2.5, closed=is_closed
        )
        corr_pts = _resample_subpolyline(
            pts_work, cum, corr_s0, s1 + float(tail_pad), step=10.0, closed=is_closed
        )
        slices.append({
            "slice_index": k + 1,
            "slice_count": num_slices,
            "layout_id": layout_ids[k],
            "display_name": display_names[k],
            "gmt_subdir": "gmt_p%d" % (k + 1),
            "is_closed_source": bool(is_closed),
            "pre_start_m": round(pre_start_m, 2),
            "s_start": round(s0, 2),
            "s_end": round(s1, 2),
            "stage_length_m": round(s1 - s0, 2),
            "total_track_length_m": round(total_len, 2),
            "lat_radius": float(lat_radius),
            "lead_pad": float(lead_pad),
            "tail_pad": float(tail_pad),
            "ai_pts_ac": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)]
                          for x, y, z in ai_slice],
            "tail_pts_ac": [[round(float(x), 4), round(float(y), 4), round(float(z), 4)]
                            for x, y, z in tail_pts],
            "corridor_pts_ac": [[round(float(x), 3), round(float(y), 3), round(float(z), 3)]
                                for x, y, z in corr_pts],
        })
    return slices


def prepare_corridor(corridor_pts_ac, lat_radius):
    """Precompute fast lookup arrays for repeated calls to clip_mesh_to_corridor."""
    pts = np.asarray(corridor_pts_ac, dtype=np.float64)
    if pts.ndim != 2 or len(pts) == 0:
        return None
    xz = np.ascontiguousarray(pts[:, [0, 2]], dtype=np.float64)
    return {
        "xz": xz,
        "min_x": float(xz[:, 0].min()),
        "max_x": float(xz[:, 0].max()),
        "min_z": float(xz[:, 1].min()),
        "max_z": float(xz[:, 1].max()),
        "radius": float(lat_radius),
    }


def clip_mesh_to_corridor(verts, uvs, faces, norms, ac_world_mat, corridor,
                           is_backdrop=False):
    """Clip a mesh's triangles to the horizontal XZ corridor around a slice.

    ``ac_world_mat`` is a 4x4 row-major matrix mapping local KN5 vertex
    coordinates to AC world space (column-vector convention: ``v_world = M @ v``,
    matching Blender's ``world_matrix(node)``).

    Keeps every triangle that has at least one vertex OR its centroid within
    ``radius`` of the slice corridor polyline so there are never ragged holes
    near the corridor edge. Backdrops receive a widened radius so distant
    horizon rings remain intact.
    """
    if corridor is None or not faces or not verts:
        return verts, uvs, faces, norms

    r_eff = max(corridor["radius"] * 2.5, 1500.0) if is_backdrop else corridor["radius"]
    v = np.asarray(verts, dtype=np.float64)
    mat = np.asarray(ac_world_mat, dtype=np.float64)
    # Column-vector transform: vw = v @ mat[:3, :3].T + mat[:3, 3]
    vw = v @ mat[:3, :3].T + mat[:3, 3]
    vx = vw[:, 0]
    vz = vw[:, 2]

    # Fast mesh-level AABB reject
    if (float(vx.max()) < corridor["min_x"] - r_eff
            or float(vx.min()) > corridor["max_x"] + r_eff
            or float(vz.max()) < corridor["min_z"] - r_eff
            or float(vz.min()) > corridor["max_z"] + r_eff):
        return [], [], [], ([] if norms is not None else None)

    cxz = corridor["xz"]
    rx = cxz[:, 0]
    rz = cxz[:, 1]
    r2 = r_eff * r_eff

    # Per-vertex distance check (chunked to bound peak RAM on huge meshes)
    nv = len(vx)
    v_in = np.zeros(nv, dtype=bool)
    # Pre-filter to corridor AABB before computing distances
    in_box = (
        (vx >= corridor["min_x"] - r_eff) & (vx <= corridor["max_x"] + r_eff)
        & (vz >= corridor["min_z"] - r_eff) & (vz <= corridor["max_z"] + r_eff)
    )
    cand_v = np.nonzero(in_box)[0]
    if len(cand_v):
        chunk = 4096
        for start in range(0, len(cand_v), chunk):
            sub = cand_v[start:start + chunk]
            dx = vx[sub, None] - rx[None, :]
            dz = vz[sub, None] - rz[None, :]
            d2_min = np.min(dx * dx + dz * dz, axis=1)
            v_in[sub] = d2_min <= r2

    f_arr = np.asarray(faces, dtype=np.int32)
    tri_keep = v_in[f_arr[:, 0]] | v_in[f_arr[:, 1]] | v_in[f_arr[:, 2]]

    # Also keep oversized terrain triangles whose vertices lie outside r_eff
    # but whose centroid falls inside r_eff (prevents missing giant floor slabs).
    not_yet = np.nonzero(~tri_keep)[0]
    if len(not_yet):
        f_rem = f_arr[not_yet]
        tcx = (vx[f_rem[:, 0]] + vx[f_rem[:, 1]] + vx[f_rem[:, 2]]) * (1.0 / 3.0)
        tcz = (vz[f_rem[:, 0]] + vz[f_rem[:, 1]] + vz[f_rem[:, 2]]) * (1.0 / 3.0)
        c_box = (
            (tcx >= corridor["min_x"] - r_eff) & (tcx <= corridor["max_x"] + r_eff)
            & (tcz >= corridor["min_z"] - r_eff) & (tcz <= corridor["max_z"] + r_eff)
        )
        c_sub = np.nonzero(c_box)[0]
        if len(c_sub):
            for start in range(0, len(c_sub), 4096):
                sl = c_sub[start:start + 4096]
                dx = tcx[sl, None] - rx[None, :]
                dz = tcz[sl, None] - rz[None, :]
                hit = np.min(dx * dx + dz * dz, axis=1) <= r2
                if np.any(hit):
                    tri_keep[not_yet[sl[hit]]] = True

    if np.all(tri_keep):
        return verts, uvs, faces, norms
    if not np.any(tri_keep):
        return [], [], [], ([] if norms is not None else None)

    kept_f = f_arr[tri_keep]
    used_v, inv = np.unique(kept_f.ravel(), return_inverse=True)
    new_faces = [tuple(int(x) for x in row) for row in inv.reshape(-1, 3)]
    used_list = used_v.tolist()
    new_verts = [verts[i] for i in used_list]
    new_uvs = [uvs[i] for i in used_list] if uvs else uvs
    new_norms = [norms[i] for i in used_list] if norms is not None else None
    return new_verts, new_uvs, new_faces, new_norms


def _write_rgba_png(path, rgba):
    """Write an (H, W, 4) uint8 RGBA numpy array as a valid PNG using stdlib zlib."""
    h, w, c = rgba.shape
    assert c == 4
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def _chunk(tag, payload):
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_chunk(b"IHDR", ihdr))
        f.write(_chunk(b"IDAT", idat))
        f.write(_chunk(b"IEND", b""))


def _draw_thick_polyline(canvas, pts_px, radius, color_rgba):
    """Draw a thick rounded polyline onto an (H, W, 4) uint8 RGBA canvas."""
    h, w, _ = canvas.shape
    r = max(1, int(radius))
    r2 = r * r
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    disk_mask = (ox * ox + oy * oy) <= r2
    dy_off = oy[disk_mask]
    dx_off = ox[disk_mask]
    col = np.asarray(color_rgba, dtype=np.uint8)

    def _stamp(cx, cy):
        xs = cx + dx_off
        ys = cy + dy_off
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        canvas[ys[ok], xs[ok]] = col

    for i in range(len(pts_px) - 1):
        x0, y0 = pts_px[i]
        x1, y1 = pts_px[i + 1]
        steps = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0))))
        for s in range(steps + 1):
            t = s / float(steps)
            _stamp(int(round(x0 + (x1 - x0) * t)), int(round(y0 + (y1 - y0) * t)))


def _draw_dot(canvas, cx, cy, radius, color_rgba):
    h, w, _ = canvas.shape
    r = max(2, int(radius))
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    mask = (ox * ox + oy * oy) <= r * r
    xs = int(round(cx)) + ox[mask]
    ys = int(round(cy)) + oy[mask]
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    canvas[ys[ok], xs[ok]] = np.asarray(color_rgba, dtype=np.uint8)


def render_slice_preview_png(full_pts_ac, slice_pts_ac, out_path, size=(1024, 768)):
    """Render a transparent-background map PNG highlighting one slice of a stage.

    Draws the full stage faintly in muted grey and the active slice in crisp
    bright white with a green start marker and red finish marker. Compatible
    with ``finalize_track.stage_menu_images`` (produces distinct ``_LOD.jpg``,
    ``Thmb.tga``, and ``Track.bmp`` per slice).
    """
    full = np.asarray(full_pts_ac, dtype=np.float64)
    sl = np.asarray(slice_pts_ac, dtype=np.float64)
    w, h = int(size[0]), int(size[1])
    pad = int(min(w, h) * 0.08)

    # Mirror X to match rF2 world orientation (as make_aiw does)
    fx = -full[:, 0]
    fz = full[:, 2]
    sx = -sl[:, 0]
    sz = sl[:, 2]

    min_x, max_x = float(fx.min()), float(fx.max())
    min_z, max_z = float(fz.min()), float(fz.max())
    span_x = max(1.0, max_x - min_x)
    span_z = max(1.0, max_z - min_z)
    scale = min((w - 2 * pad) / span_x, (h - 2 * pad) / span_z)
    off_x = (w - span_x * scale) * 0.5
    off_y = (h - span_z * scale) * 0.5

    def _to_px(xs, zs):
        px = off_x + (xs - min_x) * scale
        py = h - (off_y + (zs - min_z) * scale)
        return np.column_stack((px, py))

    # Subsample dense polylines to ~1 pixel spacing for crisp fast drawing
    step_f = max(1, len(full) // 1000)
    step_s = max(1, len(sl) // 600)
    full_px = _to_px(fx[::step_f], fz[::step_f])
    if len(full) >= 2:
        gap_f = float(math.hypot(full[-1, 0] - full[0, 0], full[-1, 2] - full[0, 2]))
        if gap_f <= OPEN_STAGE_GAP:
            full_px = np.vstack((full_px, _to_px(fx[0:1], fz[0:1])))
    slice_px = _to_px(sx[::step_s], sz[::step_s])
    if len(sl):
        slice_px = np.vstack((slice_px, _to_px(sx[-1:], sz[-1:])))

    canvas = np.zeros((h, w, 4), dtype=np.uint8)
    _draw_thick_polyline(canvas, full_px, radius=4, color_rgba=(105, 110, 118, 170))
    _draw_thick_polyline(canvas, slice_px, radius=9, color_rgba=(255, 255, 255, 255))
    # Green start dot, red finish dot
    if len(slice_px) >= 2:
        _draw_dot(canvas, slice_px[0, 0], slice_px[0, 1], radius=16,
                  color_rgba=(40, 225, 90, 255))
        _draw_dot(canvas, slice_px[-1, 0], slice_px[-1, 1], radius=16,
                  color_rgba=(235, 55, 55, 255))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    _write_rgba_png(out_path, canvas)
    return out_path


END_BARRIER_TEXTURE = "end_barrier_rw.dds"
END_FINISH_TEXTURE = "end_finish_chk.dds"


def write_end_barrier_dds(path):
    """Write a crisp 128x128 mipmapped DX9 DXT1 white/red tyre-barrier DDS."""
    size = 128
    mips = 8  # 128..1
    c_white = ((238 >> 3) << 11) | ((238 >> 2) << 5) | (238 >> 3)
    c_wshade = ((188 >> 3) << 11) | ((188 >> 2) << 5) | (188 >> 3)
    c_red = ((216 >> 3) << 11) | ((24 >> 2) << 5) | (24 >> 3)
    c_rshade = ((150 >> 3) << 11) | ((16 >> 2) << 5) | (16 >> 3)
    white_blk = struct.pack("<HHI", c_white, c_wshade, 0x55AA5500)
    red_blk = struct.pack("<HHI", c_red, c_rshade, 0x55AA5500)
    mix_blk = struct.pack("<HHI", c_white, c_red, 0x55550000)

    h = bytearray(128)
    h[0:4] = b"DDS "
    struct.pack_into("<I", h, 4, 124)
    struct.pack_into("<I", h, 8, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000)
    struct.pack_into("<I", h, 12, size)
    struct.pack_into("<I", h, 16, size)
    struct.pack_into("<I", h, 20, (size // 4) * (size // 4) * 8)
    struct.pack_into("<I", h, 28, mips)
    struct.pack_into("<I", h, 76, 32)
    struct.pack_into("<I", h, 80, 0x4)
    h[84:88] = b"DXT1"
    struct.pack_into("<I", h, 108, 0x8 | 0x1000 | 0x400000)

    body = bytearray()
    cur = size
    for _ in range(mips):
        bw = max(1, (cur + 3) // 4)
        bh = max(1, (cur + 3) // 4)
        for by in range(bh):
            blk = (white_blk if by < bh // 2 else red_blk) if bh >= 2 else mix_blk
            body.extend(blk * bw)
        cur = max(1, cur // 2)
    with open(path, "wb") as f:
        f.write(bytes(h))
        f.write(bytes(body))


def _encode_dxt1_mip_blocks(rgb):
    """Encode an (H, W, 3) uint8 RGB image to opaque DX9 DXT1 4x4 blocks."""
    h, w = rgb.shape[:2]
    pad_h = ((h + 3) // 4) * 4
    pad_w = ((w + 3) // 4) * 4
    if pad_h != h or pad_w != w:
        padded = np.empty((pad_h, pad_w, 3), dtype=np.uint8)
        padded[:h, :w] = rgb
        padded[h:, :w] = rgb[h - 1:h, :w]
        padded[:, w:] = padded[:, w - 1:w]
        rgb = padded

    bh, bw = pad_h // 4, pad_w // 4
    blocks = rgb.reshape(bh, 4, bw, 4, 3).transpose(0, 2, 1, 3, 4).reshape(bh * bw, 16, 3)
    bf = blocks.astype(np.float32)

    lum = bf[:, :, 0] * 0.299 + bf[:, :, 1] * 0.587 + bf[:, :, 2] * 0.114
    i_max = np.argmax(lum, axis=1)
    i_min = np.argmin(lum, axis=1)
    n_blk = bh * bw
    row = np.arange(n_blk)
    p_hi = blocks[row, i_max]
    p_lo = blocks[row, i_min]

    def _to565(c):
        return (
            ((c[:, 0].astype(np.uint16) >> 3) << 11)
            | ((c[:, 1].astype(np.uint16) >> 2) << 5)
            | (c[:, 2].astype(np.uint16) >> 3)
        )

    def _from565(c):
        r = ((c >> 11) & 0x1F).astype(np.float32) * (255.0 / 31.0)
        g = ((c >> 5) & 0x3F).astype(np.float32) * (255.0 / 63.0)
        b = (c & 0x1F).astype(np.float32) * (255.0 / 31.0)
        return np.stack((r, g, b), axis=-1)

    c0 = _to565(p_hi)
    c1 = _to565(p_lo)
    swap = c0 < c1
    if np.any(swap):
        tmp = c0[swap].copy()
        c0[swap] = c1[swap]
        c1[swap] = tmp

    pal0 = _from565(c0)
    pal1 = _from565(c1)
    pal2 = (2.0 * pal0 + pal1) * (1.0 / 3.0)
    pal3 = (pal0 + 2.0 * pal1) * (1.0 / 3.0)
    pal = np.stack((pal0, pal1, pal2, pal3), axis=1)

    diff = bf[:, :, None, :] - pal[:, None, :, :]
    dist2 = np.sum(diff * diff, axis=3)
    best = np.argmin(dist2, axis=2).astype(np.uint32)
    same = (c0 == c1)
    if np.any(same):
        best[same] = 0

    shifts = (np.arange(16, dtype=np.uint32) * 2)[None, :]
    bits = np.bitwise_or.reduce(best << shifts, axis=1)

    out = np.empty((n_blk, 8), dtype=np.uint8)
    out[:, 0:2] = c0.view(np.uint8).reshape(n_blk, 2)
    out[:, 2:4] = c1.view(np.uint8).reshape(n_blk, 2)
    out[:, 4:8] = bits.view(np.uint8).reshape(n_blk, 4)
    return out.tobytes()


def write_end_finish_dds(path):
    """Write a 256x256 mipmapped DX9 DXT1 checkered road finish line DDS."""
    size = 256
    img = np.zeros((size, size, 3), dtype=np.uint8)
    white = np.array([242, 242, 242], dtype=np.uint8)
    black = np.array([22, 22, 22], dtype=np.uint8)

    yy, xx = np.mgrid[0:size, 0:size]
    row_idx = np.clip((yy - 12) // 58, 0, 3)
    col_idx = xx // 16
    chk = ((row_idx + col_idx) & 1) == 0
    img[chk] = white
    img[~chk] = black
    img[:12, :] = white
    img[244:, :] = white

    mips = 9
    h = bytearray(128)
    h[0:4] = b"DDS "
    struct.pack_into("<I", h, 4, 124)
    struct.pack_into("<I", h, 8, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000)
    struct.pack_into("<I", h, 12, size)
    struct.pack_into("<I", h, 16, size)
    struct.pack_into("<I", h, 20, (size // 4) * (size // 4) * 8)
    struct.pack_into("<I", h, 28, mips)
    struct.pack_into("<I", h, 76, 32)
    struct.pack_into("<I", h, 80, 0x4)
    h[84:88] = b"DXT1"
    struct.pack_into("<I", h, 108, 0x8 | 0x1000 | 0x400000)

    body = bytearray()
    cur = img
    for _ in range(mips):
        body.extend(_encode_dxt1_mip_blocks(cur))
        if cur.shape[0] > 1 and cur.shape[1] > 1:
            nh, nw = cur.shape[0] // 2, cur.shape[1] // 2
            cur = cur.reshape(nh, 2, nw, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
        else:
            break

    with open(path, "wb") as f:
        f.write(bytes(h))
        f.write(bytes(body))


def build_end_barrier_meshes(spec):
    """Build rF2-world-space geometry for the visual white-red end barrier and collision wall.

    Returns ``(vis_geom, wall_geom)`` where each geom is ``(verts, uvs, faces)``
    in rF2 world space, or ``(None, None)`` if ``spec`` is incomplete.
    """
    pos = spec.get("pos")
    fwd = spec.get("fwd")
    right = spec.get("right")
    if not (pos and fwd and right):
        return None, None

    cx, cy, cz = float(pos[0]), float(pos[1]), float(pos[2])
    fx, fz = float(fwd[0]), float(fwd[1])
    flen = (fx * fx + fz * fz) ** 0.5 or 1.0
    fx, fz = fx / flen, fz / flen
    rx, rz = float(right[0]), float(right[1])
    rlen = (rx * rx + rz * rz) ** 0.5 or 1.0
    rx, rz = rx / rlen, rz / rlen

    road_l = max(2.5, float(spec.get("road_l", 3.5)))
    road_r = max(2.5, float(spec.get("road_r", 3.5)))
    left_span = max(road_l + 3.5, 6.5)
    right_span = max(road_r + 3.5, 6.5)
    total_w = left_span + right_span
    seg_count = max(6, int(round(total_w / 1.5)))
    seg_w = total_w / float(seg_count)
    half_depth = 0.55
    y_bot = cy - 0.20
    y_top = cy + 1.05

    verts, uvs, faces = [], [], []

    def _add_quad(p0, p1, p2, p3, want_n, uv0, uv1, uv2, uv3):
        base = len(verts)
        verts.extend((p0, p1, p2, p3))
        uvs.extend((uv0, uv1, uv2, uv3))
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx = -(uy * vz - uz * vy)
        ny = -(uz * vx - ux * vz)
        nz = -(ux * vy - uy * vx)
        if nx * want_n[0] + ny * want_n[1] + nz * want_n[2] >= 0.0:
            faces.extend(((base, base + 1, base + 2), (base, base + 2, base + 3)))
        else:
            faces.extend(((base, base + 2, base + 1), (base, base + 3, base + 2)))

    def _pt(lat, along, y):
        return (cx + rx * lat + fx * along, y, cz + rz * lat + fz * along)

    n_front = (-fx, 0.0, -fz)
    n_back = (fx, 0.0, fz)
    n_up = (0.0, 1.0, 0.0)
    n_left = (-rx, 0.0, -rz)
    n_right = (rx, 0.0, rz)

    for si in range(seg_count):
        lat0 = -left_span + si * seg_w
        lat1 = lat0 + seg_w
        is_white = (si % 2 == 0)
        v0, v1 = (0.02, 0.47) if is_white else (0.52, 0.97)
        u_t0, u_t1 = 0.01, 0.44
        u_r0, u_r1 = 0.47, 0.98

        flb = _pt(lat0, -half_depth, y_bot)
        frb = _pt(lat1, -half_depth, y_bot)
        frt = _pt(lat1, -half_depth, y_top)
        flt = _pt(lat0, -half_depth, y_top)
        blb = _pt(lat0, +half_depth, y_bot)
        brb = _pt(lat1, +half_depth, y_bot)
        brt = _pt(lat1, +half_depth, y_top)
        blt = _pt(lat0, +half_depth, y_top)

        _add_quad(flb, frb, frt, flt, n_front, (u_t0, v0), (u_t0, v1), (u_t1, v1), (u_t1, v0))
        _add_quad(brb, blb, blt, brt, n_back, (u_t0, v0), (u_t0, v1), (u_t1, v1), (u_t1, v0))
        _add_quad(flt, frt, brt, blt, n_up, (u_r0, v0), (u_r0, v1), (u_r1, v1), (u_r1, v0))
        if si == 0:
            _add_quad(blb, flb, flt, blt, n_left, (u_t0, v0), (u_t0, v1), (u_t1, v1), (u_t1, v0))
        if si == seg_count - 1:
            _add_quad(frb, brb, brt, frt, n_right, (u_t0, v0), (u_t0, v1), (u_t1, v1), (u_t1, v0))

    wall_half_w = max(28.0, left_span + 15.0, right_span + 15.0)
    w_corners = (
        _pt(-wall_half_w, -half_depth, cy - 3.0),
        _pt(+wall_half_w, -half_depth, cy - 3.0),
        _pt(+wall_half_w, -half_depth, cy + 6.0),
        _pt(-wall_half_w, -half_depth, cy + 6.0),
    )
    w_verts = list(w_corners) + list(w_corners)
    w_uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] * 2
    w_faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)]
    return (verts, uvs, faces), (w_verts, w_uvs, w_faces)


def build_end_finish_mesh(spec):
    """Build rF2-world-space geometry for the road-only checkered finish line.

    Returns ``(verts, uvs, faces)`` or ``None`` when ``show_finish_line`` is False.
    """
    if not spec.get("show_finish_line"):
        return None
    fpos = spec.get("finish_pos")
    ffwd = spec.get("finish_fwd")
    fright = spec.get("finish_right")
    if not (fpos and ffwd and fright):
        return None

    cx, cy, cz = float(fpos[0]), float(fpos[1]), float(fpos[2])
    fx, fz = float(ffwd[0]), float(ffwd[1])
    flen = (fx * fx + fz * fz) ** 0.5 or 1.0
    fx, fz = fx / flen, fz / flen
    rx, rz = float(fright[0]), float(fright[1])
    rlen = (rx * rx + rz * rz) ** 0.5 or 1.0
    rx, rz = rx / rlen, rz / rlen

    road_l = max(2.5, float(spec.get("finish_road_l", 3.5)))
    road_r = max(2.5, float(spec.get("finish_road_r", 3.5)))
    y_left = float(spec.get("finish_y_left", cy))
    y_right = float(spec.get("finish_y_right", cy))

    verts, uvs, faces = [], [], []

    def _add_quad(p0, p1, p2, p3, want_n, uv0, uv1, uv2, uv3):
        base = len(verts)
        verts.extend((p0, p1, p2, p3))
        uvs.extend((uv0, uv1, uv2, uv3))
        ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        nx = -(uy * vz - uz * vy)
        ny = -(uz * vx - ux * vz)
        nz = -(ux * vy - uy * vx)
        if nx * want_n[0] + ny * want_n[1] + nz * want_n[2] >= 0.0:
            faces.extend(((base, base + 1, base + 2), (base, base + 2, base + 3)))
        else:
            faces.extend(((base, base + 2, base + 1), (base, base + 3, base + 2)))

    def _pt(lat, along, y):
        return (cx + rx * lat + fx * along, y, cz + rz * lat + fz * along)

    n_up = (0.0, 1.0, 0.0)
    strip_l = -(road_l + 0.35)
    strip_r = +(road_r + 0.35)
    half_d = 1.50
    lift = 0.045
    yl = y_left + lift
    yc = cy + lift
    yr = y_right + lift
    _add_quad(
        _pt(strip_l, -half_d, yl), _pt(0.0, -half_d, yc),
        _pt(0.0, +half_d, yc), _pt(strip_l, +half_d, yl),
        n_up, (0.0, 1.0), (0.5, 1.0), (0.5, 0.0), (0.0, 0.0),
    )
    _add_quad(
        _pt(0.0, -half_d, yc), _pt(strip_r, -half_d, yr),
        _pt(strip_r, +half_d, yr), _pt(0.0, +half_d, yc),
        n_up, (0.5, 1.0), (1.0, 1.0), (1.0, 0.0), (0.5, 0.0),
    )
    return verts, uvs, faces
