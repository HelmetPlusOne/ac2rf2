"""Generate an rFactor 2 .AIW from an Assetto Corsa track.

Grid and pit spots come from the AC_START and AC_PIT dummies in the kn5. The
driving path is derived from the tarmac itself: AC only ships a racing line for
circuits, and tracks like drift pads have an empty one, so a loop is fitted
inside the road surface instead.

AC world coordinates pass through the kn5 -> Blender -> gmt chain unchanged,
verified by matching float values in an exported gmt, so no axis conversion is
applied here.
"""
import gc
import os
import math
import struct
import json
import argparse
import ctypes
import sys
from array import array

import numpy as np

from kn5 import KN5

BINS = 144
INSET = 0.55          # fraction of the road radius the path sits at
SPACING = 4.5         # metres between waypoints (matches stock rF2 ~4.5-5.0 m)
SECTORS = 3
LANE_SPACING = 4.5
AI_BOUNDARY_MARGIN = -2.0
EDGE_MARGIN_OPEN = 1.45    # min clearance (m) from tarmac edge with flat runoff
EDGE_MARGIN_AC_OPEN = 0.25 # min clearance (m) when preserving AC fast_lane.ai on open kerbs
EDGE_MARGIN_HAZARD = 1.75  # min clearance (m) from wall / cliff / steep hill bank
COLLISION_PROBE_MAX = 30.0 # max collision probe distance (m)
OPEN_STAGE_GAP = 25.0      # start-to-end XZ gap (m) classifying an open stage
SIDE_ROAD_MEDIAN_HALF = 14 # rolling median half-window (~130 m) ignoring 10-40 m side roads
START_LANE_HOLD_DISTANCE = 50.0
START_LANE_BLEND_DISTANCE = 70.0
START_GRID_MARGIN_DISTANCE = 15.0
NON_PAVED_SURFACE_TOKENS = (
    "CURB", "KERB", "GRASS", "DIRT", "GRAV", "SAND",
    "MUD", "SNOW", "VERGE", "RUNOFF", "OFF",
    "DUST", "DRAIN", "DRIVEWAY", "GASROAD", "PARK", "MANSION", "PIT",
)
GARAGE_BACK = 6.0   # metres behind the pit box (unused for AC_PIT spawns)
# Spawn Practice/Qualifying at AC's verified AC_PIT spots when available
# (falling back to AC_START only when the track defines no usable pit stalls).
GARAGES_AT_GRID = False
PIT_PARALLEL_ALIGN = 0.7
PIT_PARALLEL_OFFSETS = (4.5, 3.5, 2.5)
PIT_ANGLED_OFFSETS = (7.0, 5.0, 3.5)
PIT_LEAD_DISTANCES = (8.0, 4.0)

VALID_NARROW_MODES = ("auto", "on", "off")
DEFAULT_NARROW_MODE = "auto"
# Tracks narrower than NARROW_WIDTH_THRESHOLD (median total width) or containing
# corners turning >= TIGHT_TURN_DEG_THRESHOLD degrees per 4.5 m waypoint trigger
# narrow-track AIW generation when aiw_narrow_mode=auto.
NARROW_WIDTH_THRESHOLD = 7.5
TIGHT_TURN_DEG_THRESHOLD = 32.0
NARROW_MIN_SPACING = 1.5
NARROW_MAX_SPACING = 3.0
NARROW_MAX_WPS = 4500
NARROW_TARGET_TURN_DEG = 22.0
NARROW_EDGE_FRAC = 0.42


def _memory_status():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    try:
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return "physical_memory=unavailable (GlobalMemoryStatusEx failed)"
        gib = 1024.0 ** 3
        return "physical_memory_available=%.2f GiB physical_memory_total=%.2f GiB" % (
            status.ullAvailPhys / gib, status.ullTotalPhys / gib)
    except (AttributeError, OSError) as exc:
        return "physical_memory=unavailable (%s)" % exc


def _memory_log(path, event, details=""):
    if path is None:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write("%s | %s | %s\n" % (event, details, _memory_status()))


def mirror_pos(p):
    return (-p[0], p[1], p[2])


def mirror_yaw(y):
    return -y


def face_out(yaw):
    """Turn an AC start or pit marker to the direction an rF2 car should face.

    AC marker headings are opposite the direction rF2 expects the spawned car
    to face.
    """
    return (yaw + math.pi + math.pi) % (2.0 * math.pi) - math.pi


def mul(a, b):
    r = [0.0] * 16
    for i in range(4):
        for j in range(4):
            r[i * 4 + j] = sum(a[i * 4 + t] * b[t * 4 + j] for t in range(4))
    return r


def world_matrix(node):
    chain = []
    n = node
    while n is not None:
        if n.matrix:
            chain.append(n.matrix)
        n = n.parent
    m = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    for c in chain:
        m = mul(m, c)
    return m


def transform(m, p):
    x, y, z = p
    return (x * m[0] + y * m[4] + z * m[8] + m[12],
            x * m[1] + y * m[5] + z * m[9] + m[13],
            x * m[2] + y * m[6] + z * m[10] + m[14])


def yaw_of(m):
    """Forward is the third row of a row major matrix."""
    return math.atan2(m[8], m[10])


class TriangleBuffer:
    """Compact triangle records: (x,z) per corner, followed by three heights."""

    def __init__(self):
        self.data = array("d")

    def __len__(self):
        return len(self.data) // 9

    def __iter__(self):
        values = self.data
        for i in range(0, len(values), 9):
            yield (((values[i], values[i + 1]),
                    (values[i + 2], values[i + 3]),
                    (values[i + 4], values[i + 5])),
                   (values[i + 6], values[i + 7], values[i + 8]))

    def extend(self, records):
        self.data.frombytes(records.tobytes())


def mesh_triangles(node, matrix):
    """Yield compact, world-space triangle records in bounded-size batches."""
    if node.raw is not None:
        data, vp, count, stride, ip, icount = node.raw
        vertices = np.ndarray(
            (count, 3), dtype="<f4", buffer=data, offset=vp,
            strides=(stride, 4)).astype(np.float64)
        indices = np.frombuffer(data, dtype="<u2", count=icount, offset=ip)
    else:
        vertices = np.asarray(node.verts, dtype=np.float64)
        indices = np.asarray(node.indices, dtype=np.uint16)

    m = np.asarray(matrix, dtype=np.float64)
    for first in range(0, len(indices), 196608):
        triangles = indices[first:first + 196608].reshape((-1, 3))
        points = vertices[triangles]
        x = (points[:, :, 0] * m[0] + points[:, :, 1] * m[4]
             + points[:, :, 2] * m[8] + m[12])
        y = (points[:, :, 0] * m[1] + points[:, :, 1] * m[5]
             + points[:, :, 2] * m[9] + m[13])
        z = (points[:, :, 0] * m[2] + points[:, :, 1] * m[6]
             + points[:, :, 2] * m[10] + m[14])
        records = np.empty((len(triangles), 9), dtype=np.float64)
        records[:, 0] = -x[:, 0]
        records[:, 1] = z[:, 0]
        records[:, 2] = -x[:, 1]
        records[:, 3] = z[:, 1]
        records[:, 4] = -x[:, 2]
        records[:, 5] = z[:, 2]
        records[:, 6:9] = y
        yield records



def _read_ai_file_full(path):
    """Read an AC binary v7 .ai spline plus per-point extra fields if present.

    AC v7 stores ``count`` 20-byte base records ``(x, y, z, dist, id)`` followed
    by an ``int32`` extra count and ``count`` 72-byte records (18 ``float32``s
    each), where ``col[0]`` is recorded speed (m/s), ``col[5]`` is ``sideLeft``
    and ``col[6]`` is ``sideRight`` (metres to AC's drivable track borders).
    """
    if not os.path.exists(path) or os.path.getsize(path) < 64:
        return None
    with open(path, "rb") as f:
        d = f.read()
    ver, count, _lap, _samples = struct.unpack_from("<4i", d, 0)
    if ver not in (7,) or count <= 0 or 16 + count * 20 > len(d):
        return None
    pts = []
    for i in range(count):
        x, y, z = struct.unpack_from("<3f", d, 16 + i * 20)
        pts.append((x, y, z))
    side_l = side_r = speed = None
    off = 16 + count * 20
    if off + 4 <= len(d):
        ecnt = struct.unpack_from("<i", d, off)[0]
        if ecnt == count and off + 4 + ecnt * 72 <= len(d):
            extra = np.frombuffer(
                d, dtype="<f4", count=ecnt * 18, offset=off + 4,
            ).reshape((ecnt, 18))
            speed = extra[:, 0].astype(np.float64).tolist()
            side_l = extra[:, 5].astype(np.float64).tolist()
            side_r = extra[:, 6].astype(np.float64).tolist()
    return {"pts": pts, "side_l": side_l, "side_r": side_r, "speed": speed}


def _read_ai_file(path):
    """Read an AC ``ai/*.ai`` spline file (fast_lane.ai / pit_lane.ai)."""
    info = _read_ai_file_full(path)
    return info["pts"] if info else []


def read_fast_lane(track_dir):
    """AC's own racing line, if the track ships one.

    Layout is a four int header then one record per point: position, distance
    along the lap, and an index. Tracks with no AI, such as drift pads, ship a
    stub of a few bytes and fall back to a generated loop.
    """
    return _read_ai_file(os.path.join(track_dir, "ai", "fast_lane.ai"))


def read_fast_lane_full(track_dir):
    """AC's racing line plus validated-ready extra corridor/speed arrays."""
    return _read_ai_file_full(os.path.join(track_dir, "ai", "fast_lane.ai"))


def validate_ac_borders(side_l, side_r, closed=True):
    """Validate and sanitize AC fast_lane.ai ``sideLeft``/``sideRight`` arrays.

    Returns ``(clean_l, clean_r)`` lists of floats when at least 95% of points
    carry plausible positive borders (median total width 2.5..35 m), sanitizing
    isolated mod raycast blowouts (>35 m or >2.2x local median) by interpolation.
    Returns ``(None, None)`` when borders are missing, zeroed, or unreliable.
    """
    if not side_l or not side_r or len(side_l) != len(side_r):
        return None, None
    n = len(side_l)
    if n < 8:
        return None, None
    sL = np.asarray(side_l, dtype=np.float64)
    sR = np.asarray(side_r, dtype=np.float64)
    finite = np.isfinite(sL) & np.isfinite(sR)
    pos_ok = finite & (sL > 0.05) & (sR > 0.05)
    if float(np.mean(pos_ok)) < 0.95:
        return None, None
    tot = sL + sR
    med_w = float(np.median(tot[pos_ok]))
    if not (2.5 <= med_w <= 35.0):
        return None, None

    half_w = min(40, max(8, n // 40))
    tot_med = np.asarray(_rolling_median(tot.tolist(), half_w=half_w, closed=closed), dtype=np.float64)
    max_ok = np.minimum(35.0, np.maximum(24.0, tot_med * 2.2))
    good = pos_ok & (tot <= max_ok) & (sL <= 28.0) & (sR <= 28.0)
    if float(np.mean(good)) < 0.90:
        return None, None

    if not np.all(good):
        good_idx = np.nonzero(good)[0]
        bad_idx = np.nonzero(~good)[0]
        if closed:
            xp = np.concatenate([good_idx - n, good_idx, good_idx + n])
            fpL = np.concatenate([sL[good_idx], sL[good_idx], sL[good_idx]])
            fpR = np.concatenate([sR[good_idx], sR[good_idx], sR[good_idx]])
        else:
            xp = good_idx
            fpL = sL[good_idx]
            fpR = sR[good_idx]
        sL = sL.copy()
        sR = sR.copy()
        sL[bad_idx] = np.interp(bad_idx, xp, fpL)
        sR[bad_idx] = np.interp(bad_idx, xp, fpR)

    return sL.tolist(), sR.tolist()


def _project_polyline_to_center(center, perps, src_pts, src_sL=None, src_sR=None,
                                closed=True):
    """Project a high-res polyline onto ``center`` along transverse planes.

    Returns ``(lats, proj_sL, proj_sR)`` where ``lats[i]`` is the signed lateral
    offset along ``perps[i]`` (+ = rF2 RIGHT), and ``proj_sL``/``proj_sR`` are
    linearly interpolated border widths (or ``None`` if not supplied).
    """
    m = len(center)
    ns = len(src_pts)
    lats = [0.0] * m
    out_sL = [0.0] * m if src_sL is not None else None
    out_sR = [0.0] * m if src_sR is not None else None
    if not m or ns < 2:
        return lats, out_sL, out_sR

    src = np.asarray(src_pts, dtype=np.float64)
    sx, sy, sz = src[:, 0], src[:, 1], src[:, 2]
    has_sides = (src_sL is not None and src_sR is not None
                 and len(src_sL) == ns and len(src_sR) == ns)

    for i in range(m):
        cx, cy, cz = center[i]
        rx, _ry, rz = perps[i]
        rl = math.hypot(rx, rz) or 1.0
        ux, uz = rx / rl, rz / rl
        # Forward unit tangent corresponding to rF2 right = (+fz, -fx)
        tx, tz = -uz, ux

        d2 = (sx - cx) ** 2 + (sz - cz) ** 2 + 9.0 * (sy - cy) ** 2
        j = int(np.argmin(d2))

        cand_segs = []
        if closed or j > 0:
            cand_segs.append(((j - 1) % ns, j))
        if closed or j < ns - 1:
            cand_segs.append((j, (j + 1) % ns))

        best_p = (sx[j], sy[j], sz[j])
        best_a, best_b, best_u = j, j, 0.0
        best_along = abs((sx[j] - cx) * tx + (sz[j] - cz) * tz)
        for a_i, b_i in cand_segs:
            da = (sx[a_i] - cx) * tx + (sz[a_i] - cz) * tz
            db = (sx[b_i] - cx) * tx + (sz[b_i] - cz) * tz
            denom = db - da
            if abs(denom) > 1e-6:
                u = max(0.0, min(1.0, -da / denom))
            else:
                u = 0.0 if abs(da) <= abs(db) else 1.0
            px = sx[a_i] + u * (sx[b_i] - sx[a_i])
            py = sy[a_i] + u * (sy[b_i] - sy[a_i])
            pz = sz[a_i] + u * (sz[b_i] - sz[a_i])
            along = abs((px - cx) * tx + (pz - cz) * tz)
            if along < best_along:
                best_along = along
                best_p = (px, py, pz)
                best_a, best_b, best_u = a_i, b_i, u

        lats[i] = (best_p[0] - cx) * ux + (best_p[2] - cz) * uz
        if has_sides:
            out_sL[i] = src_sL[best_a] + best_u * (src_sL[best_b] - src_sL[best_a])
            out_sR[i] = src_sR[best_a] + best_u * (src_sR[best_b] - src_sR[best_a])

    return lats, out_sL, out_sR


def estimate_lap_time(drive_pts, closed=True, narrow=False):
    """Estimate realistic lap/stage time (seconds) from driving-line curvature."""
    n = len(drive_pts)
    if n < 4:
        return 60.0
    pts = np.asarray(drive_pts, dtype=np.float64)
    nseg = n if closed else n - 1
    nxt = np.roll(pts, -1, axis=0)
    ds = np.hypot(nxt[:nseg, 0] - pts[:nseg, 0], nxt[:nseg, 2] - pts[:nseg, 2])
    total = float(np.sum(ds))
    if total < 10.0:
        return max(10.0, total / 25.0)

    a_lat = 9.5 if narrow else 14.0
    a_acc = 4.5 if narrow else 6.0
    a_brk = 11.0 if narrow else 15.0
    v_max = 46.0 if narrow else 78.0

    v = np.full(n, v_max, dtype=np.float64)
    i_start = 0 if closed else 1
    i_end = n if closed else n - 1
    for i in range(i_start, i_end):
        im = (i - 1) % n
        ip = (i + 1) % n
        v1x, v1z = pts[i, 0] - pts[im, 0], pts[i, 2] - pts[im, 2]
        v2x, v2z = pts[ip, 0] - pts[i, 0], pts[ip, 2] - pts[i, 2]
        l1 = math.hypot(v1x, v1z)
        l2 = math.hypot(v2x, v2z)
        l3 = math.hypot(pts[ip, 0] - pts[im, 0], pts[ip, 2] - pts[im, 2])
        cross = abs(v1x * v2z - v1z * v2x)
        if l1 > 0.2 and l2 > 0.2 and cross > 1e-4:
            R = (l1 * l2 * l3) / (2.0 * cross)
            v[i] = min(v[i], math.sqrt(a_lat * R))

    passes = 3 if closed else 1
    for _ in range(passes):
        for i in range(nseg):
            ip = (i + 1) % n
            v[ip] = min(v[ip], math.sqrt(v[i] * v[i] + 2.0 * a_acc * ds[i]))
        for i in range(nseg - 1, -1, -1):
            ip = (i + 1) % n
            v[i] = min(v[i], math.sqrt(v[ip] * v[ip] + 2.0 * a_brk * ds[i]))

    v_seg = np.maximum(3.0, 0.5 * (v[:nseg] + np.roll(v, -1)[:nseg]))
    return max(10.0, float(np.sum(ds / v_seg)))


def read_pit_lane(track_dir):
    """AC's own ``ai/pit_lane.ai`` pit spline, if present and non-empty."""
    return _read_ai_file(os.path.join(track_dir, "ai", "pit_lane.ai"))


def resample_line(pts, spacing):
    """Even spacing around a closed line."""
    n = len(pts)
    seg, total = [], 0.0
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        d = math.hypot(b[0] - a[0], b[2] - a[2])
        seg.append(d)
        total += d
    count = max(16, int(total / spacing))
    step = total / count
    out, idx, acc = [], 0, 0.0
    for j in range(count):
        target = j * step
        while idx < n - 1 and acc + seg[idx] < target:
            acc += seg[idx]
            idx += 1
        a, b = pts[idx], pts[(idx + 1) % n]
        t = (target - acc) / seg[idx] if seg[idx] > 1e-6 else 0.0
        out.append(tuple(a[k] + (b[k] - a[k]) * t for k in range(3)))
    return out, total


def _marker_sort_key(item):
    tail = item[2].rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def fallback_grid_starts(starts, pits=(), hotlaps=(), wps=(), max_wp_spots=8):
    """Ensure [GRID] and [TELEPORT] always have spawn entries.

    Point-to-point AC tracks (e.g. touge/drift stages) frequently omit
    AC_START_* markers and only define AC_PIT_* or AC_HOTLAP_START_* dummies.
    rF2 crashes or fails to spawn when an AIW's [GRID]/[TELEPORT] sections are empty.
    """
    if starts:
        return list(starts), None
    if pits:
        return list(pits), "AC_PIT"
    if hotlaps:
        return list(hotlaps), "AC_HOTLAP_START"
    if not wps:
        return [], None

    n = len(wps)
    step = max(1, int(round(8.0 / SPACING)))
    count = min(max_wp_spots, max(1, n // step))
    generated = []
    for k in range(count):
        idx = (-k * step) % n
        x, y, z, _half = wps[idx]
        if n > 1:
            nx, _, nz, _ = wps[(idx + 1) % n]
            fx, fz = nx - x, nz - z
            yaw = math.atan2(fx, fz) if math.hypot(fx, fz) > 1e-6 else 0.0
        else:
            yaw = 0.0
        generated.append(((x, y, z), yaw, "WP_START_%d" % k))
    return generated, "waypoints"


_UNMATCHED_NON_ROAD_PREFIXES = (
    "WALL", "BARRIER", "FENCE", "TYRE", "TIRE", "GUARD", "ARMCO",
    "COLL", "CONE", "POST", "POLE", "ROOF", "CEIL",
)


def collect(k, valid_keys=None, road=None, solid=None, hotlaps=None,
            unmatched_road=None, known_keys=None):
    """Split the model into spawn markers, collidable surfaces and drivable ones.

    Which surfaces count as drivable comes from AC's own surfaces file, where
    each one is flagged valid or not. Matching on the name "ROAD" only works on
    tracks that happen to use it; real circuits use names like ASPHNEW or RDOLD.

    When ``unmatched_road`` and ``known_keys`` are supplied, physical meshes
    whose surface name matches neither ``surfaces.ini`` nor standard wall/off-road
    keys (e.g. ``1FLOOR0`` on ``lutech_karting``) are collected as fallback road.
    """
    starts, pits = [], []
    road = TriangleBuffer() if road is None else road
    solid = TriangleBuffer() if solid is None else solid
    for n in k.walk():
        if n.type == 1 and n.matrix:
            if n.name.startswith("AC_START"):
                m = world_matrix(n)
                starts.append(((m[12], m[13], m[14]), yaw_of(m), n.name))
            elif n.name.startswith("AC_PIT"):
                m = world_matrix(n)
                pits.append(((m[12], m[13], m[14]), yaw_of(m), n.name))
            elif hotlaps is not None and n.name.startswith("AC_HOTLAP_START"):
                m = world_matrix(n)
                hotlaps.append(((m[12], m[13], m[14]), yaw_of(m), n.name))
        elif n.type in (2, 3) and n.vertex_count:
            up = n.name.upper()
            if not up[:1].isdigit():
                continue
            stripped = up.lstrip("0123456789")
            drivable = False
            if valid_keys:
                drivable = any(stripped.startswith(k) for k in valid_keys)
            else:
                drivable = "ROAD" in up
            is_unmatched_road = (
                unmatched_road is not None
                and not drivable
                and known_keys is not None
                and not any(stripped.startswith(kk) for kk in known_keys)
                and not any(stripped.startswith(p) for p in _UNMATCHED_NON_ROAD_PREFIXES)
            )
            m = world_matrix(n)
            for records in mesh_triangles(n, m):
                solid.extend(records)
                if drivable:
                    road.extend(records)
                elif is_unmatched_road:
                    unmatched_road.extend(records)

    starts.sort(key=_marker_sort_key)
    pits.sort(key=_marker_sort_key)
    if hotlaps is not None:
        hotlaps.sort(key=_marker_sort_key)
    return starts, pits, road, solid


class SurfaceProbe:
    """Fast vectorized spatial-grid surface probe (handles 5M+ triangles in <3s).

    Supports exact multi-layer vertical queries (``heights``, ``below``,
    ``nearest``) without averaging across stacked bridges or mountains.
    """

    def __init__(self, tris, cell=8.0, corridor_pts=None, corridor_pad=40.0):
        a = np.frombuffer(tris.data, dtype=np.float64).reshape((-1, 9))
        self.inv = 1.0 / float(cell)
        if not len(a):
            self.x1 = self.z1 = self.x2 = self.z2 = self.x3 = self.z3 = np.empty(0)
            self.y = np.empty((0, 3))
            self.den = self.minx = self.maxx = self.minz = self.maxz = np.empty(0)
            self.bins = {}
            self.large = np.empty(0, dtype=np.int32)
            return

        if corridor_pts is not None and len(corridor_pts):
            pad_cell = float(corridor_pad)
            inv_p = 1.0 / pad_cell
            pts_arr = np.asarray([(p[0], p[2]) for p in corridor_pts], dtype=np.float64)
            px = np.floor(pts_arr[:, 0] * inv_p).astype(np.int64)
            pz = np.floor(pts_arr[:, 1] * inv_p).astype(np.int64)
            active = set()
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    keys = ((px + dx) << 32) ^ ((pz + dz) & 0xFFFFFFFF)
                    active.update(keys.tolist())
            tx = (a[:, 0] + a[:, 2] + a[:, 4]) * (1.0 / 3.0)
            tz = (a[:, 1] + a[:, 3] + a[:, 5]) * (1.0 / 3.0)
            cx = np.floor(tx * inv_p).astype(np.int64)
            cz = np.floor(tz * inv_p).astype(np.int64)
            ckeys = (cx << 32) ^ (cz & 0xFFFFFFFF)
            active_arr = np.array(sorted(active), dtype=np.int64)
            pos = np.searchsorted(active_arr, ckeys)
            pos_clip = np.minimum(pos, len(active_arr) - 1)
            in_corr = (pos < len(active_arr)) & (active_arr[pos_clip] == ckeys)
            minx_all = np.minimum(np.minimum(a[:, 0], a[:, 2]), a[:, 4])
            maxx_all = np.maximum(np.maximum(a[:, 0], a[:, 2]), a[:, 4])
            minz_all = np.minimum(np.minimum(a[:, 1], a[:, 3]), a[:, 5])
            maxz_all = np.maximum(np.maximum(a[:, 1], a[:, 3]), a[:, 5])
            big_ov = (
                (((maxx_all - minx_all) > pad_cell) | ((maxz_all - minz_all) > pad_cell))
                & (maxx_all >= pts_arr[:, 0].min() - pad_cell)
                & (minx_all <= pts_arr[:, 0].max() + pad_cell)
                & (maxz_all >= pts_arr[:, 1].min() - pad_cell)
                & (minz_all <= pts_arr[:, 1].max() + pad_cell)
            )
            a = np.ascontiguousarray(a[in_corr | big_ov])

        self.x1, self.z1, self.x2, self.z2, self.x3, self.z3 = (
            a[:, i] for i in range(6))
        self.y = a[:, 6:9]
        self.den = ((self.z2 - self.z3) * (self.x1 - self.x3)
                    + (self.x3 - self.x2) * (self.z1 - self.z3))
        self.minx = np.minimum(np.minimum(self.x1, self.x2), self.x3)
        self.maxx = np.maximum(np.maximum(self.x1, self.x2), self.x3)
        self.minz = np.minimum(np.minimum(self.z1, self.z2), self.z3)
        self.maxz = np.maximum(np.maximum(self.z1, self.z2), self.z3)

        valid = np.nonzero(np.abs(self.den) > 1e-9)[0].astype(np.int32)
        if not len(valid):
            self.bins = {}
            self.large = np.empty(0, dtype=np.int32)
            return

        gx0 = np.floor(self.minx[valid] * self.inv).astype(np.int64)
        gx1 = np.floor(self.maxx[valid] * self.inv).astype(np.int64)
        gz0 = np.floor(self.minz[valid] * self.inv).astype(np.int64)
        gz1 = np.floor(self.maxz[valid] * self.inv).astype(np.int64)
        span_x = gx1 - gx0
        span_z = gz1 - gz0

        is_single = (span_x == 0) & (span_z == 0)
        is_large = (span_x > 25) | (span_z > 25)
        is_multi = (~is_single) & (~is_large)
        self.large = valid[is_large]

        keys_parts = []
        tris_parts = []
        if np.any(is_single):
            keys_parts.append((gx0[is_single] << 32) ^ (gz0[is_single] & 0xFFFFFFFF))
            tris_parts.append(valid[is_single])
        if np.any(is_multi):
            mv = valid[is_multi]
            mx0, mx1 = gx0[is_multi], gx1[is_multi]
            mz0, mz1 = gz0[is_multi], gz1[is_multi]
            nx = mx1 - mx0 + 1
            nz = mz1 - mz0 + 1
            counts = nx * nz
            rep_t = np.repeat(mv, counts)
            tot = int(counts.sum())
            starts = np.cumsum(counts) - counts
            local = np.arange(tot, dtype=np.int64) - np.repeat(starts, counts)
            r_nx = np.repeat(nx, counts)
            cgx = np.repeat(mx0, counts) + (local % r_nx)
            cgz = np.repeat(mz0, counts) + (local // r_nx)
            keys_parts.append((cgx << 32) ^ (cgz & 0xFFFFFFFF))
            tris_parts.append(rep_t)

        if not keys_parts:
            self.bins = {}
            return
        all_keys = np.concatenate(keys_parts)
        all_tris = np.concatenate(tris_parts)
        order = np.argsort(all_keys, kind="mergesort")
        s_keys = all_keys[order]
        s_tris = all_tris[order]
        uniq, idx = np.unique(s_keys, return_index=True)
        self.bins = dict(zip(uniq.tolist(), np.split(s_tris, idx[1:])))

    def heights(self, x, z):
        key = (math.floor(x * self.inv) << 32) ^ (math.floor(z * self.inv) & 0xFFFFFFFF)
        cell_k = self.bins.get(key)
        if cell_k is not None and len(cell_k):
            k = np.concatenate((cell_k, self.large)) if len(self.large) else cell_k
        elif len(self.large):
            k = self.large
        else:
            return []
        m = ((self.minx[k] <= x) & (x <= self.maxx[k])
             & (self.minz[k] <= z) & (z <= self.maxz[k]))
        k = k[m]
        if not len(k):
            return []
        d = self.den[k]
        a = ((self.z2[k] - self.z3[k]) * (x - self.x3[k])
             + (self.x3[k] - self.x2[k]) * (z - self.z3[k])) / d
        b = ((self.z3[k] - self.z1[k]) * (x - self.x3[k])
             + (self.x1[k] - self.x3[k]) * (z - self.z3[k])) / d
        inside = (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6)
        if not np.any(inside):
            return []
        ys = self.y[k[inside]]
        ai = a[inside]
        bi = b[inside]
        h = ai * ys[:, 0] + bi * ys[:, 1] + (1 - ai - bi) * ys[:, 2]
        return sorted(float(v) for v in h)

    def below(self, x, y, z, reach=3.0):
        """The highest surface under (x, y, z), or None."""
        hs = [h for h in self.heights(x, z) if h <= y + reach]
        return hs[-1] if hs else None

    def nearest(self, x, y, z, max_dy=2.0):
        """Surface height closest to ``y`` within ``max_dy``, or None."""
        hs = self.heights(x, z)
        if not hs:
            return None
        best = min(hs, key=lambda h: abs(h - y))
        return best if abs(best - y) <= max_dy else None


class WallProbe:
    """Vectorized 3D horizontal raycast against steep/vertical solid triangles.

    Uses exact 3D Möller-Trumbore ray-triangle intersection at multiple barrier
    heights above the road so steep cliff/terrain triangles passing underneath
    bridges or overhanging above the road never trigger false wall hits.
    """

    def __init__(self, tris, cell=8.0, max_ny=0.55, corridor_pts=None, corridor_pad=40.0):
        a = np.frombuffer(tris.data, dtype=np.float64).reshape((-1, 9))
        self.inv = 1.0 / float(cell)
        empty = np.empty(0, dtype=np.float64)
        self.v1x = self.v1y = self.v1z = empty
        self.e1x = self.e1y = self.e1z = empty
        self.e2x = self.e2y = self.e2z = empty
        self.ylo = self.yhi = empty
        self.bins = {}
        if not len(a):
            return

        if corridor_pts is not None and len(corridor_pts):
            pad_cell = float(corridor_pad)
            inv_p = 1.0 / pad_cell
            pts_arr = np.asarray([(p[0], p[2]) for p in corridor_pts], dtype=np.float64)
            px = np.floor(pts_arr[:, 0] * inv_p).astype(np.int64)
            pz = np.floor(pts_arr[:, 1] * inv_p).astype(np.int64)
            active = set()
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    keys = ((px + dx) << 32) ^ ((pz + dz) & 0xFFFFFFFF)
                    active.update(keys.tolist())
            tx = (a[:, 0] + a[:, 2] + a[:, 4]) * (1.0 / 3.0)
            tz = (a[:, 1] + a[:, 3] + a[:, 5]) * (1.0 / 3.0)
            ckeys = (np.floor(tx * inv_p).astype(np.int64) << 32) ^ (
                np.floor(tz * inv_p).astype(np.int64) & 0xFFFFFFFF)
            active_arr = np.array(sorted(active), dtype=np.int64)
            pos = np.searchsorted(active_arr, ckeys)
            pos_clip = np.minimum(pos, len(active_arr) - 1)
            in_corr = (pos < len(active_arr)) & (active_arr[pos_clip] == ckeys)
            a = np.ascontiguousarray(a[in_corr])
            if not len(a):
                return

        p1x, p1z, p2x, p2z, p3x, p3z = (a[:, i] for i in range(6))
        p1y, p2y, p3y = a[:, 6], a[:, 7], a[:, 8]
        ux, uy, uz = p2x - p1x, p2y - p1y, p2z - p1z
        vx, vy, vz = p3x - p1x, p3y - p1y, p3z - p1z
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
        keep = (nlen > 1e-4) & (np.abs(ny) < max_ny * nlen)
        if not np.any(keep):
            return

        x1, y1, z1 = p1x[keep], p1y[keep], p1z[keep]
        x2, y2, z2 = p2x[keep], p2y[keep], p2z[keep]
        x3, y3, z3 = p3x[keep], p3y[keep], p3z[keep]
        self.v1x, self.v1y, self.v1z = x1, y1, z1
        self.e1x, self.e1y, self.e1z = x2 - x1, y2 - y1, z2 - z1
        self.e2x, self.e2y, self.e2z = x3 - x1, y3 - y1, z3 - z1
        self.ylo = np.minimum(np.minimum(y1, y2), y3)
        self.yhi = np.maximum(np.maximum(y1, y2), y3)

        n_e = len(x1)
        idx = np.arange(n_e, dtype=np.int32)
        minx = np.minimum(np.minimum(x1, x2), x3)
        maxx = np.maximum(np.maximum(x1, x2), x3)
        minz = np.minimum(np.minimum(z1, z2), z3)
        maxz = np.maximum(np.maximum(z1, z2), z3)
        gx0 = np.floor(minx * self.inv).astype(np.int64)
        gx1 = np.floor(maxx * self.inv).astype(np.int64)
        gz0 = np.floor(minz * self.inv).astype(np.int64)
        gz1 = np.floor(maxz * self.inv).astype(np.int64)
        span_x = gx1 - gx0
        span_z = gz1 - gz0
        good = (span_x <= 25) & (span_z <= 25)
        idx = idx[good]
        gx0, gx1, gz0, gz1 = gx0[good], gx1[good], gz0[good], gz1[good]
        nx_c = gx1 - gx0 + 1
        nz_c = gz1 - gz0 + 1
        counts = nx_c * nz_c
        tot = int(counts.sum())
        if not tot:
            return
        rep_e = np.repeat(idx, counts)
        starts = np.cumsum(counts) - counts
        local = np.arange(tot, dtype=np.int64) - np.repeat(starts, counts)
        r_nx = np.repeat(nx_c, counts)
        cgx = np.repeat(gx0, counts) + (local % r_nx)
        cgz = np.repeat(gz0, counts) + (local // r_nx)
        all_keys = (cgx << 32) ^ (cgz & 0xFFFFFFFF)
        order = np.argsort(all_keys, kind="mergesort")
        s_keys = all_keys[order]
        s_e = rep_e[order]
        uniq, uidx = np.unique(s_keys, return_index=True)
        self.bins = dict(zip(uniq.tolist(), np.split(s_e, uidx[1:])))

    def raycast(self, ox, oy, oz, dx, dz, max_dist=20.0, y_lo_off=0.15, y_hi_off=1.8):
        """Return 3D distance to nearest vertical obstacle along (dx, 0, dz), or max_dist."""
        if not len(self.v1x):
            return max_dist
        ex, ez = ox + dx * max_dist, oz + dz * max_dist
        gx0 = math.floor(min(ox, ex) * self.inv)
        gx1 = math.floor(max(ox, ex) * self.inv)
        gz0 = math.floor(min(oz, ez) * self.inv)
        gz1 = math.floor(max(oz, ez) * self.inv)
        cand = []
        for gz in range(gz0, gz1 + 1):
            for gx in range(gx0, gx1 + 1):
                arr = self.bins.get((gx << 32) ^ (gz & 0xFFFFFFFF))
                if arr is not None:
                    cand.append(arr)
        if not cand:
            return max_dist
        k = np.unique(np.concatenate(cand)) if len(cand) > 1 else cand[0]
        k = k[(self.yhi[k] >= oy + y_lo_off) & (self.ylo[k] <= oy + y_hi_off)]
        if not len(k):
            return max_dist

        e1x, e1y, e1z = self.e1x[k], self.e1y[k], self.e1z[k]
        e2x, e2y, e2z = self.e2x[k], self.e2y[k], self.e2z[k]
        hx = -dz * e2y
        hy = dz * e2x - dx * e2z
        hz = dx * e2y
        det = e1x * hx + e1y * hy + e1z * hz
        ok = np.abs(det) > 1e-8
        if not np.any(ok):
            return max_dist
        k = k[ok]
        e1x, e1y, e1z = e1x[ok], e1y[ok], e1z[ok]
        e2x, e2y, e2z = e2x[ok], e2y[ok], e2z[ok]
        hx, hy, hz = hx[ok], hy[ok], hz[ok]
        inv_det = 1.0 / det[ok]
        v1x, v1y, v1z = self.v1x[k], self.v1y[k], self.v1z[k]
        sx = ox - v1x
        sz = oz - v1z

        best_t = float(max_dist)
        for h_off in (0.30, 0.75, 1.30):
            if h_off < y_lo_off or h_off > y_hi_off:
                continue
            sy = (oy + h_off) - v1y
            u = (sx * hx + sy * hy + sz * hz) * inv_det
            ok_u = (u >= -1e-4) & (u <= 1.0 + 1e-4)
            if not np.any(ok_u):
                continue
            qx = sy * e1z - sz * e1y
            qy = sz * e1x - sx * e1z
            qz = sx * e1y - sy * e1x
            v = (dx * qx + dz * qz) * inv_det
            t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
            hit = ok_u & (v >= -1e-4) & (u + v <= 1.0 + 1e-4) & (t > 0.05) & (t < best_t)
            if np.any(hit):
                best_t = float(np.min(t[hit]))
        return best_t


class ProbeGround:
    """Lightweight on-road/height ground adapter backed by SurfaceProbe.

    Avoids allocating a multi-gigabyte 1 m RoadGrid on 24+ km open-world maps
    like Pacific Coast Highway when AC's fast_lane.ai is already available.
    """

    def __init__(self, road_probe, solid_probe):
        self.road_probe = road_probe
        self.probe = solid_probe

    def on_road(self, x, z):
        return bool(self.road_probe.heights(x, z))

    def height(self, x, z, ref=None):
        if ref is not None:
            h = self.probe.below(x, ref, z)
            if h is not None:
                return h
        hs = self.road_probe.heights(x, z)
        return hs[-1] if hs else 0.0


def paved_surface_keys(surf, key_stem_fn):
    """Return high-grip main-road surface keys, excluding curbs/dirt/side-road keys."""
    paved = {
        key_stem_fn(key)
        for key, info in surf.items()
        if info.get("valid")
        and info.get("friction", 1.0) >= 0.88
        and not any(tok in key.upper() for tok in NON_PAVED_SURFACE_TOKENS)
    } - {""}
    if paved:
        return paved
    return {key_stem_fn(key) for key, info in surf.items() if info.get("valid")} - {""}


def rf2_right_xz(fx, fz):
    """Unit horizontal vector pointing to DRIVER'S RIGHT in rF2 left-handed space.

    Verified against stock rF2 AIWs (LochDrummond_Long, Joesville_Speedway):
    dot(wp_perp, (+fz, 0, -fx)) == +1.000.
    """
    fl = math.hypot(fx, fz)
    if fl < 1e-9:
        return (1.0, 0.0)
    return (fz / fl, -fx / fl)


def probe_road_edge(road_probe, x, y, z, dx, dz, step=0.15, max_dist=18.0,
                    wall_probe=None):
    """Walk outward along (dx, dz) staying on paved road, tracking local elevation.

    When ``wall_probe`` is provided, stops at the nearest solid wall so indoor
    or street circuits whose continuous road floor passes underneath tire
    barriers never measure into adjacent lanes.
    """
    if wall_probe is not None:
        wall_d = wall_probe.raycast(x, y, z, dx, dz, max_dist=max_dist)
        max_dist = min(max_dist, wall_d)
    cur_y = y
    last_ok = 0.0
    for s in range(1, int(max_dist / step) + 1):
        d = s * step
        h = road_probe.nearest(x + dx * d, cur_y, z + dz * d, max_dy=0.75)
        if h is not None:
            cur_y = h
            last_ok = d
        else:
            break
    return last_ok


def probe_collision_edge(road_probe, solid_probe, wall_probe,
                         x, y, z, dx, dz, road_edge, step=0.25, max_dist=22.0,
                         allow_kerb=False):
    """Walk outward along (dx, dz) to nearest wall, steep bank, or cliff drop-off."""
    wall_d = wall_probe.raycast(x, y, z, dx, dz, max_dist=max_dist) if wall_probe is not None else max_dist
    limit = min(max_dist, wall_d)
    edge_d = max(0.0, road_edge - 0.1)
    edge_y = road_probe.nearest(x + dx * edge_d, y, z + dz * edge_d, max_dy=1.5)
    if edge_y is None and allow_kerb:
        edge_y = solid_probe.below(x + dx * edge_d, y + 1.5, z + dz * edge_d, reach=1.5)
    if edge_y is None:
        edge_y = y
    cur_y = edge_y
    last_safe = min(road_edge, wall_d)
    d = road_edge + step
    while d <= limit:
        h = solid_probe.below(x + dx * d, cur_y + 1.5, z + dz * d, reach=1.5)
        if h is None:
            break
        dy_step = h - cur_y
        dy_from_edge = h - edge_y
        if allow_kerb and (d - road_edge) <= 2.5:
            # Racing kerbs (8-12 cm high) and uphill banking (e.g. Eau Rouge)
            # are not barriers; real barriers are already bounded by wall_probe.
            slope_lim = 0.65
            up_lim = 0.65
            down_lim = -0.65
        else:
            slope_lim = 0.30
            up_lim = 0.35
            down_lim = -0.45
        if abs(dy_step / step) > slope_lim or dy_from_edge > up_lim or dy_from_edge < down_lim:
            break
        cur_y = h
        last_safe = d
        d += step
    return last_safe


def resample_polyline(pts, spacing=SPACING, closed=True):
    """Evenly resample an open or closed 3D polyline by horizontal arc length."""
    n = len(pts)
    if n < 2:
        return list(pts), 0.0
    nseg = n if closed else n - 1
    seg = [math.hypot(pts[(i + 1) % n][0] - pts[i][0],
                      pts[(i + 1) % n][2] - pts[i][2]) for i in range(nseg)]
    total = sum(seg)
    if total < 1e-6:
        return list(pts), 0.0
    if closed:
        count = max(16, int(round(total / spacing)))
        step = total / count
        targets = [j * step for j in range(count)]
    else:
        count = max(4, int(round(total / spacing)))
        step = total / count
        targets = [j * step for j in range(count)] + [total]
    out = []
    idx, acc = 0, 0.0
    for target in targets:
        while idx < nseg - 1 and acc + seg[idx] < target:
            acc += seg[idx]
            idx += 1
        t = (target - acc) / seg[idx] if seg[idx] > 1e-6 else 0.0
        t = max(0.0, min(1.0, t))
        a, b = pts[idx], pts[(idx + 1) % n]
        out.append((a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    a[2] + (b[2] - a[2]) * t))
    return out, total


def _rolling_median(arr, half_w=SIDE_ROAD_MEDIAN_HALF, closed=True):
    n = len(arr)
    out = []
    for i in range(n):
        if closed:
            vals = sorted(arr[(i + k) % n] for k in range(-half_w, half_w + 1))
        else:
            lo, hi = max(0, i - half_w), min(n, i + half_w + 1)
            vals = sorted(arr[lo:hi])
        out.append(vals[len(vals) // 2])
    return out


def _wall_crosses_move(wall_probe, x0, y0, z0, x1, z1, min_clear=0.25):
    """Return True if a solid wall crosses (x0,z0)->(x1,z1) or sits within min_clear past (x1,z1)."""
    if wall_probe is None:
        return False
    dx, dz = x1 - x0, z1 - z0
    dist = math.hypot(dx, dz)
    if dist < 1e-3:
        return False
    limit = dist + min_clear
    hit = wall_probe.raycast(x0, y0, z0, dx / dist, dz / dist, max_dist=limit)
    return hit < limit


def _taubin_smooth_xz(pts, road_probe, closed=True, passes=5, lam=0.45, mu=-0.47,
                      wall_probe=None, fallback_probe=None):
    """Zero-shrinkage Taubin smoothing in XZ keeping points on paved road and clear of walls."""
    n = len(pts)
    if n < 3:
        return list(pts)
    cur = list(pts)
    i_start = 0 if closed else 1
    i_end = n if closed else n - 1
    for _ in range(passes):
        for w in (lam, mu):
            nxt = list(cur)
            for i in range(i_start, i_end):
                ax, ay, az = cur[(i - 1) % n]
                bx, by, bz = cur[i]
                cx, cy, cz = cur[(i + 1) % n]
                sx = bx + w * (0.5 * (ax + cx) - bx)
                sz = bz + w * (0.5 * (az + cz) - bz)
                sy = road_probe.nearest(sx, by, sz, max_dy=1.2)
                if sy is None and fallback_probe is not None:
                    sy = fallback_probe.nearest(sx, by, sz, max_dy=1.2)
                if sy is None:
                    continue
                if wall_probe is not None:
                    if _wall_crosses_move(wall_probe, bx, by, bz, sx, sz, min_clear=0.25):
                        continue
                    if (_wall_crosses_move(wall_probe, ax, ay, az, sx, sz, min_clear=0.0)
                            and not _wall_crosses_move(wall_probe, ax, ay, az, bx, bz, min_clear=0.0)):
                        continue
                    if (_wall_crosses_move(wall_probe, sx, sy, sz, cx, cz, min_clear=0.0)
                            and not _wall_crosses_move(wall_probe, bx, by, bz, cx, cz, min_clear=0.0)):
                        continue
                nxt[i] = (sx, sy, sz)
            cur = nxt
    return cur


def suppress_side_road_spikes(arr, max_above_median=1.0, half_w=SIDE_ROAD_MEDIAN_HALF,
                              closed=True, max_rate=0.45):
    """Cap transient corridor spikes caused by side-road/driveway intersections.

    Side roads entering a highway (e.g. Pacific Coast Highway's 9-28 m side-road
    mouths) briefly blow out lateral road probes from ~4.5 m to 15-20 m. Capping
    values against a ~130 m rolling median ignores side-road openings while
    preserving genuine >100 m road widenings, and rate-limiting prevents sudden
    corridor pinches that make AI brake unexpectedly when passing junctions.
    """
    n = len(arr)
    if n < 3:
        return list(arr)
    med = _rolling_median(arr, half_w=half_w, closed=closed)
    out = [min(v, m + max_above_median) for v, m in zip(arr, med)]
    # Conservative min-biased smoothing so narrow walls/pinches are never widened
    i_start = 0 if closed else 1
    i_end = n if closed else n - 1
    for _ in range(2):
        nxt = list(out)
        for i in range(i_start, i_end):
            avg = 0.25 * out[(i - 1) % n] + 0.5 * out[i] + 0.25 * out[(i + 1) % n]
            nxt[i] = min(out[i], avg) if out[i] < avg else 0.5 * out[i] + 0.5 * avg
        out = nxt
    # Rate-limit outward growth so sudden openings never create a sharp exit pinch
    passes = 2 if closed else 1
    for _ in range(passes):
        for i in range(1, n):
            out[i] = min(out[i], out[i - 1] + max_rate)
        if closed:
            out[0] = min(out[0], out[n - 1] + max_rate)
        for i in range(n - 2, -1, -1):
            out[i] = min(out[i], out[i + 1] + max_rate)
        if closed:
            out[n - 1] = min(out[n - 1], out[0] + max_rate)
    return out


def solve_min_curvature_path(center, perps, lo_env, hi_env, closed=True,
                             w_center=1e-5, w_smooth=1e-5, iters=600,
                             target_center=None, init_lat=None):
    """Compute C2-smooth minimum-curvature lateral offsets in ``[lo_env, hi_env]``."""
    n = len(center)
    if n < 3:
        return [0.5 * (lo + hi) for lo, hi in zip(lo_env, hi_env)]

    ds = np.zeros(n, dtype=np.float64)
    kc = np.zeros(n, dtype=np.float64)
    for i in range(n):
        im = (i - 1) % n if closed else max(0, i - 1)
        ip = (i + 1) % n if closed else min(n - 1, i + 1)
        d1 = math.hypot(center[i][0] - center[im][0], center[i][2] - center[im][2])
        d2 = math.hypot(center[ip][0] - center[i][0], center[ip][2] - center[i][2])
        ds[i] = max(1.0, 0.5 * (d1 + d2)) if (closed or (0 < i < n - 1)) else max(1.0, d1 + d2)
        if closed or (0 < i < n - 1):
            v1x, v1z = center[i][0] - center[im][0], center[i][2] - center[im][2]
            v2x, v2z = center[ip][0] - center[i][0], center[ip][2] - center[i][2]
            l1 = math.hypot(v1x, v1z) or 1.0
            l2 = math.hypot(v2x, v2z) or 1.0
            dtx, dtz = v2x / l2 - v1x / l1, v2z / l2 - v1z / l1
            rx, _, rz = perps[i]
            rl = math.hypot(rx, rz) or 1.0
            kc[i] = (dtx * (rx / rl) + dtz * (rz / rl)) / ds[i]

    lo = np.array(lo_env, dtype=np.float64)
    hi = np.array(hi_env, dtype=np.float64)
    tgt = (
        np.array(target_center, dtype=np.float64)
        if target_center is not None else np.zeros(n, dtype=np.float64)
    )
    if init_lat is not None and len(init_lat) == n:
        a = np.clip(np.array(init_lat, dtype=np.float64), lo, hi)
    else:
        a = 0.5 * (lo + hi)
    inv_ds2 = 1.0 / (ds * ds)
    c_self = kc * kc - 2.0 * inv_ds2
    c_nbr = inv_ds2

    omega = 1.15
    for _ in range(iters):
        for i in range(n):
            if hi[i] - lo[i] < 1e-4:
                a[i] = lo[i]
                continue
            grad = w_center * (a[i] - tgt[i])
            diag = w_center
            km = (i - 1) % n
            if closed or (1 <= km <= n - 2):
                rk = kc[km] + c_self[km] * a[km] + c_nbr[km] * (a[(km - 1) % n] + a[i])
                ck = c_nbr[km]
                grad += ck * rk
                diag += ck * ck
            if closed or (1 <= i <= n - 2):
                rk = kc[i] + c_self[i] * a[i] + c_nbr[i] * (a[(i - 1) % n] + a[(i + 1) % n])
                ck = c_self[i]
                grad += ck * rk
                diag += ck * ck
            kp = (i + 1) % n
            if closed or (1 <= kp <= n - 2):
                rk = kc[kp] + c_self[kp] * a[kp] + c_nbr[kp] * (a[i] + a[(kp + 1) % n])
                ck = c_nbr[kp]
                grad += ck * rk
                diag += ck * ck
            if closed or i > 0:
                ws = w_smooth * inv_ds2[i]
                grad += ws * (a[i] - a[(i - 1) % n])
                diag += ws
            if closed or i < n - 1:
                ws = w_smooth * inv_ds2[i]
                grad += ws * (a[i] - a[(i + 1) % n])
                diag += ws
            new_a = a[i] - omega * (grad / max(diag, 1e-9))
            if new_a < lo[i]:
                new_a = lo[i]
            elif new_a > hi[i]:
                new_a = hi[i]
            a[i] = new_a
    return a.tolist()


def analyze_track_narrowness(guide_pts, road_probe, all_road_probe=None,
                             wall_probe=None):
    """Measure track width and tightest corner angle at nominal 4.5 m spacing.

    Used by ``aiw_narrow_mode=auto`` to identify narrow or tight-hairpin tracks
    (e.g. indoor kart circuits, narrow mountain rally stages) without touching
    standard wide circuits.
    """
    pts = [(p[0], p[1], p[2]) for p in guide_pts]
    if len(pts) < 3:
        return {
            "is_narrow": False,
            "med_width": 12.0,
            "max_turn_deg": 0.0,
            "spacing": SPACING,
            "total_len": 0.0,
        }
    gap_se = math.hypot(pts[-1][0] - pts[0][0], pts[-1][2] - pts[0][2])
    closed = gap_se <= OPEN_STAGE_GAP
    sampled, total_len = resample_polyline(pts, spacing=SPACING, closed=closed)
    n = len(sampled)

    fallback_probe = (
        all_road_probe if (all_road_probe is not None and all_road_probe is not road_probe)
        else None
    )
    stride = max(1, n // 240)
    widths = []
    for i in range(0, n, stride):
        p = sampled[i]
        p0 = sampled[(i - 1) % n] if closed else sampled[max(0, i - 1)]
        p2 = sampled[(i + 1) % n] if closed else sampled[min(n - 1, i + 1)]
        rx, rz = rf2_right_xz(p2[0] - p0[0], p2[2] - p0[2])
        y0 = road_probe.nearest(p[0], p[1], p[2], max_dy=2.5)
        if y0 is None and fallback_probe is not None:
            y0 = fallback_probe.nearest(p[0], p[1], p[2], max_dy=2.5)
        if y0 is None:
            y0 = p[1]
        dR = probe_road_edge(road_probe, p[0], y0, p[2], rx, rz, wall_probe=wall_probe)
        dL = probe_road_edge(road_probe, p[0], y0, p[2], -rx, -rz, wall_probe=wall_probe)
        if fallback_probe is not None:
            if dR < 2.2:
                aR = probe_road_edge(fallback_probe, p[0], y0, p[2], rx, rz, wall_probe=wall_probe)
                if aR > dR + 0.5:
                    dR = aR
            if dL < 2.2:
                aL = probe_road_edge(fallback_probe, p[0], y0, p[2], -rx, -rz, wall_probe=wall_probe)
                if aL > dL + 0.5:
                    dL = aL
        if dL + dR >= 0.5:
            widths.append(dL + dR)
    med_width = float(np.median(widths)) if widths else 12.0

    min_r = 999.0
    max_turn_deg = 0.0
    i_start = 0 if closed else (2 if n > 12 else 1)
    i_end = n if closed else (n - 3 if n > 12 else n - 1)
    for i in range(i_start, i_end):
        p0 = sampled[(i - 1) % n]
        p1 = sampled[i]
        p2 = sampled[(i + 1) % n]
        v1x, v1z = p1[0] - p0[0], p1[2] - p0[2]
        v2x, v2z = p2[0] - p1[0], p2[2] - p1[2]
        l1 = math.hypot(v1x, v1z)
        l2 = math.hypot(v2x, v2z)
        if l1 > 0.2 and l2 > 0.2:
            cos_a = max(-1.0, min(1.0, (v1x * v2x + v1z * v2z) / (l1 * l2)))
            ang = math.degrees(math.acos(cos_a))
            # Ignore isolated >100 deg bounce/reversal spikes
            if ang > 100.0:
                continue
            if ang > max_turn_deg:
                max_turn_deg = ang
            sin_half = math.sin(math.radians(min(150.0, ang)) * 0.5)
            if sin_half > 1e-3:
                r_i = (0.5 * (l1 + l2)) / (2.0 * sin_half)
                if r_i < min_r:
                    min_r = r_i

    is_narrow = (
        (med_width < NARROW_WIDTH_THRESHOLD)
        or (med_width < 10.5 and max_turn_deg >= TIGHT_TURN_DEG_THRESHOLD)
    )

    sp = min_r * math.radians(NARROW_TARGET_TURN_DEG)
    sp = max(NARROW_MIN_SPACING, min(NARROW_MAX_SPACING, sp))
    if total_len > 0.0:
        sp = max(sp, total_len / float(NARROW_MAX_WPS))
    sp = round(min(SPACING, sp), 2)

    return {
        "is_narrow": is_narrow,
        "med_width": med_width,
        "max_turn_deg": max_turn_deg,
        "spacing": sp,
        "total_len": total_len,
    }


def compute_narrow_test_speeds(drive_pts, closed=True, a_lat=11.0,
                               a_brake=6.0, a_accel=4.0, v_min=5.5, v_max=25.0,
                               coll_l=None, coll_r=None, road_l=None, road_r=None,
                               dry_lat=None):
    """Curvature-based ``wp_test_speed`` profile (m/s) for narrow tracks."""
    n = len(drive_pts)
    if n < 3:
        return [v_max] * n
    speeds = [v_max] * n
    seg = [
        math.hypot(drive_pts[(i + 1) % n][0] - drive_pts[i][0],
                   drive_pts[(i + 1) % n][2] - drive_pts[i][2])
        for i in range(n)
    ]
    for i in range(n):
        if not closed and (i == 0 or i == n - 1):
            continue
        p0 = drive_pts[(i - 1) % n]
        p1 = drive_pts[i]
        p2 = drive_pts[(i + 1) % n]
        v1x, v1z = p1[0] - p0[0], p1[2] - p0[2]
        v2x, v2z = p2[0] - p1[0], p2[2] - p1[2]
        l1 = math.hypot(v1x, v1z)
        l2 = math.hypot(v2x, v2z)
        l3 = math.hypot(p2[0] - p0[0], p2[2] - p0[2])
        cross = abs(v1x * v2z - v1z * v2x)
        R = min(999.0, (l1 * l2 * l3) / (2.0 * cross)) if cross > 1e-4 else 999.0
        v_corner = math.sqrt(a_lat * R)
        # Extra braking margin on ultra-tight zero-runoff hairpins (R < 22 m)
        if R < 22.0 and coll_l is not None and coll_r is not None:
            dl = dry_lat[i] if dry_lat is not None else 0.0
            clr = min(coll_l[i] + dl, coll_r[i] - dl)
            if road_l is not None and road_r is not None:
                runoff = min(coll_l[i] - road_l[i], coll_r[i] - road_r[i])
            else:
                runoff = max(0.0, clr - 2.5)
            if clr < 4.5 and (runoff < 1.2 or clr < 3.6):
                hf = max(0.0, min(1.0, (22.0 - R) / 15.0))
                v_corner *= (1.0 - 0.22 * hf)
        speeds[i] = max(v_min, min(v_max, v_corner))
    passes = 2 if closed else 1
    for _ in range(passes):
        for i in range(n - 2, -1, -1):
            vmax_in = math.sqrt(speeds[i + 1] ** 2 + 2.0 * a_brake * seg[i])
            if speeds[i] > vmax_in:
                speeds[i] = vmax_in
        if closed:
            vmax_in = math.sqrt(speeds[0] ** 2 + 2.0 * a_brake * seg[n - 1])
            if speeds[n - 1] > vmax_in:
                speeds[n - 1] = vmax_in
    for _ in range(passes):
        for i in range(1, n):
            vmax_out = math.sqrt(speeds[i - 1] ** 2 + 2.0 * a_accel * seg[i - 1])
            if speeds[i] > vmax_out:
                speeds[i] = vmax_out
        if closed:
            vmax_out = math.sqrt(speeds[n - 1] ** 2 + 2.0 * a_accel * seg[n - 1])
            if speeds[0] > vmax_out:
                speeds[0] = vmax_out
    return speeds


def build_track_waypoints(guide_pts, road_probe, solid_probe, wall_probe,
                          spacing=SPACING, all_road_probe=None, narrow=False,
                          ac_fast_data=None, tail_pts=None,
                          barrier_offset=120.0, stop_margin=14.0,
                          end_barrier_out=None, ac_finish_pos=None,
                          show_finish_line=False, force_open=False):
    """Build smooth road-centered rF2 waypoints, side-road-safe corridors, and racing line."""
    pts = [(p[0], p[1], p[2]) for p in guide_pts]
    gap_se = math.hypot(pts[-1][0] - pts[0][0], pts[-1][2] - pts[0][2])
    is_open = bool(force_open) or (gap_se > OPEN_STAGE_GAP)
    closed = not is_open
    fallback_probe = (
        all_road_probe if (all_road_probe is not None and all_road_probe is not road_probe)
        else None
    )

    def _nearest_any_road(x, y, z, max_dy=2.5):
        h = road_probe.nearest(x, y, z, max_dy=max_dy)
        if h is None and fallback_probe is not None:
            h = fallback_probe.nearest(x, y, z, max_dy=max_dy)
        return h

    def _measure_road_edges(px, py, pz, rx, rz):
        dR = probe_road_edge(road_probe, px, py, pz, rx, rz, wall_probe=wall_probe)
        dL = probe_road_edge(road_probe, px, py, pz, -rx, -rz, wall_probe=wall_probe)
        # If either side of the main road briefly switches to a non-paved
        # IS_VALID_TRACK surface (e.g. Battenbergring's 1DUST-quarry covering
        # one lane), fall back to all valid road surfaces on that side;
        # suppress_side_road_spikes still caps any junction/layby blowout.
        if fallback_probe is not None:
            if dR < 2.2:
                aR = probe_road_edge(fallback_probe, px, py, pz, rx, rz, wall_probe=wall_probe)
                if aR > dR + 0.5:
                    dR = aR
            if dL < 2.2:
                aL = probe_road_edge(fallback_probe, px, py, pz, -rx, -rz, wall_probe=wall_probe)
                if aL > dL + 0.5:
                    dL = aL
        return dL, dR

    # Validate AC fast_lane.ai racing line & optional sideLeft/sideRight borders
    ac_pts = None
    ac_sL = ac_sR = None
    if not narrow and ac_fast_data and ac_fast_data.get("pts") and len(ac_fast_data["pts"]) >= 8:
        ac_pts = [(p[0], p[1], p[2]) for p in ac_fast_data["pts"]]
        if closed:
            ac_sL, ac_sR = validate_ac_borders(
                ac_fast_data.get("side_l"), ac_fast_data.get("side_r"), closed=True
            )
    use_ac_borders = (closed and not narrow and ac_pts is not None
                      and ac_sL is not None and ac_sR is not None)

    finish_len = 0.0
    for i in range(len(pts) - 1):
        finish_len += math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][2] - pts[i][2])

    target_runoff = float(barrier_offset) + 5.0
    actual_runoff = 0.0
    if is_open and len(pts) >= 4:
        cur = pts[-1]
        if tail_pts:
            for tp in tail_pts:
                step_d = math.hypot(tp[0] - cur[0], tp[2] - cur[2])
                if step_d < 0.5:
                    continue
                ny = road_probe.nearest(tp[0], tp[1], tp[2], max_dy=2.5)
                if ny is None and fallback_probe is not None:
                    ny = fallback_probe.nearest(tp[0], tp[1], tp[2], max_dy=2.5)
                if ny is None:
                    break
                cur = (tp[0], ny, tp[2])
                pts.append(cur)
                actual_runoff += step_d
                if actual_runoff >= target_runoff:
                    break
        if actual_runoff < target_runoff:
            prev = pts[-4] if len(pts) >= 4 else pts[0]
            fx, fz = cur[0] - prev[0], cur[2] - prev[2]
            fl = math.hypot(fx, fz) or 1.0
            fx, fz = fx / fl, fz / fl
            steps_left = int(math.ceil((target_runoff - actual_runoff) / 3.0))
            for _ in range(max(0, steps_left)):
                nx, nz = cur[0] + fx * 3.0, cur[2] + fz * 3.0
                ny = road_probe.nearest(nx, cur[1], nz, max_dy=1.5)
                if ny is None:
                    break
                rx, rz = rf2_right_xz(fx, fz)
                dR = probe_road_edge(road_probe, nx, ny, nz, rx, rz, wall_probe=wall_probe)
                dL = probe_road_edge(road_probe, nx, ny, nz, -rx, -rz, wall_probe=wall_probe)
                if dL + dR < 2.4:
                    break
                shift = 0.5 * (dR - dL)
                nx += rx * shift
                nz += rz * shift
                ny = road_probe.nearest(nx, ny, nz, max_dy=1.0) or ny
                nfx, nfz = nx - cur[0], nz - cur[2]
                nfl = math.hypot(nfx, nfz) or 1.0
                fx, fz = nfx / nfl, nfz / nfl
                cur = (nx, ny, nz)
                pts.append(cur)
                actual_runoff += nfl
                if actual_runoff >= target_runoff:
                    break

    if use_ac_borders:
        # Derive centerline directly from AC fast_lane.ai + validated sideLeft/sideRight
        # so widening pit-entry aprons and curb seams never pull wp_pos into S-bends.
        f_res, _ = resample_polyline(ac_pts, spacing=spacing, closed=True)
        nf = len(f_res)
        f_perps = []
        for i in range(nf):
            p0 = f_res[(i - 1) % nf]
            p2 = f_res[(i + 1) % nf]
            rx, rz = rf2_right_xz(p2[0] - p0[0], p2[2] - p0[2])
            f_perps.append((rx, 0.0, rz))
        _, res_sL, res_sR = _project_polyline_to_center(
            f_res, f_perps, ac_pts, ac_sL, ac_sR, closed=True,
        )
        raw_center = []
        for i in range(nf):
            px, py, pz = f_res[i]
            rx, _, rz = f_perps[i]
            y0 = _nearest_any_road(px, py, pz, max_dy=2.5)
            if y0 is None:
                y0 = py
            # Cap huge asymmetric outside aprons when placing centerline so wp_pos
            # never pinches inside a hairpin evolute. Full widths are kept in wp_width.
            shift = 0.5 * (min(res_sR[i], 10.0) - min(res_sL[i], 10.0))
            shift = max(-4.5, min(4.5, shift))
            cx, cz = px + rx * shift, pz + rz * shift
            cy = _nearest_any_road(cx, y0, cz, max_dy=2.0)
            if cy is not None and not _wall_crosses_move(
                    wall_probe, px, y0, pz, cx, cz, min_clear=0.25):
                raw_center.append((cx, cy, cz))
            else:
                raw_center.append((px, y0, pz))
        center = _taubin_smooth_xz(
            raw_center, road_probe, closed=True, passes=5, lam=0.45, mu=-0.47,
            wall_probe=wall_probe, fallback_probe=fallback_probe,
        )
        center, stage_len = resample_polyline(center, spacing=spacing, closed=True)
        m = len(center)
        center = [
            (x, _nearest_any_road(x, y, z, max_dy=2.0) or y, z)
            for x, y, z in center
        ]
    else:
        center, _ = resample_polyline(pts, spacing=spacing, closed=closed)

        # 2 passes of side-road-resistant centerline projection + zero-shrinkage Taubin smoothing
        med_half = (
            max(8, min(20, max(1, len(center) // 6)))
            if narrow else SIDE_ROAD_MEDIAN_HALF
        )
        for pass_i in range(2):
            n = len(center)
            raw_dL, raw_dR, raw_y = [], [], []
            for i in range(n):
                p = center[i]
                p0 = center[(i - 1) % n] if closed else center[max(0, i - 1)]
                p2 = center[(i + 1) % n] if closed else center[min(n - 1, i + 1)]
                rx, rz = rf2_right_xz(p2[0] - p0[0], p2[2] - p0[2])
                y0 = _nearest_any_road(p[0], p[1], p[2], max_dy=2.5)
                if y0 is None:
                    y0 = p[1]
                raw_y.append(y0)
                dL_i, dR_i = _measure_road_edges(p[0], y0, p[2], rx, rz)
                raw_dR.append(dR_i)
                raw_dL.append(dL_i)
            med_dL = _rolling_median(raw_dL, med_half, closed=closed)
            med_dR = _rolling_median(raw_dR, med_half, closed=closed)
            shifts = []
            for i in range(n):
                if raw_dL[i] + raw_dR[i] > 0.4:
                    eff_L = min(raw_dL[i], med_dL[i] + 0.6)
                    eff_R = min(raw_dR[i], med_dR[i] + 0.6)
                    shifts.append(0.5 * (eff_R - eff_L))
                else:
                    shifts.append(0.0)
            if n >= 8:
                # Suppress isolated 1-point pole/tree wall notches and rate-limit
                # lateral centering shifts so roadside objects or pit widenings
                # can never yank the centerline into artificial zigzags.
                s_med = _rolling_median(shifts, 2, closed=closed)
                s_arr = np.asarray(s_med, dtype=np.float64)
                for _ in range(3):
                    if closed:
                        s_arr = 0.25 * np.roll(s_arr, 1) + 0.50 * s_arr + 0.25 * np.roll(s_arr, -1)
                    else:
                        nxt_s = s_arr.copy()
                        nxt_s[1:-1] = 0.25 * s_arr[:-2] + 0.50 * s_arr[1:-1] + 0.25 * s_arr[2:]
                        s_arr = nxt_s
                max_step = min(0.18, max(0.06, 0.04 * spacing))
                for i in range(1, n):
                    s_arr[i] = max(s_arr[i - 1] - max_step, min(s_arr[i - 1] + max_step, s_arr[i]))
                for i in range(n - 2, -1, -1):
                    s_arr[i] = max(s_arr[i + 1] - max_step, min(s_arr[i + 1] + max_step, s_arr[i]))
                shifts = s_arr.tolist()
            centered = []
            for i in range(n):
                p = center[i]
                p0 = center[(i - 1) % n] if closed else center[max(0, i - 1)]
                p2 = center[(i + 1) % n] if closed else center[min(n - 1, i + 1)]
                rx, rz = rf2_right_xz(p2[0] - p0[0], p2[2] - p0[2])
                if raw_dL[i] + raw_dR[i] > 0.4:
                    cx, cz = p[0] + rx * shifts[i], p[2] + rz * shifts[i]
                    cy = road_probe.nearest(cx, raw_y[i], cz, max_dy=1.5)
                    if cy is not None and not _wall_crosses_move(
                            wall_probe, p[0], raw_y[i], p[2], cx, cz, min_clear=0.25):
                        centered.append((cx, cy, cz))
                        continue
                centered.append((p[0], raw_y[i], p[2]))
            if narrow:
                center = _taubin_smooth_xz(centered, road_probe, closed=closed,
                                           passes=(4 if pass_i == 0 else 2),
                                           lam=0.40, mu=-0.41, wall_probe=wall_probe)
            else:
                center = _taubin_smooth_xz(centered, road_probe, closed=closed,
                                           passes=(6 if pass_i == 0 else 3),
                                           wall_probe=wall_probe,
                                           fallback_probe=fallback_probe)

        center, stage_len = resample_polyline(center, spacing=spacing, closed=closed)
        m = len(center)
        center = [(x, _nearest_any_road(x, y, z, max_dy=2.0) or y, z) for x, y, z in center]

        if narrow:
            # Final gentle median-clamped re-centering pass so tight hairpins stay
            # centered between walls without any single-waypoint junction spikes.
            rec_eL, rec_eR, rec_r = [], [], []
            for i in range(m):
                p = center[i]
                p0 = center[(i - 1) % m] if closed else center[max(0, i - 1)]
                p2 = center[(i + 1) % m] if closed else center[min(m - 1, i + 1)]
                rx, rz = rf2_right_xz(p2[0] - p0[0], p2[2] - p0[2])
                dL_i, dR_i = _measure_road_edges(p[0], p[1], p[2], rx, rz)
                cR_i = probe_collision_edge(road_probe, solid_probe, wall_probe,
                                            p[0], p[1], p[2], rx, rz, dR_i)
                cL_i = probe_collision_edge(road_probe, solid_probe, wall_probe,
                                            p[0], p[1], p[2], -rx, -rz, dL_i)
                rec_eL.append(min(dL_i, cL_i))
                rec_eR.append(min(dR_i, cR_i))
                rec_r.append((rx, rz))
            med_eL = _rolling_median(rec_eL, med_half, closed=closed)
            med_eR = _rolling_median(rec_eR, med_half, closed=closed)
            rec_shifts = []
            for i in range(m):
                eL = min(rec_eL[i], med_eL[i] + 0.5)
                eR = min(rec_eR[i], med_eR[i] + 0.5)
                if eL + eR > 0.5 and abs(eR - eL) > 0.20:
                    rec_shifts.append(max(-0.4, min(0.4, 0.25 * (eR - eL))))
                else:
                    rec_shifts.append(0.0)
            if m >= 8:
                rs = np.asarray(_rolling_median(rec_shifts, 2, closed=closed), dtype=np.float64)
                for _ in range(2):
                    if closed:
                        rs = 0.25 * np.roll(rs, 1) + 0.50 * rs + 0.25 * np.roll(rs, -1)
                    else:
                        nxt_rs = rs.copy()
                        nxt_rs[1:-1] = 0.25 * rs[:-2] + 0.50 * rs[1:-1] + 0.25 * rs[2:]
                        rs = nxt_rs
                rmax = min(0.10, max(0.04, 0.03 * spacing))
                for i in range(1, m):
                    rs[i] = max(rs[i - 1] - rmax, min(rs[i - 1] + rmax, rs[i]))
                for i in range(m - 2, -1, -1):
                    rs[i] = max(rs[i + 1] - rmax, min(rs[i + 1] + rmax, rs[i]))
                rec_shifts = rs.tolist()
            recentered = []
            for i in range(m):
                p = center[i]
                shift = rec_shifts[i]
                if abs(shift) > 1e-4:
                    rx, rz = rec_r[i]
                    cx, cz = p[0] + rx * shift, p[2] + rz * shift
                    cy = road_probe.nearest(cx, p[1], cz, max_dy=1.2)
                    if cy is not None and not _wall_crosses_move(
                            wall_probe, p[0], p[1], p[2], cx, cz, min_clear=0.25):
                        recentered.append((cx, cy, cz))
                        continue
                recentered.append(p)
            center = _taubin_smooth_xz(recentered, road_probe, closed=closed,
                                       passes=2, lam=0.35, mu=-0.36,
                                       wall_probe=wall_probe)
            center, stage_len = resample_polyline(center, spacing=spacing, closed=closed)
            m = len(center)
            center = [(x, _nearest_any_road(x, y, z, max_dy=2.0) or y, z) for x, y, z in center]

    # Precompute horizontal right perps so AC fast_lane can be projected onto center
    horiz_perps = []
    for i in range(m):
        p0 = center[(i - 1) % m] if closed else center[max(0, i - 1)]
        p2 = center[(i + 1) % m] if closed else center[min(m - 1, i + 1)]
        rx, rz = rf2_right_xz(p2[0] - p0[0], p2[2] - p0[2])
        horiz_perps.append((rx, 0.0, rz))

    ac_dry_proj = ac_proj_sL = ac_proj_sR = None
    if ac_pts is not None:
        ac_dry_proj, ac_proj_sL, ac_proj_sR = _project_polyline_to_center(
            center, horiz_perps, ac_pts,
            ac_sL if use_ac_borders else None,
            ac_sR if use_ac_borders else None,
            closed=closed,
        )

    # Measure exact rF2 RIGHT wp_perp (with camber), wp_normal, road edges, and collision edges
    coll_max = 22.0 if narrow else COLLISION_PROBE_MAX
    perps, normals, road_l, road_r, coll_l, coll_r = [], [], [], [], [], []
    wall_l_arr, wall_r_arr = [], []
    for i in range(m):
        p = center[i]
        p0 = center[(i - 1) % m] if closed else center[max(0, i - 1)]
        p2 = center[(i + 1) % m] if closed else center[min(m - 1, i + 1)]
        fx, fy, fz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
        fl3 = math.sqrt(fx * fx + fy * fy + fz * fz) or 1.0
        fxn, fyn, fzn = fx / fl3, fy / fl3, fz / fl3
        rx, _, rz = horiz_perps[i]
        wL = wall_probe.raycast(p[0], p[1], p[2], -rx, -rz, max_dist=coll_max) if wall_probe is not None else coll_max
        wR = wall_probe.raycast(p[0], p[1], p[2], rx, rz, max_dist=coll_max) if wall_probe is not None else coll_max
        if use_ac_borders:
            dL = max(0.5, ac_proj_sL[i] - ac_dry_proj[i])
            dR = max(0.5, ac_proj_sR[i] + ac_dry_proj[i])
            if wall_probe is not None:
                dL = min(dL, max(0.5, wL - 0.15))
                dR = min(dR, max(0.5, wR - 0.15))
        else:
            dL, dR = _measure_road_edges(p[0], p[1], p[2], rx, rz)
        cR = probe_collision_edge(road_probe, solid_probe, wall_probe,
                                  p[0], p[1], p[2], rx, rz, dR, max_dist=coll_max,
                                  allow_kerb=use_ac_borders)
        cL = probe_collision_edge(road_probe, solid_probe, wall_probe,
                                  p[0], p[1], p[2], -rx, -rz, dL, max_dist=coll_max,
                                  allow_kerb=use_ac_borders)
        if dL + dR < 0.5:
            dL = dR = 4.0
            cL = cR = max(4.0, cL, cR)
        else:
            if not use_ac_borders:
                dR = max(0.5, min(dR, cR))
                dL = max(0.5, min(dL, cL))
            cR = max(dR, cR)
            cL = max(dL, cL)
        cd = min(1.5, 0.7 * min(dL, dR))
        hR = _nearest_any_road(p[0] + rx * cd, p[1], p[2] + rz * cd, max_dy=1.0)
        hL = _nearest_any_road(p[0] - rx * cd, p[1], p[2] - rz * cd, max_dy=1.0)
        ry = (max(-0.20, min(0.20, (hR - hL) / (2.0 * cd)))
              if (hR is not None and hL is not None and cd > 0.3) else 0.0)
        pl = math.sqrt(rx * rx + ry * ry + rz * rz) or 1.0
        prx, pry, prz = rx / pl, ry / pl, rz / pl
        # Surface normal: F x R (verified against banked Joesville_Speedway.AIW)
        nx_ = fyn * prz - fzn * pry
        ny_ = fzn * prx - fxn * prz
        nz_ = fxn * pry - fyn * prx
        if ny_ < 0.0:
            nx_, ny_, nz_ = -nx_, -ny_, -nz_
        nl = math.sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_) or 1.0
        perps.append((prx, pry, prz))
        normals.append((nx_ / nl, ny_ / nl, nz_ / nl))
        road_l.append(dL)
        road_r.append(dR)
        coll_l.append(cL)
        coll_r.append(cR)
        wall_l_arr.append(wL)
        wall_r_arr.append(wR)

    # Suppress side-road/driveway widening spikes in BOTH road and collision corridors
    sp_med_half = (
        max(8, min(20, max(1, m // 6)))
        if narrow else SIDE_ROAD_MEDIAN_HALF
    )
    if use_ac_borders:
        road_l = suppress_side_road_spikes(
            road_l, max_above_median=3.5, half_w=sp_med_half, closed=closed, max_rate=0.75
        )
        road_r = suppress_side_road_spikes(
            road_r, max_above_median=3.5, half_w=sp_med_half, closed=closed, max_rate=0.75
        )
        coll_l = [max(r, c) for r, c in zip(
            road_l, suppress_side_road_spikes(
                coll_l, max_above_median=3.5, half_w=sp_med_half, closed=closed, max_rate=0.95
            )
        )]
        coll_r = [max(r, c) for r, c in zip(
            road_r, suppress_side_road_spikes(
                coll_r, max_above_median=3.5, half_w=sp_med_half, closed=closed, max_rate=0.95
            )
        )]
    else:
        rate_road = max(0.20, 0.45 * (spacing / SPACING)) if narrow else 0.45
        rate_coll = max(0.30, 0.75 * (spacing / SPACING)) if narrow else 0.75
        road_l = suppress_side_road_spikes(
            road_l, max_above_median=1.0, half_w=sp_med_half, closed=closed, max_rate=rate_road
        )
        road_r = suppress_side_road_spikes(
            road_r, max_above_median=1.0, half_w=sp_med_half, closed=closed, max_rate=rate_road
        )
        coll_l = [max(r, c) for r, c in zip(
            road_l, suppress_side_road_spikes(
                coll_l, max_above_median=2.0, half_w=sp_med_half, closed=closed, max_rate=rate_coll
            )
        )]
        coll_r = [max(r, c) for r, c in zip(
            road_r, suppress_side_road_spikes(
                coll_r, max_above_median=2.0, half_w=sp_med_half, closed=closed, max_rate=rate_coll
            )
        )]
    far_pad = 4.5 if not narrow else 4.0
    far_l = [min(c, r + far_pad) for r, c in zip(road_l, coll_l)]
    far_r = [min(c, r + far_pad) for r, c in zip(road_r, coll_r)]

    # Safe driving-line envelope and racing line
    def _edge_margin(runoff, open_margin):
        if runoff <= 0.6:
            return EDGE_MARGIN_HAZARD
        if runoff >= 1.8:
            return open_margin
        t_m = (runoff - 0.6) / 1.2
        return EDGE_MARGIN_HAZARD * (1.0 - t_m) + open_margin * t_m

    open_m = EDGE_MARGIN_AC_OPEN if (ac_dry_proj is not None and not narrow) else EDGE_MARGIN_OPEN
    lo_env, hi_env, mid_targets = [], [], []
    for i in range(m):
        if narrow:
            mL = EDGE_MARGIN_HAZARD if (coll_l[i] - road_l[i]) < 0.8 else EDGE_MARGIN_OPEN
            mR = EDGE_MARGIN_HAZARD if (coll_r[i] - road_r[i]) < 0.8 else EDGE_MARGIN_OPEN
            w_tot = road_l[i] + road_r[i]
            mL = max(mL, w_tot * NARROW_EDGE_FRAC)
            mR = max(mR, w_tot * NARROW_EDGE_FRAC)
        else:
            if use_ac_borders and wall_probe is not None:
                haz_l = wall_l_arr[i] - road_l[i]
                haz_r = wall_r_arr[i] - road_r[i]
            else:
                haz_l = coll_l[i] - road_l[i]
                haz_r = coll_r[i] - road_r[i]
            mL = _edge_margin(haz_l, open_m)
            mR = _edge_margin(haz_r, open_m)
        lo = -(road_l[i] - mL)
        hi = +(road_r[i] - mR)
        mid = 0.5 * (road_r[i] - road_l[i])
        if lo > hi:
            lo = hi = mid
        lo_env.append(lo)
        hi_env.append(hi)
        mid_targets.append(mid)

    if narrow:
        dry_lat = solve_min_curvature_path(
            center, perps, lo_env, hi_env, closed=closed,
            w_center=0.05, w_smooth=0.05, target_center=mid_targets,
        )
    elif ac_dry_proj is not None:
        # Preserve AC's authored racing line clamped cleanly inside the safe envelope
        clamped = []
        was_clamped = [False] * m
        for i in range(m):
            v = ac_dry_proj[i]
            if v < lo_env[i]:
                clamped.append(lo_env[i])
                was_clamped[i] = True
            elif v > hi_env[i]:
                clamped.append(hi_env[i])
                was_clamped[i] = True
            else:
                clamped.append(v)
        if any(was_clamped):
            touch = [False] * m
            for i in range(m):
                if was_clamped[i]:
                    for dk in (-2, -1, 0, 1, 2):
                        j = (i + dk) % m if closed else max(0, min(m - 1, i + dk))
                        touch[j] = True
            for _ in range(2):
                nxt_d = list(clamped)
                for i in range(m):
                    if not touch[i] or (not closed and (i == 0 or i == m - 1)):
                        continue
                    im = (i - 1) % m
                    ip = (i + 1) % m
                    val = 0.25 * clamped[im] + 0.50 * clamped[i] + 0.25 * clamped[ip]
                    nxt_d[i] = max(lo_env[i], min(hi_env[i], val))
                clamped = nxt_d
        dry_lat = clamped
    else:
        dry_lat = solve_min_curvature_path(center, perps, lo_env, hi_env, closed=closed)

    drive_pts = [(center[i][0] + perps[i][0] * dry_lat[i],
                  center[i][1],
                  center[i][2] + perps[i][2] * dry_lat[i]) for i in range(m)]
    test_speeds = (
        compute_narrow_test_speeds(
            drive_pts, closed=closed,
            coll_l=coll_l, coll_r=coll_r, road_l=road_l, road_r=road_r, dry_lat=dry_lat,
        )
        if narrow else [25.0] * m
    )
    ev_mult = [1.0] * m

    # On open stages, record the finish-line pose and +120 m end-barrier pose
    # on the real road, trim road waypoints to stop cleanly before the barrier,
    # and apply a gradual post-finish deceleration ramp so AI brakes smoothly.
    road_end_idx = m
    if is_open and m >= 4:
        cum_c = [0.0]
        for i in range(1, m):
            cum_c.append(cum_c[-1] + math.hypot(
                center[i][0] - center[i - 1][0],
                center[i][2] - center[i - 1][2],
            ))
        s_finish = min(cum_c[-1], finish_len)
        if ac_finish_pos is not None:
            afi = min(
                range(m),
                key=lambda k: (center[k][0] - ac_finish_pos[0]) ** 2
                + (center[k][2] - ac_finish_pos[2]) ** 2,
            )
            af_err = math.hypot(
                center[afi][0] - ac_finish_pos[0],
                center[afi][2] - ac_finish_pos[2],
            )
            if af_err <= 25.0 and 0.45 * finish_len <= cum_c[afi] <= cum_c[-1] - 10.0:
                s_finish = cum_c[afi]
        elif (cum_c[-1] - s_finish) < 40.0 and s_finish > 400.0:
            s_finish = max(200.0, cum_c[-1] - min(100.0, 0.15 * cum_c[-1]))

        s_barrier = min(cum_c[-1], s_finish + float(barrier_offset))

        def _sample_road_pose(target_s):
            idx = 0
            while idx < m - 2 and cum_c[idx + 1] < target_s:
                idx += 1
            seg = cum_c[idx + 1] - cum_c[idx]
            t = max(0.0, min(1.0, (target_s - cum_c[idx]) / seg)) if seg > 1e-6 else 0.0
            px = center[idx][0] + (center[idx + 1][0] - center[idx][0]) * t
            py = center[idx][1] + (center[idx + 1][1] - center[idx][1]) * t
            pz = center[idx][2] + (center[idx + 1][2] - center[idx][2]) * t
            py = road_probe.nearest(px, py, pz, max_dy=1.5) or py
            pfx = center[idx + 1][0] - center[idx][0]
            pfz = center[idx + 1][2] - center[idx][2]
            pfl = math.hypot(pfx, pfz) or 1.0
            pfx, pfz = pfx / pfl, pfz / pfl
            prx, prz = rf2_right_xz(pfx, pfz)
            rL = float(road_l[idx])
            rR = float(road_r[idx])
            yL = road_probe.nearest(px - prx * rL, py, pz - prz * rL, max_dy=1.5)
            yR = road_probe.nearest(px + prx * rR, py, pz + prz * rR, max_dy=1.5)
            wp_i = idx if t < 0.5 else min(m - 1, idx + 1)
            return (px, py, pz), (pfx, pfz), (prx, prz), rL, rR, (py if yL is None else yL), (py if yR is None else yR), wp_i

        (bx, by, bz), (bfx, bfz), (brx, brz), b_rL, b_rR, _b_yL, _b_yR, _bi = _sample_road_pose(s_barrier)
        (fxp, fyp, fzp), (ffx, ffz), (frx, frz), f_rL, f_rR, f_yL, f_yR, f_wp_idx = _sample_road_pose(s_finish)

        s_stop = max(s_finish + 12.0, s_barrier - float(stop_margin))
        s_stop = min(s_stop, cum_c[-1])
        keep_end = m
        for i in range(m):
            if cum_c[i] > s_stop:
                keep_end = max(4, i)
                break
        keep_end = max(keep_end, min(m, f_wp_idx + 2))
        road_end_idx = keep_end

        if end_barrier_out is not None:
            end_barrier_out.clear()
            end_barrier_out.update({
                "is_open": True,
                "pos": [round(bx, 4), round(by, 4), round(bz, 4)],
                "fwd": [round(bfx, 6), round(bfz, 6)],
                "right": [round(brx, 6), round(brz, 6)],
                "road_l": round(float(b_rL), 3),
                "road_r": round(float(b_rR), 3),
                "s_finish": round(float(s_finish), 2),
                "s_barrier": round(float(s_barrier), 2),
                "finish_pos": [round(fxp, 4), round(fyp, 4), round(fzp, 4)],
                "finish_fwd": [round(ffx, 6), round(ffz, 6)],
                "finish_right": [round(frx, 6), round(frz, 6)],
                "finish_road_l": round(float(f_rL), 3),
                "finish_road_r": round(float(f_rR), 3),
                "finish_y_left": round(float(f_yL), 4),
                "finish_y_right": round(float(f_yR), 4),
                "finish_wp_idx": int(min(f_wp_idx, road_end_idx - 1)),
                "show_finish_line": bool(show_finish_line),
            })

        brake_start = s_finish
        brake_span = max(12.0, cum_c[road_end_idx - 1] - brake_start)
        crawl_tail = min(28.0, brake_span * 0.25) if brake_span >= 40.0 else 0.0
        ramp_span = max(12.0, brake_span - crawl_tail)
        for i in range(road_end_idx):
            if cum_c[i] > brake_start:
                ds = cum_c[i] - brake_start
                u = min(1.0, ds / ramp_span)
                ev_brake = max(0.010, (1.0 - u) ** 2)
                center_keep = max(0.0, 1.0 - 2.0 * u)
                ev_mult[i] = min(ev_mult[i], ev_brake)
                test_speeds[i] = min(test_speeds[i], max(1.0, 25.0 * ev_brake))
                dry_lat[i] *= center_keep

    wps = []
    wp_meta = []
    for i in range(road_end_idx):
        x, y, z = center[i]
        half = 0.5 * (road_l[i] + road_r[i])
        wps.append((x, y, z, half))
        wp_meta.append({
            "perp": perps[i],
            "normal": normals[i],
            "road_l": road_l[i],
            "road_r": road_r[i],
            "far_l": far_l[i],
            "far_r": far_r[i],
            "coll_l": coll_l[i],
            "coll_r": coll_r[i],
            "dry_lat": dry_lat[i],
            "ev_mult": ev_mult[i],
            "test_speed": test_speeds[i],
            "lo_env": lo_env[i],
            "hi_env": hi_env[i],
        })

    stage_len = 0.0
    for i in range(1, road_end_idx):
        stage_len += math.hypot(
            center[i][0] - center[i - 1][0],
            center[i][2] - center[i - 1][2],
        )

    # rF2 requires a closed circular WP_PTRS loop; append a clean return connector
    # starting straight ahead at crawl speed so AI never swerves off the road.
    total_len = stage_len
    if is_open and road_end_idx >= 2:
        p_end = center[road_end_idx - 1]
        p_prev = center[road_end_idx - 2]
        p_start = center[0]
        efx = p_end[0] - p_prev[0]
        efz = p_end[2] - p_prev[2]
        efl = math.hypot(efx, efz) or 1.0
        efx, efz = efx / efl, efz / efl
        erx, erz = rf2_right_xz(efx, efz)

        lead_pts = [
            (p_end[0] + efx * 10.0, p_end[1], p_end[2] + efz * 10.0),
            (p_end[0] + efx * 22.0, p_end[1], p_end[2] + efz * 22.0),
        ]
        prev_ret = p_end
        for lx, ly, lz in lead_pts:
            total_len += math.hypot(lx - prev_ret[0], lz - prev_ret[2])
            wps.append((lx, ly, lz, 4.0))
            wp_meta.append({
                "perp": (erx, 0.0, erz),
                "normal": (0.0, 1.0, 0.0),
                "road_l": 4.0, "road_r": 4.0,
                "far_l": 4.0, "far_r": 4.0,
                "coll_l": 4.0, "coll_r": 4.0,
                "dry_lat": 0.0, "lo_env": -2.0, "hi_env": 2.0,
                "ev_mult": 0.010, "test_speed": 1.0,
                "is_return": True,
            })
            prev_ret = (lx, ly, lz)

        ret_dist = math.hypot(p_start[0] - prev_ret[0], p_start[2] - prev_ret[2])
        ret_steps = max(4, int(round(ret_dist / 25.0)))
        rx_ret, rz_ret = rf2_right_xz(p_start[0] - prev_ret[0], p_start[2] - prev_ret[2])
        for k_i in range(1, ret_steps):
            t = k_i / float(ret_steps)
            x = prev_ret[0] + (p_start[0] - prev_ret[0]) * t
            y = prev_ret[1] + (p_start[1] - prev_ret[1]) * t
            z = prev_ret[2] + (p_start[2] - prev_ret[2]) * t
            wps.append((x, y, z, 4.0))
            wp_meta.append({
                "perp": (rx_ret, 0.0, rz_ret),
                "normal": (0.0, 1.0, 0.0),
                "road_l": 4.0, "road_r": 4.0,
                "far_l": 4.0, "far_r": 4.0,
                "coll_l": 4.0, "coll_r": 4.0,
                "dry_lat": 0.0, "lo_env": -2.0, "hi_env": 2.0,
                "ev_mult": 0.010, "test_speed": 1.0,
                "is_return": True,
            })
        total_len += ret_dist

    return wps, wp_meta, total_len, is_open


class RoadGrid:
    """One metre occupancy grid of the drivable surface, plus clearance.

    A radial fit around the road centroid puts more than half the path on grass
    for anything that is not roughly circular, and rF2 then reports missing
    sector polygons. Working from actual coverage avoids guessing at the shape.
    """

    def __init__(self, tris, cell=1.0, diagnostics=None, label="grid"):
        self.cell = cell
        self.diagnostics = diagnostics
        self.minx = self.minz = float("inf")
        self.maxx = self.maxz = float("-inf")
        for t, _ys in tris:
            for x, z in t:
                self.minx = min(self.minx, x)
                self.maxx = max(self.maxx, x)
                self.minz = min(self.minz, z)
                self.maxz = max(self.maxz, z)
        self.w = int((self.maxx - self.minx) / cell) + 2
        self.h = int((self.maxz - self.minz) / cell) + 2
        cells = self.w * self.h
        _memory_log(
            diagnostics, "grid allocation start",
            "label=%s bounds=%.2f..%.2f x %.2f..%.2f cell=%.2f "
            "dimensions=%d x %d cells=%d triangles=%d "
            "grid_bytes=%d ysum_bytes=%d ycnt_bytes=%d clearance_bytes=%d" %
            (label, self.minx, self.maxx, self.minz, self.maxz, cell,
             self.w, self.h, cells, len(tris), cells,
             cells * array("d").itemsize, cells * array("I").itemsize,
             cells * array("f").itemsize))
        stage = "occupancy grid"
        try:
            self.grid = bytearray(cells)
            stage = "height sum"
            self.ysum = array("d", [0.0]) * cells
            stage = "height count"
            self.ycnt = array("I", [0]) * cells
            stage = "triangle rasterization"
            for t, ys in tris:
                self._raster(t, ys)
        except MemoryError:
            _memory_log(diagnostics, "grid allocation failed",
                        "label=%s stage=%s dimensions=%d x %d cells=%d" %
                        (label, stage, self.w, self.h, cells))
            raise
        _memory_log(diagnostics, "grid rasterization complete",
                    "label=%s dimensions=%d x %d cells=%d" %
                    (label, self.w, self.h, cells))

    def _raster(self, t, ys):
        xs = [p[0] for p in t]
        zs = [p[1] for p in t]
        (x1, z1), (x2, z2), (x3, z3) = t
        den = (z2 - z3) * (x1 - x3) + (x3 - x2) * (z1 - z3)
        if abs(den) < 1e-9:
            return
        for gx in range(self.gx(min(xs)), self.gx(max(xs)) + 1):
            for gz in range(self.gz(min(zs)), self.gz(max(zs)) + 1):
                if not (0 <= gx < self.w and 0 <= gz < self.h):
                    continue
                px = self.minx + (gx + 0.5) * self.cell
                pz = self.minz + (gz + 0.5) * self.cell
                a = ((z2 - z3) * (px - x3) + (x3 - x2) * (pz - z3)) / den
                b = ((z3 - z1) * (px - x3) + (x1 - x3) * (pz - z3)) / den
                if a >= 0 and b >= 0 and a + b <= 1:
                    i = gz * self.w + gx
                    self.grid[i] = 1
                    self.ysum[i] += sum(ys) / 3.0
                    self.ycnt[i] += 1

    def gx(self, x):
        return int((x - self.minx) / self.cell)

    def gz(self, z):
        return int((z - self.minz) / self.cell)

    def on_road(self, x, z):
        gx, gz = self.gx(x), self.gz(z)
        return 0 <= gx < self.w and 0 <= gz < self.h and self.grid[gz * self.w + gx]

    def height(self, x, z, ref=None):
        # Near a known height (a marker, a waypoint), the first surface below
        # it: the cell average lies between layers where ground stacks.
        probe = getattr(self, "probe", None)
        if ref is not None and probe is not None:
            h = probe.below(x, ref, z)
            if h is not None:
                return h
        gx, gz = self.gx(x), self.gz(z)
        i = gz * self.w + gx
        if 0 <= gx < self.w and 0 <= gz < self.h and self.ycnt[i]:
            return self.ysum[i] / self.ycnt[i]
        return 0.0

    def clearance(self):
        """Chamfer distance transform: metres from each cell to the nearest edge."""
        big = float(self.w + self.h)
        cells = self.w * self.h
        _memory_log(self.diagnostics, "clearance allocation start",
                    "dimensions=%d x %d cells=%d bytes=%d" %
                    (self.w, self.h, cells, cells * array("f").itemsize))
        try:
            d = array("f", [0.0]) * cells
        except MemoryError:
            _memory_log(self.diagnostics, "clearance allocation failed",
                        "dimensions=%d x %d cells=%d bytes=%d" %
                        (self.w, self.h, cells, cells * array("f").itemsize))
            raise
        w, h = self.w, self.h
        values = np.frombuffer(d, dtype=np.float32).reshape((h, w))
        occupancy = np.frombuffer(self.grid, dtype=np.uint8).reshape((h, w))
        np.multiply(occupancy, np.float32(big), out=values, casting="unsafe")
        x = np.arange(w, dtype=np.float32)
        one, diagonal = np.float32(1.0), np.float32(1.414)
        for gz in range(h):
            row = values[gz]
            base = row.copy()
            if gz > 0:
                previous = values[gz - 1]
                np.minimum(base, previous + one, out=base)
                base[1:] = np.minimum(base[1:], previous[:-1] + diagonal)
                base[:-1] = np.minimum(base[:-1], previous[1:] + diagonal)
            row[:] = x + np.minimum.accumulate(base - x)
        for gz in range(h - 1, -1, -1):
            row = values[gz]
            base = row.copy()
            if gz < h - 1:
                following = values[gz + 1]
                np.minimum(base, following + one, out=base)
                base[:-1] = np.minimum(base[:-1], following[1:] + diagonal)
                base[1:] = np.minimum(base[1:], following[:-1] + diagonal)
            row[:] = np.minimum(base, np.minimum.accumulate(
                (base + x)[::-1])[::-1] - x)
        _memory_log(self.diagnostics, "clearance complete",
                    "dimensions=%d x %d cells=%d" % (self.w, self.h, cells))
        return d


NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1),
              (1, 1), (1, -1), (-1, 1), (-1, -1))


def fit_loop(tris, seed=None, diagnostics=None):
    """Find the largest closed loop through the road network.

    The road is skeletonised to cells that sit well clear of any edge, which
    approximates a centreline. A breadth first tree over that skeleton turns
    every remaining edge into a candidate cycle, and the longest one is the
    biggest lap the layout offers.
    """
    g = RoadGrid(tris, diagnostics=diagnostics, label="road")
    dist = g.clearance()
    g.dist = dist
    w, h = g.w, g.h

    for thresh in (2.5, 2.0, 1.5, 1.0):
        wide = {i for i in range(w * h) if dist[i] >= thresh}
        if len(wide) < 200:
            continue
        skel = thin(wide, w, h)
        start = pick_start(g, skel, seed)
        cycle = largest_cycle(skel, start, w, h)
        if cycle and len(cycle) >= 60:
            pts = smooth(g, cycle)
            print("corridors at %.1f m, %d cells thinned to %d, loop of %d cells"
                  % (thresh, len(wide), len(skel), len(cycle)))
            return pts, g
    raise SystemExit("could not find a closed loop in the road surface")


# Zhang-Suen neighbours, clockwise from north
P_ORDER = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))


def thin(cells, w, h):
    """Zhang-Suen thinning down to a one cell wide centreline.

    Without this the wide parts of the circuit stay a blob, and a breadth first
    tree through a blob finds only short cycles rather than the actual lap.
    """
    fg = set(cells)
    while True:
        removed_any = False
        for step in (0, 1):
            remove = []
            for i in fg:
                x, z = i % w, i // w
                if x <= 0 or z <= 0 or x >= w - 1 or z >= h - 1:
                    continue
                p = [1 if (z + dz) * w + (x + dx) in fg else 0
                     for dx, dz in P_ORDER]
                b = sum(p)
                if b < 2 or b > 6:
                    continue
                a = sum(1 for k in range(8)
                        if p[k] == 0 and p[(k + 1) % 8] == 1)
                if a != 1:
                    continue
                if step == 0:
                    if p[0] * p[2] * p[4] or p[2] * p[4] * p[6]:
                        continue
                else:
                    if p[0] * p[2] * p[6] or p[0] * p[4] * p[6]:
                        continue
                remove.append(i)
            if remove:
                fg.difference_update(remove)
                removed_any = True
        if not removed_any:
            return fg


def pick_start(g, skel, seed):
    if seed is None:
        return max(skel, key=lambda i: g.dist[i])
    sx, sz = g.gx(seed[0]), g.gz(seed[2])
    return min(skel, key=lambda i: (i % g.w - sx) ** 2 + (i // g.w - sz) ** 2)


def largest_cycle(skel, start, w, h):
    parent = {start: None}
    depth = {start: 0}
    order = [start]
    qi = 0
    while qi < len(order):
        i = order[qi]
        qi += 1
        x, z = i % w, i // w
        for dx, dz in NEIGHBOURS:
            nx, nz = x + dx, z + dz
            if not (0 <= nx < w and 0 <= nz < h):
                continue
            j = nz * w + nx
            if j in skel and j not in depth:
                depth[j] = depth[i] + 1
                parent[j] = i
                order.append(j)

    candidates = []
    for i in depth:
        x, z = i % w, i // w
        for dx, dz in NEIGHBOURS:
            nx, nz = x + dx, z + dz
            if not (0 <= nx < w and 0 <= nz < h):
                continue
            j = nz * w + nx
            if j not in depth or j <= i or j == parent.get(i) or i == parent.get(j):
                continue
            candidates.append((depth[i] + depth[j], i, j))
    if not candidates:
        return None
    candidates.sort(reverse=True)

    def cycle_len(i, j):
        """Exact loop length: the shared prefix back to the meeting point cancels."""
        a, b, n = i, j, 0
        while depth[a] > depth[b]:
            a = parent[a]
            n += 1
        while depth[b] > depth[a]:
            b = parent[b]
            n += 1
        while a != b:
            a, b = parent[a], parent[b]
            n += 2
        return n

    best = None
    best_len = 0
    for total, i, j in candidates:
        # depth sum bounds the true length, so once it drops below the best
        # confirmed loop nothing later can beat it
        if total <= best_len:
            break
        n = cycle_len(i, j)
        if n > best_len:
            best_len, best = n, (i, j)
    if best is None:
        return None

    u, v = best
    au, av = [], []
    while depth[u] > depth[v]:
        au.append(u)
        u = parent[u]
    while depth[v] > depth[u]:
        av.append(v)
        v = parent[v]
    while u != v:
        au.append(u)
        av.append(v)
        u, v = parent[u], parent[v]
    au.append(u)
    return au + av[::-1]


def smooth(g, cycle, rounds=12):
    """Relax the cell path into a drivable line, never leaving the tarmac."""
    pts = [(g.minx + (i % g.w + 0.5) * g.cell,
            g.minz + (i // g.w + 0.5) * g.cell) for i in cycle]
    n = len(pts)
    for _ in range(rounds):
        new = []
        for i in range(n):
            ax, az = pts[(i - 1) % n]
            bx, bz = pts[i]
            cx, cz = pts[(i + 1) % n]
            sx, sz = (ax + 2 * bx + cx) / 4.0, (az + 2 * bz + cz) / 4.0
            new.append((sx, sz) if g.on_road(sx, sz) else (bx, bz))
        pts = new
    out = []
    for x, z in pts:
        gi = g.gz(z) * g.w + g.gx(x)
        out.append((x, g.height(x, z), z, g.dist[gi] * g.cell))
    return out


def resample(pts):
    """Even spacing around the closed loop."""
    n = len(pts)
    seg = []
    total = 0.0
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        d = math.hypot(b[0] - a[0], b[2] - a[2])
        seg.append(d)
        total += d
    count = max(16, int(total / SPACING))
    step = total / count
    out = []
    idx, acc = 0, 0.0
    for j in range(count):
        target = j * step
        while acc + seg[idx] < target and idx < n - 1:
            acc += seg[idx]
            idx += 1
        a, b = pts[idx], pts[(idx + 1) % n]
        t = (target - acc) / seg[idx] if seg[idx] > 1e-6 else 0.0
        out.append((a[0] + (b[0] - a[0]) * t,
                    a[1] + (b[1] - a[1]) * t,
                    a[2] + (b[2] - a[2]) * t,
                    a[3] + (b[3] - a[3]) * t))
    return out, total


def start_grid_path_offsets(wps, starts, wp_meta=None, narrow=False,
                            lane_spacing=LANE_SPACING):
    """Build non-crossing FASTEST/LEFT/RIGHT lateral offsets across start and lap.

    In rF2 left-handed space (``wp_perp`` = driver's RIGHT):
      - negative offsets sit on DRIVER'S LEFT (``LEFT`` path, index 1),
      - positive offsets sit on DRIVER'S RIGHT (``RIGHT`` path, index 2).

    Across the starting grid and the launch stretch (50 m hold + 70 m blend),
    ``LEFT`` and ``RIGHT`` hold the actual grid columns while ``FASTEST`` stays
    centered so 2-wide / 2-1-2 packs launch cleanly in parallel without diving
    across each other into a Turn 1 pileup. Around the rest of the lap, ``LEFT``
    stays strictly left of ``FASTEST`` and ``RIGHT`` stays strictly right of
    ``FASTEST`` within safe road margins.

    Returns ``(paths, anchor)`` where ``paths`` is a list of ``(fast, left, right)``
    tuples (when ``wp_meta`` is provided) or ``(left, right)`` tuples (legacy call).
    """
    n = len(wps)
    if not n:
        return [], 0

    def _bounds(i):
        if wp_meta is not None:
            m = wp_meta[i]
            return m["road_l"], m["road_r"], m["dry_lat"], m["lo_env"], m["hi_env"]
        w = max(4.0, wps[i][3])
        return w, w, 0.0, -(w - 1.35), (w - 1.35)

    if not starts:
        out = []
        for i in range(n):
            rl, rr, dry, lo, hi = _bounds(i)
            m_l = max(1.1, rl * 0.42) if narrow else 1.35
            m_r = max(1.1, rr * 0.42) if narrow else 1.35
            l_off = max(-rl + m_l, min(dry, -min(2.0, rl * (0.30 if narrow else 0.45))))
            r_off = min(rr - m_r, max(dry, min(2.0, rr * (0.30 if narrow else 0.45))))
            if l_off > dry:
                l_off = dry
            if r_off < dry:
                r_off = dry
            out.append((dry, l_off, r_off) if wp_meta is not None else (l_off, r_off))
        return out, 0

    offsets = []
    start_indices = []
    for (sx, _sy, sz), _yaw, _name in starts:
        i = min(range(n), key=lambda j:
                (wps[j][0] - sx) ** 2 + (wps[j][2] - sz) ** 2)
        start_indices.append(i)
        x, _y, z, _half = wps[i]
        if wp_meta is not None:
            px, _, pz = wp_meta[i]["perp"]
            pl = math.hypot(px, pz) or 1.0
            px, pz = px / pl, pz / pl
        else:
            nx, _, nz, _ = wps[(i + 1) % n]
            px, pz = rf2_right_xz(nx - x, nz - z)
        offsets.append((sx - x) * px + (sz - z) * pz)

    # Use first ~10 grid spots to characterize the launch columns cleanly
    front_offsets = offsets[:min(12, len(offsets))]
    negative = [o for o in front_offsets if o < -0.5]
    positive = [o for o in front_offsets if o > 0.5]
    nominal = lane_spacing * 0.5
    start_left = (sum(negative) / len(negative) if negative else -nominal)
    start_right = (sum(positive) / len(positive) if positive else nominal)
    if narrow:
        min_abs = max(0.75, lane_spacing * 0.45)
        max_abs = max(min_abs, min(2.2, lane_spacing * 0.75))
        start_left = max(-max_abs, min(-min_abs, start_left))
        start_right = min(max_abs, max(min_abs, start_right))
    else:
        start_left = min(start_left, -1.5)
        start_right = max(start_right, 1.5)

    anchor = start_indices[0]
    distances = [0.0] * n
    for step in range(1, n):
        i = (anchor + step - 1) % n
        j = (anchor + step) % n
        distances[j] = distances[i] + math.hypot(
            wps[j][0] - wps[i][0], wps[j][2] - wps[i][2])

    prev_anchor = (anchor - 1) % n
    track_length = distances[prev_anchor] + math.hypot(
        wps[anchor][0] - wps[prev_anchor][0],
        wps[anchor][2] - wps[prev_anchor][2])

    grid_distances = []
    for i in start_indices:
        distance = distances[i]
        if distance > track_length * 0.5:
            distance -= track_length
        grid_distances.append(distance)

    hold_dist = (
        min(START_LANE_HOLD_DISTANCE, max(10.0, track_length * 0.04))
        if narrow else START_LANE_HOLD_DISTANCE
    )
    blend_dist = (
        min(START_LANE_BLEND_DISTANCE, max(15.0, track_length * 0.06))
        if narrow else START_LANE_BLEND_DISTANCE
    )
    grid_margin = (
        min(START_GRID_MARGIN_DISTANCE, max(5.0, track_length * 0.02))
        if narrow else START_GRID_MARGIN_DISTANCE
    )
    launch_start = min(grid_distances) - grid_margin
    launch_end = max(grid_distances) + hold_dist
    transition_end = launch_end + blend_dist

    fast_arr, left_arr, right_arr = [], [], []
    for i in range(n):
        distance = distances[i]
        if distance > track_length * 0.5:
            distance -= track_length
        if distance <= launch_start:
            blend = 1.0
        elif distance <= launch_end:
            blend = 0.0
        elif distance >= transition_end:
            blend = 1.0
        else:
            t = (distance - launch_end) / blend_dist
            blend = t * t * (3.0 - 2.0 * t)

        rl, rr, dry, lo, hi = _bounds(i)
        # In the launch zone, hold FASTEST near road center (0.0) so middle cars
        # drive straight instead of cutting across adjacent grid columns.
        center_safe = max(lo, min(hi, 0.0))
        f_lat = center_safe * (1.0 - blend) + dry * blend

        # Safe margins for LEFT/RIGHT overtaking lanes
        m_lim_l = max(1.1, rl * 0.42) if narrow else 1.35
        m_lim_r = max(1.1, rr * 0.42) if narrow else 1.35
        lim_l = -(rl - m_lim_l)
        lim_r = +(rr - m_lim_r)
        if lim_l > lim_r:
            mid = 0.5 * (rr - rl)
            l_lat = r_lat = f_lat = mid
        else:
            # Normal lap LEFT/RIGHT lanes stay separated from FASTEST without crossing
            sep = 0.8 if narrow else 1.8
            frac = 0.30 if narrow else 0.45
            norm_l = max(lim_l, min(f_lat - sep, -min(2.2, rl * frac)))
            norm_r = min(lim_r, max(f_lat + sep, +min(2.2, rr * frac)))
            grid_l = max(lim_l, min(f_lat - (0.5 if narrow else 0.8), start_left))
            grid_r = min(lim_r, max(f_lat + (0.5 if narrow else 0.8), start_right))
            l_lat = grid_l * (1.0 - blend) + norm_l * blend
            r_lat = grid_r * (1.0 - blend) + norm_r * blend
            # Guarantee strict non-crossing order: lim_l <= left <= fast <= right <= lim_r
            l_lat = max(lim_l, min(f_lat, l_lat))
            r_lat = min(lim_r, max(f_lat, r_lat))

        fast_arr.append(f_lat)
        left_arr.append(l_lat)
        right_arr.append(r_lat)

    # Smooth LEFT and RIGHT lanes gently while keeping them inside bounds & non-crossing
    for _ in range(3):
        nl = list(left_arr)
        nr = list(right_arr)
        for i in range(n):
            rl, rr, _dry, _lo, _hi = _bounds(i)
            m_lim_l = max(1.1, rl * 0.42) if narrow else 1.35
            m_lim_r = max(1.1, rr * 0.42) if narrow else 1.35
            lim_l = -(rl - m_lim_l)
            lim_r = +(rr - m_lim_r)
            if lim_l > lim_r:
                continue
            al = 0.25 * left_arr[(i - 1) % n] + 0.5 * left_arr[i] + 0.25 * left_arr[(i + 1) % n]
            ar = 0.25 * right_arr[(i - 1) % n] + 0.5 * right_arr[i] + 0.25 * right_arr[(i + 1) % n]
            nl[i] = max(lim_l, min(fast_arr[i], al))
            nr[i] = min(lim_r, max(fast_arr[i], ar))
        left_arr, right_arr = nl, nr

    print("start grid paths: %.2f m left, %.2f m right at wp %d; "
          "grid %.1f..%.1f m, launch hold %.0f m, blend over %.0f m"
          % (start_left, start_right, anchor, min(grid_distances),
             max(grid_distances), hold_dist, blend_dist))
    if wp_meta is not None:
        return list(zip(fast_arr, left_arr, right_arr)), anchor
    return list(zip(left_arr, right_arr)), anchor


def _safe_gate_dims(pos, perp, main_wps, base_lw, base_rw, base_height, base_below,
                    min_w=1.8, exclude_idx=None, exclude_span=6):
    """Clamp gate left/right width and vertical span against nearby main-track lanes/decks."""
    x, y, z = pos
    px, _py, pz = perp
    plen = math.hypot(px, pz) or 1.0
    px, pz = px / plen, pz / plen
    fx, fz = -pz, px
    lw, rw = float(base_lw), float(base_rw)
    n = len(main_wps)
    for i, (mpos, mhalf) in enumerate(main_wps):
        if exclude_idx is not None and n > 0:
            diff = abs(i - exclude_idx)
            if min(diff, n - diff) <= exclude_span:
                continue
        mx, my, mz = mpos
        dx, dz = mx - x, mz - z
        if abs(my - y) <= 2.0:
            along = abs(dx * fx + dz * fz)
            if along <= 10.0:
                lat = dx * px + dz * pz
                avail = abs(lat) - (float(mhalf) + 0.8)
                if lat < 0.0:
                    lw = min(lw, max(min_w, avail))
                else:
                    rw = min(rw, max(min_w, avail))
    reach_xz = max(lw, rw) + 3.0
    height = float(base_height)
    below = float(base_below)
    for i, (mpos, _mhalf) in enumerate(main_wps):
        if exclude_idx is not None and n > 0:
            diff = abs(i - exclude_idx)
            if min(diff, n - diff) <= exclude_span:
                continue
        mx, my, mz = mpos
        if math.hypot(mx - x, mz - z) > reach_xz:
            continue
        dy = my - y
        if dy > 1.2:
            height = min(height, max(1.8, dy - 0.5))
        elif dy < -1.2:
            below = min(below, max(0.3, -dy - 0.5))
    return lw, rw, height, below


def write_sector_polys(wps, path, pl=None, sector_indices=None, is_open_finish=False):
    """Timing trigger planes in rF2 world space.

    rF2 looks for double-sided vertical collision planes literally named
    ``xfinish``, ``xsector1`` and ``xsector2`` spanning across the track (and
    across the adjacent same-level pit lane on ``xfinish``), clamped laterally
    and vertically so adjacent lanes or upper/lower decks on multi-level tracks
    never misfire timing triggers.
    """
    n = len(wps)
    pit_lane = (pl.get("lane") if pl else None) or ()
    main_pos_half = [((wx, wy, wz), wh) for wx, wy, wz, wh in wps]
    out = []
    if sector_indices is not None:
        targets = (
            ("xfinish", sector_indices.get(0, 0)),
            ("xsector1", sector_indices.get(1, n // 3)),
            ("xsector2", sector_indices.get(2, 2 * n // 3)),
        )
    else:
        targets = (
            ("xfinish", 0),
            ("xsector1", n // 3),
            ("xsector2", 2 * n // 3),
        )
    for name, idx in targets:
        x, y, z, half = wps[idx]
        nx, _, nz, _ = wps[(idx + 1) % n]
        fx, fz = nx - x, nz - z
        flen = math.hypot(fx, fz) or 1.0
        fx, fz = fx / flen, fz / flen
        px, pz = -fz, fx
        left_w = max(20.0, half + 10.0)
        right_w = max(20.0, half + 10.0)
        if name == "xfinish" and not is_open_finish and pit_lane:
            for lx, ly, lz, _lyaw in pit_lane:
                if abs(ly - y) > 2.0:
                    continue
                dx, dz = lx - x, lz - z
                along = abs(dx * fx + dz * fz)
                if along <= 30.0:
                    lat = dx * px + dz * pz
                    if lat < 0.0:
                        left_w = max(left_w, min(60.0, abs(lat) + 12.0))
                    else:
                        right_w = max(right_w, min(60.0, abs(lat) + 12.0))
        left_w, right_w, height, below = _safe_gate_dims(
            (x, y, z), (px, 0.0, pz), main_pos_half, left_w, right_w, 15.0, 3.0,
            min_w=max(2.5, half + 1.0), exclude_idx=idx, exclude_span=max(6, n // 30),
        )
        y0 = y - below
        y1 = y + height
        quad = [
            (x - px * left_w, y0, z - pz * left_w),
            (x + px * right_w, y0, z + pz * right_w),
            (x + px * right_w, y1, z + pz * right_w),
            (x - px * left_w, y1, z - pz * left_w),
        ]
        # Double-sided vertical plane (front + back faces)
        verts = quad + list(quad)
        faces = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]]
        out.append({"name": name, "verts": verts, "faces": faces})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("wrote %d sector polys -> %s" % (len(out), path))



PIT_LANE_OFFSET = 11.0   # metres from the racing line to the pit lane
PIT_BOX_OFFSET = 5.0     # from the pit lane to the boxes
GARAGE_OFFSET = 5.0      # from the boxes to the garages



PIT_LANE_AHEAD = 7.0     # metres in front of a pit box, where the lane runs
# Free-roam AC highway tracks (e.g. hw_hiroshima) often scatter 100+ AC_PIT_*
# dummies across several parking lots kilometres apart. Keep one contiguous pit
# area and cap pitspots to 60 so pit-lane ordering stays smooth without huge jumps.
MAX_PIT_SPOTS = 60
PIT_CLUSTER_GAP = 40.0   # metres: max XZ distance between neighbouring stalls
PIT_CLUSTER_MAX_DY = 6.0 # metres: keep vertically stacked decks in separate clusters


def select_pit_cluster(boxes, lane, max_spots=MAX_PIT_SPOTS,
                       max_gap=PIT_CLUSTER_GAP, max_dy=PIT_CLUSTER_MAX_DY):
    """Keep a single contiguous pit area and cap stall count for rF2 AIW.

    Free-roam AC highway tracks (e.g. hw_hiroshima) often scatter 100+ AC_PIT_*
    dummies across several parking areas kilometres apart. Projecting all of
    them onto one line creates multi-kilometre pit-lane jumps and oversized
    [PITS] tables.
    """
    n = len(lane)
    if n == 0:
        return [], [], 0
    gap2 = max_gap * max_gap
    visited = [False] * n
    clusters = []
    for i in range(n):
        if visited[i]:
            continue
        comp = []
        stack = [i]
        visited[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            ux, uy, uz, _ = lane[u]
            for v in range(n):
                if visited[v]:
                    continue
                vx, vy, vz, _ = lane[v]
                if abs(uy - vy) <= max_dy and (ux - vx) ** 2 + (uz - vz) ** 2 <= gap2:
                    visited[v] = True
                    stack.append(v)
        clusters.append(sorted(comp))

    # Pick the largest cluster (tie-break: contains earliest AC_PIT index).
    clusters.sort(key=lambda c: (-len(c), c[0]))
    chosen = clusters[0]

    # Walk the chosen cluster as a smooth nearest-neighbour chain from an outer
    # endpoint so straight, curved, and multi-row parking lots stay contiguous.
    cx = sum(lane[i][0] for i in chosen) / len(chosen)
    cz = sum(lane[i][2] for i in chosen) / len(chosen)
    start_i = max(chosen, key=lambda i: (lane[i][0] - cx) ** 2 + (lane[i][2] - cz) ** 2)
    ordered = [start_i]
    rem = set(chosen) - {start_i}
    while rem and len(ordered) < max_spots:
        lx, _ly, lz, _ = lane[ordered[-1]]
        nxt = min(rem, key=lambda i: (lane[i][0] - lx) ** 2 + (lane[i][2] - lz) ** 2)
        ordered.append(nxt)
        rem.remove(nxt)

    return ([boxes[i] for i in ordered],
            [lane[i] for i in ordered],
            len(clusters))


def deduplicate_markers(items, min_dist=0.5, max_dy=1.0):
    """Drop duplicate KN5 markers sharing a name or exact 3D position.

    Some AC tracks (e.g. targa_tas_21_s1_high_plains) export both a transform
    node and a child mesh node under the same AC_START_* / AC_PIT_* name at the
    identical coordinates, which otherwise creates overlapping double stalls.
    """
    out = []
    seen_names = set()
    min_d2 = min_dist * min_dist
    for pos, yaw, name in items:
        nkey = (name or "").strip().casefold()
        if nkey and nkey in seen_names:
            continue
        dup_pos = any(
            abs(p[1] - pos[1]) <= max_dy
            and (p[0] - pos[0]) ** 2 + (p[2] - pos[2]) ** 2 <= min_d2
            for p, _y, _n in out
        )
        if dup_pos:
            continue
        if nkey:
            seen_names.add(nkey)
        out.append((pos, yaw, name))
    return out


def assign_pit_team_garages(pit_boxes, pit_garages):
    """Build rF2 [PITS] team entries ``(pit_box, (gar0, gar1, gar2))``.

    In rF2, 2-car teams share one TeamIndex (spawning teammates at GarPos 0
    and GarPos 1), while 1-car teams each take their own TeamIndex (GarPos 0).
    Interleaving adjacent stalls across the first N//2 teams (0+1, 2+3, ...)
    and second half (1+0, 3+2, ...) ensures zero overlapping spawns for BOTH
    2-car-per-team series (up to N cars) and 1-car-per-team series (up to N
    cars) while keeping ``pitspots == N``.
    """
    n = len(pit_boxes)
    if n == 0:
        return []
    if n == 1:
        g = pit_garages[0]
        return [(pit_boxes[0], (g, g, g))]

    half = n // 2
    teams = []
    for t in range(half):
        i0 = 2 * t
        i1 = i0 + 1
        g0, g1 = pit_garages[i0], pit_garages[i1]
        teams.append((pit_boxes[i0], (g0, g1, g0)))
    for t in range(half, n):
        # Cover odd stalls (1, 3, 5, ...) plus the trailing stall if n is odd.
        idx = 2 * (t - half) + 1
        if idx >= n:
            idx = n - 1
        mate = idx - 1 if idx > 0 else 0
        g0, g1 = pit_garages[idx], pit_garages[mate]
        teams.append((pit_boxes[idx], (g0, g1, g0)))
    return teams


def _nearest_main_wp(p, wps, y_weight=5.0):
    """Return index of nearest main waypoint in 3D, penalizing vertical offset.

    On multi-level tracks (e.g. two-story indoor karting arenas or figure-eight
    overpasses), pure 2D XZ lookup snaps a ground-floor pit lane to an overhead
    deck 3 m above it. Weighting ``dy`` keeps pit links on the same elevation.
    """
    px, py, pz = p[0], p[1], p[2]
    w2 = y_weight * y_weight
    return min(
        range(len(wps)),
        key=lambda i: (wps[i][0] - px) ** 2
        + (wps[i][2] - pz) ** 2
        + w2 * (wps[i][1] - py) ** 2,
    )


def _pitlane_from_ac_spline(boxes, wps, ground, pit_ai_pts):
    """Build pit lane from AC's own ai/pit_lane.ai when it matches the pit boxes."""
    if not pit_ai_pts or len(pit_ai_pts) < 4 or not wps or len(boxes) < 4:
        return None
    box_dists = []
    for bx, by, bz, _byaw in boxes:
        dmin = min(
            math.sqrt((px - bx) ** 2 + (pz - bz) ** 2 + (3.0 * (py - by)) ** 2)
            for px, py, pz in pit_ai_pts
        )
        box_dists.append(dmin)
    if sorted(box_dists)[len(box_dists) // 2] > 15.0:
        return None

    def _d_same_level(pt):
        px, py, pz = pt
        best = 1e9
        for wx, wy, wz, _wh in wps:
            if abs(wy - py) <= 1.8:
                d = math.hypot(wx - px, wz - pz)
                if d < best:
                    best = d
        return best

    n_raw = len(pit_ai_pts)
    start_k = 0
    while start_k + 2 < n_raw and _d_same_level(pit_ai_pts[start_k + 1]) < 1.8:
        start_k += 1
    end_k = n_raw - 1
    while end_k - 2 > start_k and _d_same_level(pit_ai_pts[end_k - 1]) < 1.8:
        end_k -= 1
    inner_lo = start_k + 1 if (start_k + 2 < end_k) else start_k
    inner_hi = end_k - 1 if (end_k - 2 > inner_lo) else end_k
    trimmed = pit_ai_pts[inner_lo:inner_hi + 1]
    if len(trimmed) < 3:
        return None

    seg_len = sum(
        math.hypot(trimmed[i + 1][0] - trimmed[i][0], trimmed[i + 1][2] - trimmed[i][2])
        for i in range(len(trimmed) - 1)
    )
    pit_sp = 2.5 if seg_len < 160.0 else 4.5
    resampled, _ = resample_polyline(trimmed, spacing=pit_sp, closed=False)
    if len(resampled) < 3:
        return None

    entry = _nearest_main_wp(pit_ai_pts[start_k], wps)
    exit_ = _nearest_main_wp(pit_ai_pts[end_k], wps)

    lane = []
    m = len(resampled)
    for i, (lx, ly, lz) in enumerate(resampled):
        h = ground.height(lx, lz, ly) if ground.on_road(lx, lz) else None
        if h is not None and abs(h - ly) <= 1.5:
            ly = h
        if i < m - 1:
            tx, tz = resampled[i + 1][0] - lx, resampled[i + 1][2] - lz
        else:
            tx, tz = lx - resampled[i - 1][0], lz - resampled[i - 1][2]
        yaw = math.atan2(tx, tz) if math.hypot(tx, tz) > 1e-4 else 0.0
        lane.append((lx, ly, lz, yaw))

    def _box_order(b):
        bx, by, bz, _byaw = b
        j = min(
            range(m),
            key=lambda k: (lane[k][0] - bx) ** 2
            + (lane[k][2] - bz) ** 2
            + 9.0 * (lane[k][1] - by) ** 2,
        )
        tx, tz = math.sin(lane[j][3]), math.cos(lane[j][3])
        proj = (bx - lane[j][0]) * tx + (bz - lane[j][2]) * tz
        return (j, proj)

    boxes = sorted(boxes, key=_box_order)

    cross_sum = 0.0
    for bx, by, bz, _byaw in boxes:
        near_l = min(
            lane,
            key=lambda lp: (lp[0] - bx) ** 2 + (lp[2] - bz) ** 2 + 9.0 * (lp[1] - by) ** 2,
        )
        tx, tz = math.sin(near_l[3]), math.cos(near_l[3])
        cross_sum += tx * (bz - near_l[2]) - tz * (bx - near_l[0])
    side = -1 if cross_sum > 0.5 else 1

    print("pit lane from AC pit_lane.ai: %d boxes, %d lane wps, entry at wp %d, exit at wp %d"
          % (len(boxes), len(lane), entry, exit_))
    return {
        "entry": entry,
        "exit": exit_,
        "lane": lane,
        "boxes": boxes,
        "garages": list(boxes),
        "side": side,
        "from_ac": True,
        "from_pit_ai": True,
    }


def _wall_blocks_segment(wall_probe, x0, y0, z0, x1, z1, pad=0.35):
    """Return True when ``wall_probe`` detects a solid wall between two XZ points."""
    if wall_probe is None:
        return False
    dx, dz = x1 - x0, z1 - z0
    dist = math.hypot(dx, dz)
    if dist < 0.5:
        return False
    hit = wall_probe.raycast(x0, y0, z0, dx / dist, dz / dist, max_dist=dist)
    return hit < dist - pad


def normalize_start_grid_order(starts, wps):
    """Ensure ``starts[0]`` (GridIndex=0 / P1) sits at the front of the grid."""
    if len(starts) < 2 or len(wps) < 4:
        return starts
    n = len(wps)
    i0 = _nearest_main_wp(starts[0][0], wps)
    i1 = _nearest_main_wp(starts[-1][0], wps)
    w0 = wps[i0]
    w1 = wps[(i0 + 1) % n]
    fx, fz = w1[0] - w0[0], w1[2] - w0[2]
    fl = math.hypot(fx, fz) or 1.0
    fx, fz = fx / fl, fz / fl
    gx = starts[-1][0][0] - starts[0][0][0]
    gz = starts[-1][0][2] - starts[0][0][2]
    gl = math.hypot(gx, gz)
    if gl > 1.0:
        dot = (gx * fx + gz * fz) / gl
        fwd_steps = (i1 - i0) % n
        if dot > 0.35 and 0 < fwd_steps < n // 3:
            print("reversed backwards AC_START grid order so GridIndex=0 is at the front")
            return list(reversed(starts))
    return starts


def _pitlane_in_offtrack_bay(wps, ground, wall_probe, n_boxes):
    """Place pit lane and pit boxes inside a wall-accessible off-track pit bay."""
    n = len(wps)
    if n < 12 or wall_probe is None:
        return None

    def _min_main_clr(px, py, pz):
        best = 1e9
        for wx, wy, wz, wh in wps:
            if abs(wy - py) <= 2.5:
                d = math.hypot(px - wx, pz - wz) - float(wh)
                if d < best:
                    best = d
        return best

    openings = []
    for i in range(n):
        x, y, z, wh = wps[i]
        nx, _, nz, _ = wps[(i + 1) % n]
        fx, fz = nx - x, nz - z
        fl = math.hypot(fx, fz) or 1.0
        fx, fz = fx / fl, fz / fl
        rx, rz = rf2_right_xz(fx, fz)
        for side in (1.0, -1.0):
            dx, dz = rx * side, rz * side
            w_hit = wall_probe.raycast(x, y, z, dx, dz, max_dist=10.0)
            if w_hit < 5.5:
                continue
            bx, bz = x + dx * 4.5, z + dz * 4.5
            bx2, bz2 = x + dx * 6.5, z + dz * 6.5
            if not (ground.on_road(bx, bz) and ground.on_road(bx2, bz2)):
                continue
            if _min_main_clr(bx, y, bz) < 1.5 or _min_main_clr(bx2, y, bz2) < 3.0:
                continue
            openings.append((i, side, dx, dz, fx, fz, w_hit))
    if not openings:
        return None

    openings.sort(key=lambda o: (o[0] in (0, 1, n - 1), -o[6]))
    door_i, side, dx, dz, fx, fz, w_hit = openings[0]
    wx0, wy0, wz0, _wh0 = wps[door_i]

    lane_depth = min(4.8, max(4.0, w_hit * 0.45))
    box_depth = min(6.6, max(lane_depth + 1.8, min(w_hit - 1.8, w_hit * 0.65)))
    cx, cz = wx0 + dx * lane_depth, wz0 + dz * lane_depth
    cy = ground.height(cx, cz, wy0)

    def _bay_reach(ux, uz, max_r=30.0):
        w_lim = wall_probe.raycast(cx, cy, cz, ux, uz, max_dist=max_r)
        lim = min(max_r, max(0.0, w_lim - 1.5))
        reach = 0.0
        d = 1.0
        while d <= lim:
            lx, lz = cx + ux * d, cz + uz * d
            bx, bz = wx0 + dx * box_depth + ux * d, wz0 + dz * box_depth + uz * d
            if not (ground.on_road(lx, lz) and ground.on_road(bx, bz)):
                break
            if _min_main_clr(lx, cy, lz) < 1.5 or _min_main_clr(bx, cy, bz) < 2.5:
                break
            if wall_probe.raycast(lx, cy, lz, dx, dz, max_dist=box_depth - lane_depth + 1.5) < (box_depth - lane_depth + 1.2):
                break
            reach = d
            d += 1.0
        return reach

    r_fwd = _bay_reach(fx, fz)
    r_bwd = _bay_reach(-fx, -fz)
    if r_fwd + r_bwd < 4.0:
        return None

    dir_x, dir_z = fx, fz
    if r_bwd >= r_fwd:
        u_start, u_end = -r_bwd, min(r_fwd, 0.5)
    else:
        u_start, u_end = max(-r_bwd, -0.5), r_fwd

    bay_len = abs(u_end - u_start)
    n_lane = max(4, int(round(bay_len / 3.0)) + 1)
    door_entry = (door_i - 1) % n
    door_exit = (door_i + 1) % n
    door_x, door_z = wx0 + dx * 2.4, wz0 + dz * 2.4
    door_y = ground.height(door_x, door_z, wy0)

    raw_lane = [(door_x, door_y, door_z)]
    for k in range(n_lane):
        t = k / float(max(1, n_lane - 1))
        u = u_start + (u_end - u_start) * t
        lx, lz = cx + fx * u, cz + fz * u
        raw_lane.append((lx, ground.height(lx, lz, cy), lz))
    raw_lane.append((door_x + fx * 0.8, door_y, door_z + fz * 0.8))

    lane = []
    m = len(raw_lane)
    for k, (lx, ly, lz) in enumerate(raw_lane):
        if k < m - 1:
            tx, tz = raw_lane[k + 1][0] - lx, raw_lane[k + 1][2] - lz
        else:
            tx, tz = lx - raw_lane[k - 1][0], lz - raw_lane[k - 1][2]
        yaw = math.atan2(tx, tz) if math.hypot(tx, tz) > 1e-4 else math.atan2(dir_x, dir_z)
        lane.append((lx, ly, lz, yaw))

    count = max(4, min(MAX_PIT_SPOTS, n_boxes))
    box_yaw = math.atan2(dir_x, dir_z)
    boxes = []
    for k in range(count):
        t = (k + 0.5) / float(count)
        u = u_start + (u_end - u_start) * t
        bx = wx0 + dx * box_depth + fx * u
        bz = wz0 + dz * box_depth + fz * u
        by = ground.height(bx, bz, cy) + 0.05
        boxes.append((bx, by, bz, box_yaw))

    cross_sum = 0.0
    for bx, _by, bz, _byaw in boxes:
        near_l = min(lane, key=lambda lp: (lp[0] - bx) ** 2 + (lp[2] - bz) ** 2)
        cross_sum += dir_x * (bz - near_l[2]) - dir_z * (bx - near_l[0])
    pit_side = -1 if cross_sum > 0.5 else 1

    print("pit lane in off-track bay: %d boxes, %d lane wps via doorway at wp %d "
          "(entry wp %d, exit wp %d)"
          % (len(boxes), len(lane), door_i, door_entry, door_exit))
    return {
        "entry": door_entry,
        "exit": door_exit,
        "lane": lane,
        "boxes": boxes,
        "garages": list(boxes),
        "side": pit_side,
        "from_ac": False,
        "from_bay": True,
    }


def pitlane_from_ac(pits, wps, ground, pit_ai_pts=None, wall_probe=None,
                    is_open=False):
    """Build the pit lane and garages from AC's own AC_PIT_* spawn dummies.

    When AC ships ``ai/pit_lane.ai`` matching the pit stalls, uses that exact
    3D pit path (essential on multi-level tracks where pits sit beneath an
    overhead deck). Otherwise derives a smooth lane from ``AC_PIT_*`` markers
    using 3D elevation-aware matching to the main track.
    """
    if len(pits) < 4:
        return None
    raw_boxes = [(pos[0], pos[1], pos[2], yaw) for pos, yaw, _name in pits]
    on_road_boxes = [b for b in raw_boxes if ground.on_road(b[0], b[2])]
    if len(on_road_boxes) >= 4:
        raw_boxes = on_road_boxes

    raw_count = len(raw_boxes)
    boxes, _unused, n_clusters = select_pit_cluster(raw_boxes, raw_boxes)
    if len(boxes) < 4:
        return None
    if n_clusters > 1 or len(boxes) < raw_count:
        print("pit lane clusters: %d -> using largest contiguous pit area (%d of %d stalls)"
              % (n_clusters, len(boxes), raw_count))

    if pit_ai_pts:
        from_spline = _pitlane_from_ac_spline(boxes, wps, ground, pit_ai_pts)
        if from_spline is not None:
            return from_spline

    def nearest(p):
        return _nearest_main_wp(p, wps)

    if not is_open and wps:
        box_main_dists = []
        for bx, by, bz, _byaw in boxes:
            wi = nearest((bx, by, bz))
            wx, _wy, wz, wh = wps[wi]
            box_main_dists.append(math.hypot(bx - wx, bz - wz) - float(wh))
        med_clr = sorted(box_main_dists)[len(box_main_dists) // 2]
        if med_clr < 0.5:
            bay = _pitlane_in_offtrack_bay(wps, ground, wall_probe, len(boxes))
            if bay is not None:
                return bay

    entry, exit_ = nearest(boxes[0]), nearest(boxes[-1])
    # Ensure the pit row runs in the forward travel direction: trust explicit
    # consistent AC_PIT_* box headings when present, else match main track order.
    hx_sum = sum(math.sin(b[3]) for b in boxes)
    hz_sum = sum(math.cos(b[3]) for b in boxes)
    hlen = math.hypot(hx_sum, hz_sum)
    b_dx = boxes[-1][0] - boxes[0][0]
    b_dz = boxes[-1][2] - boxes[0][2]
    b_len = math.hypot(b_dx, b_dz)
    heading_dot = (
        ((hx_sum * b_dx + hz_sum * b_dz) / (hlen * b_len))
        if (hlen > 0.7 * len(boxes) and b_len > 1e-3) else 0.0
    )
    if abs(heading_dot) >= 0.5:
        if heading_dot < 0.0:
            boxes.reverse()
            entry, exit_ = nearest(boxes[0]), nearest(boxes[-1])
    else:
        nw = len(wps)
        if entry != exit_:
            if (exit_ - entry) % nw > nw // 2:
                boxes.reverse()
                entry, exit_ = nearest(boxes[0]), nearest(boxes[-1])
        else:
            w0 = wps[entry]
            w1 = wps[(entry + 1) % nw]
            tx, tz = w1[0] - w0[0], w1[2] - w0[2]
            if b_dx * tx + b_dz * tz < 0.0:
                boxes.reverse()

    rx = boxes[-1][0] - boxes[0][0]
    rz = boxes[-1][2] - boxes[0][2]
    rlen = math.hypot(rx, rz)
    if rlen > 1e-3:
        rx, rz = rx / rlen, rz / rlen
    else:
        rx, rz = math.sin(boxes[0][3]), math.cos(boxes[0][3])

    align = sum(abs(math.sin(b[3]) * rx + math.cos(b[3]) * rz) for b in boxes) / len(boxes)
    lane = []
    lateral_used = 0.0

    if align >= PIT_PARALLEL_ALIGN:
        # Parallel pit boxes: offset fast lane laterally toward main track if tarmac fits.
        # On 2-row staggered pit areas (e.g. Battenbergring's 48 stalls across two rows),
        # build one smooth monotonic fast lane along the track-side edge of the pit area
        # clear of the main track rather than zig-zagging between rows.
        mid_b = boxes[len(boxes) // 2]
        mid_w = wps[nearest(mid_b)]
        nx, nz = -rz, rx
        if nx * (mid_w[0] - mid_b[0]) + nz * (mid_w[2] - mid_b[2]) < 0.0:
            nx, nz = -nx, -nz
        ox, oz = boxes[0][0], boxes[0][2]
        # On multi-row staggered pit areas (e.g. Battenbergring's two parallel rows
        # at -7.0 m and -9.5 m), boxes[0] and boxes[-1] sit in different rows, which
        # tilts (boxes[-1] - boxes[0]). Use the mean box heading when boxes are
        # aligned so the pit fast lane stays strictly parallel to the rows.
        hx_sum = sum(math.sin(b[3]) for b in boxes)
        hz_sum = sum(math.cos(b[3]) for b in boxes)
        hlen = math.hypot(hx_sum, hz_sum)
        if hlen > 0.7 * len(boxes):
            hrx, hrz = hx_sum / hlen, hz_sum / hlen
            if hrx * rx + hrz * rz < 0.0:
                hrx, hrz = -hrx, -hrz
            rx, rz = hrx, hrz
            nx, nz = -rz, rx
            if nx * (mid_w[0] - mid_b[0]) + nz * (mid_w[2] - mid_b[2]) < 0.0:
                nx, nz = -nx, -nz
        us = [(bx - ox) * rx + (bz - oz) * rz for bx, _by, bz, _byaw in boxes]
        vs = [(bx - ox) * nx + (bz - oz) * nz for bx, _by, bz, _byaw in boxes]
        v_span = (max(vs) - min(vs)) if vs else 0.0
        multi_row = v_span >= 1.0

        def _clear_of_main(lx, lz):
            wi = nearest((lx, mid_b[1], lz))
            wx, _wy, wz, wh = wps[wi]
            return math.hypot(lx - wx, lz - wz) >= max(4.2, float(wh) + 0.5)

        chosen_off = 0.0
        if multi_row:
            u_lo, u_hi = min(us), max(us)
            n_pts = max(4, int(round((u_hi - u_lo) / 5.0)) + 1)
            u_samples = [u_lo + (u_hi - u_lo) * k / float(n_pts - 1) for k in range(n_pts)]
            v_front = max(vs)
            v_lane = v_front
            for require_clear in (True, False):
                found = False
                for sign in (1.0, -1.0):
                    v_base = v_front if sign > 0 else min(vs)
                    for off in PIT_PARALLEL_OFFSETS + (1.5,):
                        vl = v_base + sign * off
                        ok = sum(
                            1 for u in u_samples
                            if ground.on_road(ox + rx * u + nx * vl, oz + rz * u + nz * vl)
                            and not _wall_blocks_segment(
                                wall_probe,
                                ox + rx * u + nx * v_base, mid_b[1], oz + rz * u + nz * v_base,
                                ox + rx * u + nx * vl, oz + rz * u + nz * vl,
                            )
                            and (not require_clear
                                 or _clear_of_main(ox + rx * u + nx * vl, oz + rz * u + nz * vl))
                        )
                        if ok >= math.ceil(0.75 * len(u_samples)):
                            chosen_off = sign * off
                            v_lane = vl
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
            lateral_used = chosen_off
            mean_yaw = math.atan2(rx, rz)
            for u in u_samples:
                lx = ox + rx * u + nx * v_lane
                lz = oz + rz * u + nz * v_lane
                near_b = min(boxes, key=lambda b: (b[0] - lx) ** 2 + (b[2] - lz) ** 2)
                ly = ground.height(lx, lz, near_b[1]) if ground.on_road(lx, lz) else near_b[1]
                lane.append((lx, ly, lz, mean_yaw))
        else:
            for require_clear in (True, False):
                found = False
                for sign in (1.0, -1.0):
                    for off in PIT_PARALLEL_OFFSETS:
                        ok = sum(
                            1 for bx, by, bz, _byaw in boxes
                            if ground.on_road(bx + nx * sign * off, bz + nz * sign * off)
                            and not _wall_blocks_segment(
                                wall_probe,
                                bx, by, bz,
                                bx + nx * sign * off, bz + nz * sign * off,
                            )
                            and (not require_clear
                                 or _clear_of_main(bx + nx * sign * off, bz + nz * sign * off))
                        )
                        if ok >= math.ceil(0.75 * len(boxes)):
                            chosen_off = sign * off
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
            lateral_used = chosen_off
            for bx, by, bz, byaw in boxes:
                lx = bx + nx * chosen_off
                lz = bz + nz * chosen_off
                if chosen_off != 0.0 and not ground.on_road(lx, lz):
                    lx, lz = bx, bz
                ly = ground.height(lx, lz, by) if ground.on_road(lx, lz) else by
                lane.append((lx, ly, lz, byaw))
    else:
        # Angled / perpendicular garages: project forward along each stall heading.
        kept_boxes = []
        for bx, by, bz, byaw in boxes:
            fx, fz = math.sin(byaw), math.cos(byaw)
            placed = None
            for off in PIT_ANGLED_OFFSETS + (-PIT_LANE_AHEAD,):
                lx, lz = bx + fx * off, bz + fz * off
                if ground.on_road(lx, lz):
                    placed = (lx, ground.height(lx, lz, by), lz, byaw)
                    break
            if placed is None:
                placed = (bx, by, bz, byaw)
            kept_boxes.append((bx, by, bz, byaw))
            lane.append(placed)
        boxes = kept_boxes

    # Extend pit lane by one lead-in point before Stall 0 and one lead-out point
    # after the last stall so pit entry/exit bracket every pit box cleanly.
    lead_dists = (4.0,) if (align >= PIT_PARALLEL_ALIGN and lateral_used == 0.0) else PIT_LEAD_DISTANCES
    for d in lead_dists:
        lx = lane[0][0] - rx * d
        lz = lane[0][2] - rz * d
        if ground.on_road(lx, lz):
            lane.insert(0, (lx, ground.height(lx, lz, lane[0][1]), lz, lane[0][3]))
            break
    for d in lead_dists:
        lx = lane[-1][0] + rx * d
        lz = lane[-1][2] + rz * d
        if ground.on_road(lx, lz):
            lane.append((lx, ground.height(lx, lz, lane[-1][1]), lz, lane[-1][3]))
            break

    entry, exit_ = nearest(lane[0]), nearest(lane[-1])

    # Determine pit box side relative to pit lane travel direction for LeftHandedPits.
    # In rF2 left-handed space, LEFT = (-rz, +rx), so dot(box - lane, LEFT) > 0
    # means boxes sit on driver's left (LeftHandedPits=1, side=-1).
    cross_sum = 0.0
    for bx, _by, bz, _byaw in boxes:
        near_l = min(lane, key=lambda lp: (lp[0] - bx) ** 2 + (lp[2] - bz) ** 2)
        cross_sum += rx * (bz - near_l[2]) - rz * (bx - near_l[0])
    side = -1 if cross_sum > 0.5 else 1

    # Garages sit directly at AC's verified AC_PIT_* spawn positions & headings.
    garages = list(boxes)
    layout_kind = (
        "parallel +%.1fm" % abs(lateral_used)
        if align >= PIT_PARALLEL_ALIGN and lateral_used != 0.0
        else ("on-road parallel" if align >= PIT_PARALLEL_ALIGN else "angled")
    )
    print("pit lane from AC: %d boxes (%s), entry at wp %d, exit at wp %d"
          % (len(boxes), layout_kind, entry, exit_))
    return {"entry": entry, "exit": exit_, "lane": lane,
            "boxes": boxes, "garages": garages, "side": side, "from_ac": True}


def build_pitlane(wps, ground):
    """Lay a pit lane alongside a stretch of the main path.

    AC's own pit dummies sit wherever that track put them, which need not be
    anywhere near the loop we generated, so the boxes are placed against our
    own pit lane instead. Everything is checked against the collidable
    surfaces, and the side with the most usable ground wins.
    """
    n = len(wps)
    run = max(8, min(24, n // 4))

    def lane_for(start, side):
        lane, boxes, garages = [], [], []
        for k in range(run + 1):
            i = (start + k) % n
            x, y, z, _half = wps[i]
            nx, _, nz, _ = wps[(i + 1) % n]
            fx, fz = nx - x, nz - z
            flen = math.hypot(fx, fz) or 1.0
            fx, fz = fx / flen, fz / flen
            px, pz = -fz * side, fx * side
            lx, lz = x + px * PIT_LANE_OFFSET, z + pz * PIT_LANE_OFFSET
            if not ground.on_road(lx, lz):
                return None
            lane.append((lx, ground.height(lx, lz, y), lz, math.atan2(fx, fz)))
            if 0 < k < run:
                bx = lx + px * PIT_BOX_OFFSET
                bz = lz + pz * PIT_BOX_OFFSET
                gx = bx + px * GARAGE_OFFSET
                gz = bz + pz * GARAGE_OFFSET
                if ground.on_road(bx, bz) and ground.on_road(gx, gz):
                    boxes.append((bx, ground.height(bx, bz, y), bz, math.atan2(fx, fz)))
                    garages.append((gx, ground.height(gx, gz, y), gz, math.atan2(fx, fz)))
        return lane, boxes, garages

    best = None
    for start in range(0, n, 2):
        for side in (1, -1):
            got = lane_for(start, side)
            if got and len(got[1]) >= 4:
                if best is None or len(got[1]) > len(best[1][1]):
                    best = (start, got, side)
    if best is None:
        return None
    start, (lane, boxes, garages), side = best
    print("pit lane: %d waypoints, %d boxes, side %s, from main wp %d"
          % (len(lane), len(boxes), "right" if side > 0 else "left", start))
    return {"entry": start, "exit": (start + run) % n, "lane": lane,
            "boxes": boxes, "garages": garages, "side": side}


def _filter_markers_near_slice(items, line_pts, max_dist=45.0, max_along=250.0):
    """Keep AC spawn markers that sit near the opening stretch of a sliced stage."""
    if not items or not line_pts:
        return []
    prefix = [line_pts[0]]
    acc = 0.0
    for i in range(1, len(line_pts)):
        acc += math.hypot(line_pts[i][0] - line_pts[i - 1][0],
                          line_pts[i][2] - line_pts[i - 1][2])
        prefix.append(line_pts[i])
        if acc >= max_along:
            break
    r2 = float(max_dist) ** 2
    kept = []
    for pos, yaw, name in items:
        d2 = min((pos[0] - p[0]) ** 2 + (pos[2] - p[2]) ** 2 for p in prefix)
        if d2 <= r2:
            kept.append((pos, yaw, name))
    return kept


def synthesize_slice_spawns(drivable_wps, wp_meta, ground, count=6):
    """Place clean on-road start grid and pit stalls at the start of a slice."""
    m = len(drivable_wps)
    if m < 4:
        return [], []
    cum = [0.0]
    for i in range(1, m):
        cum.append(cum[-1] + math.hypot(
            drivable_wps[i][0] - drivable_wps[i - 1][0],
            drivable_wps[i][2] - drivable_wps[i - 1][2],
        ))
    total_s = cum[-1]

    def _sample_at(target_s, lat_off=0.0):
        ts = max(0.0, min(total_s - 0.5, float(target_s)))
        idx = 0
        while idx < m - 2 and cum[idx + 1] < ts:
            idx += 1
        seg = cum[idx + 1] - cum[idx]
        t = (ts - cum[idx]) / seg if seg > 1e-6 else 0.0
        a, b = drivable_wps[idx], drivable_wps[idx + 1]
        x = a[0] + (b[0] - a[0]) * t
        y = a[1] + (b[1] - a[1]) * t
        z = a[2] + (b[2] - a[2]) * t
        fx, fz = b[0] - a[0], b[2] - a[2]
        fl = math.hypot(fx, fz) or 1.0
        fx, fz = fx / fl, fz / fl
        rx, rz = rf2_right_xz(fx, fz)
        px = x + rx * lat_off
        pz = z + rz * lat_off
        if lat_off != 0.0 and not ground.on_road(px, pz):
            px, pz = x, z
        py = ground.height(px, pz, y) + 0.05
        yaw = math.atan2(fx, fz)
        return (px, py, pz), yaw

    widths = [
        wp_meta[i]["road_l"] + wp_meta[i]["road_r"]
        for i in range(m) if cum[i] <= 110.0 and i < len(wp_meta)
    ]
    med_w = float(np.median(widths)) if widths else 6.0

    pit_step = 6.0
    pit_start_s = min(12.0, total_s * 0.05)
    pits = []
    for k in range(count):
        s_k = pit_start_s + k * pit_step
        if s_k >= total_s * 0.35:
            break
        pos, yaw = _sample_at(s_k, 0.0)
        pits.append((pos, yaw, "SLICE_PIT_%d" % k))

    last_pit_s = pit_start_s + max(0, len(pits) - 1) * pit_step
    starts = []
    if med_w >= 9.0:
        lat = min(2.0, med_w * 0.22)
        grid_back_s = last_pit_s + 10.0
        grid_front_s = min(total_s * 0.45, grid_back_s + (count - 1) * 4.5)
        for k in range(count):
            s_k = max(grid_back_s, grid_front_s - k * 4.5)
            side = -lat if (k % 2 == 0) else lat
            pos, yaw = _sample_at(s_k, side)
            starts.append((pos, yaw, "SLICE_START_%d" % k))
    else:
        grid_step = 7.0
        grid_back_s = last_pit_s + 10.0
        grid_front_s = min(total_s * 0.45, grid_back_s + (count - 1) * grid_step)
        for k in range(count):
            s_k = max(grid_back_s, grid_front_s - k * grid_step)
            pos, yaw = _sample_at(s_k, 0.0)
            starts.append((pos, yaw, "SLICE_START_%d" % k))

    return starts, pits


def build(track_dir, out_path, layout, narrow_mode=DEFAULT_NARROW_MODE,
          slice_spec=None):
    diagnostics = out_path + ".memory.log"
    with open(diagnostics, "w", encoding="utf-8") as f:
        f.write("AIW memory diagnostics | python=%s | pointer_bits=%d | %s\n" %
                (sys.version.split()[0], struct.calcsize("P") * 8,
                 _memory_status()))
    import convert_track
    # A real circuit is split across several model files; reading only the
    # first picks up whichever happens to sort first, often a prop file.
    paths, layout_root, _warn = convert_track.layout_files(track_dir, layout)
    placed = convert_track.placements(track_dir, layout)
    print("reading %d model files" % len(paths))
    # AC's own folder, wherever the track is. Three levels up from the track
    # is only right inside content\tracks; a track converted from anywhere
    # else (an extracted zip) lost AC's global surfaces.ini that way.
    import steam_paths
    surf = convert_track.load_surfaces(
        layout_root, steam_paths.AC_DIR, work_dir=os.path.dirname(os.path.abspath(out_path))
    )
    # As mesh names carry them: without the digit some tracks write into the
    # key (convert_track.key_stem).
    valid = {convert_track.key_stem(key) for key, info in surf.items()
             if info["valid"]} - {""}
    paved_keys = paved_surface_keys(surf, convert_track.key_stem)
    known_keys = (
        {convert_track.key_stem(key) for key in surf}
        | set(convert_track.SURFACE_MAP.keys())
    ) - {""}
    print("drivable surface keys: %s (paved: %s)"
          % (", ".join(sorted(valid)), ", ".join(sorted(paved_keys))))
    starts, pits, hotlaps = [], [], []
    ab_finish_l, ab_finish_r = None, None
    road, paved_road, solid = TriangleBuffer(), TriangleBuffer(), TriangleBuffer()
    unmatched_road = TriangleBuffer()
    for path in paths:
        _memory_log(diagnostics, "model collection start",
                    "file=%s bytes=%d" % (os.path.basename(path),
                                           os.path.getsize(path)))
        # Peek headers first (geometry=False) so pure visual KN5 files (trees,
        # bushes, ocean, cars, signs) are never unpacked into vertex arrays.
        k_hdr = KN5(path, geometry=False, placement=placed.get(path))
        has_phys = False
        hl = []
        for n_hdr in k_hdr.walk():
            if n_hdr.type == 1 and n_hdr.matrix:
                if n_hdr.name.startswith("AC_START"):
                    m = world_matrix(n_hdr)
                    starts.append(((m[12], m[13], m[14]), yaw_of(m), n_hdr.name))
                elif n_hdr.name.startswith("AC_PIT"):
                    m = world_matrix(n_hdr)
                    pits.append(((m[12], m[13], m[14]), yaw_of(m), n_hdr.name))
                elif n_hdr.name.startswith("AC_HOTLAP_START"):
                    m = world_matrix(n_hdr)
                    hl.append(((m[12], m[13], m[14]), yaw_of(m), n_hdr.name))
                elif n_hdr.name == "AC_AB_FINISH_L" and ab_finish_l is None:
                    m = world_matrix(n_hdr)
                    ab_finish_l = (m[12], m[13], m[14])
                elif n_hdr.name == "AC_AB_FINISH_R" and ab_finish_r is None:
                    m = world_matrix(n_hdr)
                    ab_finish_r = (m[12], m[13], m[14])
            elif n_hdr.type in (2, 3) and n_hdr.vertex_count and n_hdr.name[:1].isdigit():
                has_phys = True
        hotlaps += hl
        del k_hdr
        solid_before, road_before = len(solid), len(road)
        if has_phys:
            k = KN5(path, geometry=True, placement=placed.get(path))
            collect(k, valid, road, solid,
                    unmatched_road=unmatched_road, known_keys=known_keys)
            if paved_keys != valid:
                collect(k, paved_keys, paved_road, TriangleBuffer())
            del k
            gc.collect()
        _memory_log(
            diagnostics, "model collection complete",
            "file=%s solid_triangles=%d road_triangles=%d" %
            (os.path.basename(path), len(solid) - solid_before,
             len(road) - road_before))
    if len(paved_road) == 0 and len(unmatched_road) > 0:
        paved_road = unmatched_road
        if len(road) == 0:
            road = unmatched_road
        else:
            road.data.extend(unmatched_road.data)
        print("using unmatched physical non-wall mesh(es) as paved road (%d tris)"
              % len(unmatched_road))
    del unmatched_road
    starts.sort(key=_marker_sort_key)
    pits.sort(key=_marker_sort_key)
    hotlaps.sort(key=_marker_sort_key)
    starts = deduplicate_markers(starts)
    pits = deduplicate_markers(pits)
    hotlaps = deduplicate_markers(hotlaps)

    # Mirror once, here, so the grid, pit lane, widths and sector polys are all
    # built in the same space the meshes are exported into.
    starts = [(mirror_pos(p), mirror_yaw(y), n) for p, y, n in starts]
    pits = [(mirror_pos(p), mirror_yaw(y), n) for p, y, n in pits]
    hotlaps = [(mirror_pos(p), mirror_yaw(y), n) for p, y, n in hotlaps]

    if not road:
        raise SystemExit("no ROAD meshes found, cannot fit a path")

    corridor_road = paved_road if len(paved_road) else road
    ac_fast_data = None
    slice_marker_along = 250.0
    if slice_spec is not None and slice_spec.get("ai_pts_ac"):
        ac_line = [mirror_pos(tuple(p)) for p in slice_spec["ai_pts_ac"]]
        slice_marker_along = 250.0 + float(slice_spec.get("pre_start_m", 0.0) or 0.0)
        starts = _filter_markers_near_slice(starts, ac_line, max_along=slice_marker_along)
        pits = _filter_markers_near_slice(pits, ac_line, max_along=slice_marker_along)
        hotlaps = _filter_markers_near_slice(hotlaps, ac_line, max_along=slice_marker_along)
    else:
        ac_fast_raw = read_fast_lane_full(layout_root)
        if ac_fast_raw and ac_fast_raw["pts"]:
            ac_line = [mirror_pos(p) for p in ac_fast_raw["pts"]]
            ac_fast_data = {
                "pts": ac_line,
                "side_l": ac_fast_raw["side_l"],
                "side_r": ac_fast_raw["side_r"],
                "speed": ac_fast_raw["speed"],
            }
        else:
            ac_line = []

    if not starts and slice_spec is None:
        starts, fb_src = fallback_grid_starts(starts, pits=pits, hotlaps=hotlaps)
        if fb_src:
            print("no AC_START markers found; using %d %s marker(s) as starting grid"
                  % (len(starts), fb_src))

    pit_ai_pts = [mirror_pos(p) for p in read_pit_lane(layout_root)]
    if slice_spec is not None and pit_ai_pts and ac_line:
        pit_prefix = [ac_line[0]]
        acc_p = 0.0
        for pi in range(1, len(ac_line)):
            acc_p += math.hypot(ac_line[pi][0] - ac_line[pi - 1][0],
                                ac_line[pi][2] - ac_line[pi - 1][2])
            pit_prefix.append(ac_line[pi])
            if acc_p >= slice_marker_along + 100.0:
                break
        p0 = pit_ai_pts[0]
        near_pit = min((p0[0] - q[0]) ** 2 + (p0[2] - q[2]) ** 2 for q in pit_prefix)
        if near_pit > 60.0 ** 2:
            pit_ai_pts = []
    if ac_line:
        guide_pts = ac_line
        grid = None
    else:
        loop, grid = fit_loop(road, seed=starts[0][0] if starts else None,
                              diagnostics=diagnostics)
        guide_pts = [(p[0], p[1], p[2]) for p in loop]
        if hasattr(grid, "dist"):
            del grid.dist

    # Include start/pit marker coordinates in corridor filter so pit-box height
    # probes work even if pits sit >40 m off the racing line.
    tail_pts = None
    if slice_spec is not None and slice_spec.get("tail_pts_ac"):
        tail_pts = [mirror_pos(tuple(p)) for p in slice_spec["tail_pts_ac"]]
    corridor_filter = (
        list(guide_pts)
        + (list(tail_pts) if tail_pts else [])
        + list(pit_ai_pts)
        + [p for p, _y, _nm in starts]
        + [p for p, _y, _nm in pits]
    )
    road_probe = SurfaceProbe(corridor_road, cell=8.0, corridor_pts=corridor_filter, corridor_pad=45.0)
    probe = SurfaceProbe(solid, cell=8.0, corridor_pts=corridor_filter, corridor_pad=45.0)
    wall_probe = WallProbe(solid, cell=8.0, corridor_pts=corridor_filter, corridor_pad=45.0)
    # Keep drivable probe for pit checks when RoadGrid was skipped
    pit_road_probe = (
        road_probe if corridor_road is road
        else SurfaceProbe(road, cell=8.0, corridor_pts=corridor_filter, corridor_pad=45.0)
    )
    del road
    del paved_road
    del solid
    gc.collect()

    narrow_mode = str(narrow_mode or DEFAULT_NARROW_MODE).strip().lower()
    if narrow_mode not in VALID_NARROW_MODES:
        raise ValueError("narrow_mode must be one of %s, got %r"
                         % (", ".join(VALID_NARROW_MODES), narrow_mode))
    narrow_info = (
        analyze_track_narrowness(
            guide_pts, road_probe, all_road_probe=pit_road_probe,
            wall_probe=wall_probe,
        )
        if narrow_mode != "off" else None
    )
    narrow_active = (
        narrow_mode == "on"
        or (narrow_mode == "auto" and narrow_info is not None and narrow_info["is_narrow"])
    )
    eff_spacing = narrow_info["spacing"] if (narrow_active and narrow_info is not None) else SPACING
    eff_lane_spacing = (
        round(min(LANE_SPACING, max(1.6, narrow_info["med_width"] * 0.35)), 2)
        if (narrow_active and narrow_info is not None) else LANE_SPACING
    )
    if narrow_active and narrow_info is not None:
        print("narrow-track AIW mode active (%s): med_width=%.2f m, max_turn=%.1f deg "
              "-> spacing=%.2f m, LaneSpacing=%.2f m"
              % (narrow_mode, narrow_info["med_width"], narrow_info["max_turn_deg"],
                 eff_spacing, eff_lane_spacing))

    is_last_slice = (
        slice_spec is None
        or int(slice_spec.get("slice_index", 0)) >= int(slice_spec.get("slice_count", 0))
    )
    show_finish_line = bool(slice_spec is not None and not is_last_slice)
    ac_finish_pos = None
    if is_last_slice and ab_finish_l is not None and ab_finish_r is not None:
        fl_m = mirror_pos(ab_finish_l)
        fr_m = mirror_pos(ab_finish_r)
        ac_finish_pos = (
            0.5 * (fl_m[0] + fr_m[0]),
            0.5 * (fl_m[1] + fr_m[1]),
            0.5 * (fl_m[2] + fr_m[2]),
        )

    end_barrier_pose = {}
    wps, wp_meta, length, is_open = build_track_waypoints(
        guide_pts, road_probe, probe, wall_probe, spacing=eff_spacing,
        all_road_probe=pit_road_probe, narrow=narrow_active,
        ac_fast_data=ac_fast_data,
        tail_pts=tail_pts, end_barrier_out=end_barrier_pose,
        ac_finish_pos=ac_finish_pos, show_finish_line=show_finish_line,
        force_open=(slice_spec is not None),
    )

    if grid is None:
        ground = ProbeGround(pit_road_probe, probe)
    else:
        ground = grid
        ground.probe = probe

    if ac_line:
        on = sum(1 for x, _y, z, _h in wps if ground.on_road(x, z))
        print("using AC's racing line (%s): %d points -> %d waypoints, %.0f m, "
              "%d on road" % ("open stage" if is_open else "closed circuit",
                              len(ac_line), len(wps), length, on))

    drivable_wps = [wps[i] for i in range(len(wps)) if not wp_meta[i].get("is_return")]
    drivable_len = 0.0
    for i in range(1, len(drivable_wps)):
        drivable_len += math.hypot(
            drivable_wps[i][0] - drivable_wps[i - 1][0],
            drivable_wps[i][2] - drivable_wps[i - 1][2],
        )

    if slice_spec is not None and (not starts or len(pits) < 4):
        syn_starts, syn_pits = synthesize_slice_spawns(drivable_wps, wp_meta, ground, count=6)
        if not starts and syn_starts:
            starts = syn_starts
            print("slice %d/%d: synthesized %d on-road grid spot(s)"
                  % (slice_spec.get("slice_index", 0), slice_spec.get("slice_count", 0),
                     len(starts)))
        if len(pits) < 4 and syn_pits:
            pits = syn_pits
            print("slice %d/%d: synthesized %d on-road pit stall(s)"
                  % (slice_spec.get("slice_index", 0), slice_spec.get("slice_count", 0),
                     len(pits)))
    elif not starts:
        starts, fb_src = fallback_grid_starts(starts, wps=wps)
        if fb_src:
            print("no AC_START/AC_PIT/AC_HOTLAP_START markers found; "
                  "synthesized %d grid spot(s) from waypoints" % len(starts))
    n = len(wps)
    print("grid %d, pits %d" % (len(starts), len(pits)))
    print("path %d waypoints, %.1f m around" % (n, length))

    # AC's start and pit markers sit at the centre of a marker box, typically a
    # couple of metres up, so cars spawn in mid air and fall. Drop each one onto
    # the surface directly underneath it -- the first one down, not the cell's
    # average, which on stacked ground lies between the layers.
    def on_ground(items):
        out = []
        for pos, yaw, name in items:
            y = pos[1]
            h = probe.below(pos[0], pos[1], pos[2])
            if h is not None:
                y = h + 0.05
            out.append(((pos[0], y, pos[2]), yaw, name))
        return out

    before = starts[0][0][1] if starts else 0.0
    starts = on_ground(starts)
    starts = normalize_start_grid_order(starts, wps)
    pits = on_ground(pits)
    if starts:
        print("grid height %.2f -> %.2f (dropped onto the surface)"
              % (before, starts[0][0][1]))

    pl = (
        pitlane_from_ac(
            pits, wps, ground, pit_ai_pts=pit_ai_pts,
            wall_probe=wall_probe, is_open=is_open,
        )
        or build_pitlane(wps, ground)
    )
    del wall_probe
    if pl:
        pit_boxes, pit_garages = pl["boxes"], pl["garages"]
    else:
        print("!! no pit lane could be placed, falling back to AC pit dummies")
        pit_boxes = [(p[0], p[1], p[2], y) for p, y, _nm in (pits or starts)][:MAX_PIT_SPOTS]
        pit_garages = pit_boxes
    if GARAGES_AT_GRID and starts:
        pit_garages = [(p[0], p[1], p[2], y)
                       for p, y, _nm in (starts[i % len(starts)]
                                         for i in range(len(pit_boxes)))]
        print("garages: at AC's start spots (%d)" % len(starts))
    elif pl and pl.get("from_bay"):
        print("garages: in off-track pit bay (%d)" % len(pit_garages))
    elif pl and pl.get("from_ac"):
        print("garages: at AC's pit stalls (%d)" % len(pit_garages))
    elif pits:
        print("garages: at AC's pit dummies (%d)" % len(pit_garages))
    elif starts:
        # Synthesized pit lane with no AC_PIT markers: spawn at start spots so
        # Practice/Qualifying never land in an invented off-track corner.
        pit_garages = [(p[0], p[1], p[2], y)
                       for p, y, _nm in (starts[i % len(starts)]
                                         for i in range(len(pit_boxes)))]
        print("garages: at AC's start spots (no AC_PIT markers)")
    pit_teams = assign_pit_team_garages(pit_boxes, pit_garages)
    total_wp = len(wps) + (len(pl["lane"]) + 2 * len(pit_teams) if pl else 0)
    path_offsets, start_wp = start_grid_path_offsets(
        wps, starts, wp_meta=wp_meta, narrow=narrow_active,
        lane_spacing=eff_lane_spacing,
    )

    L = []
    a = L.append
    a("//[[gMa1.002f (c)2015    ]] [[ generated from Assetto Corsa ]]")
    a("[Features]")
    a("pitlanes=%d" % (1 if pl else 0))
    a("startinggrid=%d" % max(1, len(starts)))
    a("pitspots=%d" % max(1, len(pit_teams)))
    a("garagespots=3")
    a("auxspots=0")
    a("acceptabledriverlinenoise=0.500000")
    a("StartingStretch=40.000000")
    drivable_drive_pts = []
    for i in range(len(wps)):
        if wp_meta[i].get("is_return"):
            continue
        wx, wy, wz, _wh = wps[i]
        wm = wp_meta[i]
        px, _py, pz = wm["perp"]
        dl = wm["dry_lat"]
        drivable_drive_pts.append((wx + px * dl, wy, wz + pz * dl))
    lap_time = estimate_lap_time(
        drivable_drive_pts, closed=(not is_open), narrow=narrow_active,
    )
    for pname in ("FASTEST", "LEFT", "RIGHT"):
        a("definepath=%s" % pname)
        a("pathtime=%.4f" % lap_time)
    a("")

    def spots(tag, items):
        a("[%s]" % tag)
        for i, (pos, yaw, _name) in enumerate(items):
            a("GridIndex=%d" % i)
            a("Pos=(%.3f,%.3f,%.3f)" % pos)
            a("Ori=(0.000,%.3f,0.000)" % face_out(yaw))
        a("")

    spots("GRID", starts)
    spots("ALTGRID", starts)
    spots("TELEPORT", starts)

    # Every car needs a pit box and a garage on a real pit lane. Without them
    # rF2 red flags the whole field for "Exiting Pits Under Red" and aborts on
    # entering the world. rF2 supports 3 garage spots per team (garagespots=3).
    a("[PITS]")
    for i, ((bx, by, bz, byaw), gar_slots) in enumerate(pit_teams):
        a("TeamIndex=%d" % i)
        a("PitPos=(%.3f,%.3f,%.3f)" % (bx, by, bz))
        a("PitOri=(0.000,%.3f,0.000)" % face_out(byaw))
        for gslot, (gx, gy, gz, gyaw) in enumerate(gar_slots):
            a("GarPos=(%d,%.3f,%.3f,%.3f)" % (gslot, gx, gy, gz))
            a("GarOri=(%d,0.000,%.3f,0.000)" % (gslot, face_out(gyaw)))
    a("")

    if is_open and end_barrier_pose and end_barrier_pose.get("s_finish", 0.0) > 30.0:
        s_fin = float(end_barrier_pose["s_finish"])
        fuel_ref_len = s_fin
        s_grid0 = 0.0
        if starts:
            g0_idx = _nearest_main_wp(starts[0][0], wps)
            acc_g = 0.0
            for gi in range(1, min(g0_idx + 1, len(wps))):
                acc_g += math.hypot(wps[gi][0] - wps[gi - 1][0], wps[gi][2] - wps[gi - 1][2])
            if acc_g < s_fin - 60.0:
                s_grid0 = acc_g
        race_span = max(30.0, s_fin - s_grid0)
        sec1_len = s_grid0 + race_span / SECTORS
        sec2_len = s_grid0 + race_span * 2 / SECTORS
    else:
        fuel_ref_len = length
        sector_span = drivable_len if (is_open and drivable_len > 10.0) else length
        sec1_len = sector_span / SECTORS
        sec2_len = sector_span * 2 / SECTORS

    a("[Waypoint]")
    a("trackstate=4507")
    a("drivinglines=1")
    a("autogengridf=(0.0,11.00)")
    a("autogenaltgridf=(1.0,8.00)")
    a("number_waypoints=%d" % total_wp)
    a("teleportwp=(%d)" % start_wp)
    if pl:
        a("pitlanepaths=(1,1)")
    a("lap_length=%.6f" % length)
    a("sector_1_length=%.6f" % sec1_len)
    a("sector_2_length=%.6f" % sec2_len)
    a("LeftHandedPits=%d" % (1 if pl and pl["side"] < 0 else 0))
    # Stock rF2 AIWs scale FuelUse linearly with lap length (~15-16.4/m on
    # Joesville/LochDrummond). Omitting FuelUse on 12+ km tracks starves AI
    # cars of fuel before the end of lap 1.
    a("FuelUse=%.6f" % max(10000.0, fuel_ref_len * 15.5))
    a("AIBrakingStiffness=(0.8500,0.8500,0.8000)")
    a("slowwhenpushed=1.00")
    a("LaneSpacing=%.2f" % eff_lane_spacing)
    a("WorstAdjust=(0.8000)")
    a("MidAdjust=(0.9800)")
    a("BestAdjust=(1.1600)")
    a("AIRange=(0.1000)")
    a("AISpec=(0.0000,0.0000,1.0000,0.0000)")

    # Precompute 3D path points for FASTEST/LEFT/RIGHT so wp_oriantation uses
    # each path's true forward tangent (face_out(atan2(fx, fz))) and road pitch/roll.
    path_3d = [[], [], []]
    for i in range(n):
        x, y, z, _h = wps[i]
        px, py, pz = wp_meta[i]["perp"]
        for pi in (0, 1, 2):
            off = path_offsets[i][pi]
            path_3d[pi].append((x + px * off, y + py * off, z + pz * off))

    main_scores = []
    sector_first_idx = {}
    dist = 0.0
    for i in range(n):
        x, y, z, _half = wps[i]
        nx, _, nz, _ = wps[(i + 1) % n]
        wm = wp_meta[i]
        px, py, pz = wm["perp"]
        nxn, nyn, nzn = wm["normal"]
        roll = -math.asin(max(-0.3, min(0.3, py)))

        a("wp_pos=(%.4f,%.4f,%.4f)" % (x, y, z))
        a("wp_perp=(%.4f,%.4f,%.4f)" % (px, py, pz))
        a("wp_normal=(%.4f,%.4f,%.4f)" % (nxn, nyn, nzn))
        # rF2 wants three driving lines per waypoint: 0=FASTEST, 1=LEFT, 2=RIGHT.
        for pi in (0, 1, 2):
            off = path_offsets[i][pi]
            pa = path_3d[pi][(i - 1) % n]
            pb = path_3d[pi][(i + 1) % n]
            tfx, tfy, tfz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
            tfl = math.hypot(tfx, tfz) or 1.0
            pyaw = face_out(math.atan2(tfx, tfz))
            ppitch = -math.atan2(tfy, tfl)
            a("wp_pathinfo2=(%d,%.4f,-1.0000,-1.0000)" % (pi, off))
            a("wp_oriantation=(%d,%.4f,%.4f,%.4f)" % (pi, ppitch, pyaw, roll))
            a("wp_pathflags=(%d,0)" % pi)
        a("wp_width=(%.3f,%.3f,%.3f,%.3f)" %
          (wm["road_l"], wm["road_r"], wm["far_l"], wm["far_r"]))
        a("wp_dwidth=(%.3f,%.3f,0.000,0.000)" % (wm["coll_l"], wm["coll_r"]))
        a("wp_lockedAlpha=(0)")
        a("wp_test_speed=(%.6f)" % wm.get("test_speed", 25.0))
        a("wp_reverb=(0)")
        if dist < sec1_len:
            sector = 0
        elif dist < sec2_len:
            sector = 1
        else:
            sector = 2
        if sector not in sector_first_idx:
            sector_first_idx[sector] = i
        main_scores.append((sector, dist))
        a("wp_score=(%d,%.3f)" % (sector, dist))
        a("wp_wpse=(0,0)")
        a("wp_branchID=(0)")
        a("wp_bitfields=(0)")
        a("wp_pitlane=(%d)" % (1 if pl and i == pl["entry"] else 0))
        if pl and i == pl["entry"]:
            a("WP_PTRS=(%d,%d,%d,0)" % ((i - 1) % n, (i + 1) % n, n))
        else:
            a("WP_PTRS=(%d,%d,-1,0)" % ((i - 1) % n, (i + 1) % n))
        dist += math.hypot(nx - x, nz - z)

    # pit lane, as branch 1: it leaves the main path at the entry waypoint and
    # rejoins it at the exit
    if pl:
        lane = pl["lane"]
        m = len(lane)
        for j, (x, y, z, yaw) in enumerate(lane):
            prev = pl["entry"] if j == 0 else n + j - 1
            nxt = pl["exit"] if j == m - 1 else n + j + 1
            if j < m - 1:
                nx_, ny_, nz_, _ = lane[j + 1]
            else:
                nx_, ny_, nz_, _ = wps[pl["exit"]]
            vx, vy, vz = nx_ - x, ny_ - y, nz_ - z
            if j < m - 1 and math.hypot(vx, vz) > 1e-3:
                tx_, tz_ = vx, vz
            elif j > 0 and math.hypot(x - lane[j - 1][0], z - lane[j - 1][2]) > 1e-3:
                tx_, tz_ = x - lane[j - 1][0], z - lane[j - 1][2]
            else:
                tx_, tz_ = math.sin(yaw), math.cos(yaw)
            px, pz = rf2_right_xz(tx_, tz_)
            lyaw = face_out(math.atan2(tx_, tz_))
            near_main = _nearest_main_wp((x, y, z), wps)
            p_sec, p_dist = main_scores[near_main]
            pit_lat = 0.8 if narrow_active else 1.5
            pit_w = 2.0 if narrow_active else 4.0
            pit_fw = 2.5 if narrow_active else 6.0
            a("wp_pos=(%.4f,%.4f,%.4f)" % (x, y, z))
            a("wp_perp=(%.4f,0.0000,%.4f)" % (px, pz))
            a("wp_normal=(0.0000,1.0000,0.0000)")
            for pi, off in ((0, 0.0), (1, -pit_lat), (2, pit_lat)):
                a("wp_pathinfo2=(%d,%.4f,-1.0000,-1.0000)" % (pi, off))
                a("wp_oriantation=(%d,0.0000,%.4f,0.0000)" % (pi, lyaw))
                a("wp_pathflags=(%d,0)" % pi)
            a("wp_width=(%.3f,%.3f,%.3f,%.3f)" % (pit_w, pit_w, pit_fw, pit_fw))
            a("wp_dwidth=(%.3f,%.3f,0.000,0.000)" % (pit_fw, pit_fw))
            a("wp_lockedAlpha=(0)")
            a("wp_test_speed=(-1.000000)")
            a("wp_reverb=(0)")
            a("wp_score=(%d,%.3f)" % (p_sec, p_dist))
            a("wp_wpse=(0,0)")
            a("wp_branchID=(1)")
            a("wp_bitfields=(0)")
            a("wp_pitlane=(1)")
            a("WP_PTRS=(%d,%d,%d,1)" % (prev, nxt, near_main))

        # Pit boxes need waypoints of their own, separate from the [PITS] list.
        # In rF2/gMotor2, branch 0 is main track, branch 1 is pit lane, 2..105
        # are grid spots, and pit box stubs start at branchID 106 so they never
        # collide with the main track or pit lane branches.
        base = n + m
        for bi, ((bx, by, bz, byaw), _gar_slots) in enumerate(pit_teams):
            near = min(range(m), key=lambda j: (lane[j][0] - bx) ** 2
                                               + (lane[j][2] - bz) ** 2
                                               + 9.0 * (lane[j][1] - by) ** 2)
            lane_idx = n + near
            appr = base + bi * 2
            box = appr + 1
            bid = 106 + bi
            near_main = _nearest_main_wp((bx, by, bz), wps)
            b_sec, b_dist = main_scores[near_main]
            pit_box_w = 1.8 if narrow_active else 3.0
            ax = (lane[near][0] + bx) / 2.0
            az = (lane[near][2] + bz) / 2.0
            for idx, (px_, py_, pz_, ptrs) in (
                    (appr, (ax, by, az, (lane_idx, box))),
                    (box, (bx, by, bz, (appr, box)))):
                px, pz = rf2_right_xz(math.sin(byaw), math.cos(byaw))
                a("wp_pos=(%.4f,%.4f,%.4f)" % (px_, py_, pz_))
                a("wp_perp=(%.4f,0.0000,%.4f)" % (px, pz))
                a("wp_normal=(0.0000,1.0000,0.0000)")
                for pi in (0, 1, 2):
                    a("wp_pathinfo2=(%d,0.0000,-1.0000,-1.0000)" % pi)
                    a("wp_oriantation=(%d,0.0000,%.4f,0.0000)" % (pi, face_out(byaw)))
                    a("wp_pathflags=(%d,0)" % pi)
                a("wp_width=(%.3f,%.3f,%.3f,%.3f)" % (pit_box_w, pit_box_w, pit_box_w, pit_box_w))
                a("wp_dwidth=(%.3f,%.3f,0.000,0.000)" % (pit_box_w, pit_box_w))
                a("wp_lockedAlpha=(0)")
                a("wp_test_speed=(0.000000)")
                a("wp_reverb=(0)")
                a("wp_score=(%d,%.3f)" % (b_sec, b_dist))
                a("wp_wpse=(0,0)")
                a("wp_branchID=(%d)" % bid)
                a("wp_bitfields=(1)")
                a("wp_pitlane=(1)")
                a("WP_PTRS=(%d,%d,-1,%d)" % (ptrs[0], ptrs[1], bid))

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote %s" % out_path)
    out_dir = os.path.dirname(out_path)
    sector_gate_idx = dict(sector_first_idx)
    is_open_fin = bool(is_open and end_barrier_pose and "finish_wp_idx" in end_barrier_pose)
    if is_open_fin:
        sector_gate_idx[0] = int(end_barrier_pose["finish_wp_idx"])
    write_sector_polys(
        wps, os.path.join(out_dir, "sectors.json"),
        pl=pl, sector_indices=sector_gate_idx, is_open_finish=is_open_fin,
    )
    barrier_path = os.path.join(out_dir, "end_barrier.json")
    if is_open and end_barrier_pose:
        with open(barrier_path, "w", encoding="utf-8") as bf:
            json.dump(end_barrier_pose, bf, indent=1)
        print("wrote end-of-stage finish (%.0fm, visual=%s) & barrier (+%.0fm past finish) -> %s"
              % (end_barrier_pose["s_finish"],
                 "yes" if end_barrier_pose.get("show_finish_line") else "no",
                 end_barrier_pose["s_barrier"] - end_barrier_pose["s_finish"],
                 barrier_path))
    elif os.path.isfile(barrier_path):
        os.remove(barrier_path)
    return {"waypoints": n, "length": length, "drivable_length": drivable_len,
            "grid": len(starts), "pits": len(pits),
            "end_barrier": end_barrier_pose or None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("track_dir")
    ap.add_argument("out_path")
    ap.add_argument("--layout", default=None)
    ap.add_argument("--narrow-mode", choices=VALID_NARROW_MODES, default=DEFAULT_NARROW_MODE)
    ap.add_argument("--slice", default=None,
                    help="optional slice_spec.json from track_slice.plan_slices")
    args = ap.parse_args()
    slice_spec = None
    if args.slice:
        with open(args.slice, "r", encoding="utf-8") as sf:
            slice_spec = json.load(sf)
    build(args.track_dir, args.out_path, args.layout,
          narrow_mode=args.narrow_mode, slice_spec=slice_spec)
