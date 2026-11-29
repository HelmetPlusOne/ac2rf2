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
SPACING = 6.0         # metres between waypoints
SECTORS = 3
LANE_SPACING = 4.5
AI_BOUNDARY_MARGIN = -2.0
START_LANE_HOLD_DISTANCE = 30.0
START_LANE_BLEND_DISTANCE = 60.0
START_GRID_MARGIN_DISTANCE = 15.0
GARAGE_BACK = 6.0   # metres behind the pit box (unused for AC_PIT spawns)
# Spawn Practice/Qualifying at AC's verified AC_PIT spots when available
# (falling back to AC_START only when the track defines no usable pit stalls).
GARAGES_AT_GRID = False
PIT_PARALLEL_ALIGN = 0.7
PIT_PARALLEL_OFFSETS = (4.5, 3.5, 2.5)
PIT_ANGLED_OFFSETS = (7.0, 5.0, 3.5)
PIT_LEAD_DISTANCES = (8.0, 4.0)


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



def read_fast_lane(track_dir):
    """AC's own racing line, if the track ships one.

    Layout is a four int header then one record per point: position, distance
    along the lap, and an index. Tracks with no AI, such as drift pads, ship a
    stub of a few bytes and fall back to a generated loop.
    """
    path = os.path.join(track_dir, "ai", "fast_lane.ai")
    if not os.path.exists(path) or os.path.getsize(path) < 64:
        return []
    with open(path, "rb") as f:
        d = f.read()
    ver, count, _lap, _samples = struct.unpack_from("<4i", d, 0)
    if ver not in (7,) or count <= 0 or 16 + count * 20 > len(d):
        return []
    pts = []
    for i in range(count):
        x, y, z = struct.unpack_from("<3f", d, 16 + i * 20)
        pts.append((x, y, z))
    return pts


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


def collect(k, valid_keys=None, road=None, solid=None, hotlaps=None):
    """Split the model into spawn markers, collidable surfaces and drivable ones.

    Which surfaces count as drivable comes from AC's own surfaces file, where
    each one is flagged valid or not. Matching on the name "ROAD" only works on
    tracks that happen to use it; real circuits use names like ASPHNEW or RDOLD.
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
            m = world_matrix(n)
            for records in mesh_triangles(n, m):
                solid.extend(records)
                if drivable:
                    road.extend(records)

    starts.sort(key=_marker_sort_key)
    pits.sort(key=_marker_sort_key)
    if hotlaps is not None:
        hotlaps.sort(key=_marker_sort_key)
    return starts, pits, road, solid


class SurfaceProbe:
    """Exact surface heights straight below a point, every layer of them.

    RoadGrid keeps one averaged height per cell, which is right on a single
    layer of ground but not where surfaces stack: on ek_nagao the road at the
    start sits 20 m above a lower stretch of the mountain, the average landed
    halfway between, and the grid spawned the cars underground.
    """

    def __init__(self, tris):
        a = np.frombuffer(tris.data, dtype=np.float64).reshape((-1, 9))
        self.x1, self.z1, self.x2, self.z2, self.x3, self.z3 = (
            a[:, i] for i in range(6))
        self.y = a[:, 6:9]
        self.den = ((self.z2 - self.z3) * (self.x1 - self.x3)
                    + (self.x3 - self.x2) * (self.z1 - self.z3))
        self.minx = np.minimum(np.minimum(self.x1, self.x2), self.x3)
        self.maxx = np.maximum(np.maximum(self.x1, self.x2), self.x3)
        self.minz = np.minimum(np.minimum(self.z1, self.z2), self.z3)
        self.maxz = np.maximum(np.maximum(self.z1, self.z2), self.z3)

    def heights(self, x, z):
        k = np.nonzero((self.minx <= x) & (x <= self.maxx) & (self.minz <= z)
                       & (z <= self.maxz) & (np.abs(self.den) > 1e-9))[0]
        if not len(k):
            return []
        d = self.den[k]
        a = ((self.z2[k] - self.z3[k]) * (x - self.x3[k])
             + (self.x3[k] - self.x2[k]) * (z - self.z3[k])) / d
        b = ((self.z3[k] - self.z1[k]) * (x - self.x3[k])
             + (self.x1[k] - self.x3[k]) * (z - self.z3[k])) / d
        inside = (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6)
        ys = self.y[k]
        h = a * ys[:, 0] + b * ys[:, 1] + (1 - a - b) * ys[:, 2]
        return sorted(float(v) for v in h[inside])

    def below(self, x, y, z, reach=3.0):
        """The highest surface under (x, y, z), or None. AC's markers float a
        metre or so up; `reach` allows for one sitting slightly in the road."""
        hs = [h for h in self.heights(x, z) if h <= y + reach]
        return hs[-1] if hs else None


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


def start_grid_path_offsets(wps, starts):
    """Keep the alternate lines apart across the grid and its launch zone."""
    n = len(wps)
    if not n:
        return [], 0

    if not starts:
        return ([(-min(2.0, max(4.0, wp[3]) * 0.4),
                  min(2.0, max(4.0, wp[3]) * 0.4)) for wp in wps], 0)

    offsets = []
    start_indices = []
    for (sx, _sy, sz), _yaw, _name in starts:
        i = min(range(n), key=lambda j:
                (wps[j][0] - sx) ** 2 + (wps[j][2] - sz) ** 2)
        start_indices.append(i)
        x, _y, z, _half = wps[i]
        nx, _, nz, _ = wps[(i + 1) % n]
        fx, fz = nx - x, nz - z
        flen = math.hypot(fx, fz) or 1.0
        px, pz = -fz / flen, fx / flen
        offsets.append((sx - x) * px + (sz - z) * pz)

    negative = [offset for offset in offsets if offset < 0.0]
    positive = [offset for offset in offsets if offset > 0.0]
    nominal = LANE_SPACING * 0.5
    start_left = (min(sum(negative) / len(negative), -nominal)
                  if negative else -nominal)
    start_right = (max(sum(positive) / len(positive), nominal)
                   if positive else nominal)

    anchor = start_indices[0]
    distances = [0.0] * n
    for step in range(1, n):
        i = (anchor + step - 1) % n
        j = (anchor + step) % n
        distances[j] = distances[i] + math.hypot(
            wps[j][0] - wps[i][0], wps[j][2] - wps[i][2])

    track_length = distances[-1] + math.hypot(
        wps[anchor][0] - wps[(anchor - 1) % n][0],
        wps[anchor][2] - wps[(anchor - 1) % n][2])
    grid_distances = []
    for i in start_indices:
        distance = distances[i]
        if distance > track_length * 0.5:
            distance -= track_length
        grid_distances.append(distance)

    launch_start = min(grid_distances) - START_GRID_MARGIN_DISTANCE
    launch_end = max(grid_distances) + START_LANE_HOLD_DISTANCE
    left, right = [], []
    transition_end = launch_end + START_LANE_BLEND_DISTANCE
    for i, (_x, _y, _z, half) in enumerate(wps):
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
            t = (distance - launch_end) / START_LANE_BLEND_DISTANCE
            blend = t * t * (3.0 - 2.0 * t)

        width = max(4.0, half)
        clearance = max(0.0, min(width - 0.5, width * 0.9))
        normal = min(2.0, width * 0.4)
        left.append(max(-clearance, min(clearance,
                                        start_left * (1.0 - blend) - normal * blend)))
        right.append(max(-clearance, min(clearance,
                                         start_right * (1.0 - blend) + normal * blend)))

    print("start grid paths: %.2f m left, %.2f m right at wp %d; "
          "grid %.1f..%.1f m, launch hold %.0f m, blend over %.0f m"
          % (start_left, start_right, anchor, min(grid_distances),
             max(grid_distances), START_LANE_HOLD_DISTANCE,
             START_LANE_BLEND_DISTANCE))
    return list(zip(left, right)), anchor


def write_sector_polys(wps, path, pl=None):
    """Timing trigger planes in rF2 world space.

    rF2 looks for double-sided vertical collision planes literally named
    ``xfinish``, ``xsector1`` and ``xsector2`` spanning across the track (and
    across the adjacent pit lane on ``xfinish``) from below ground up to
    +15 m so car chassis collision boxes reliably pass through them to count
    laps and sector times.
    """
    n = len(wps)
    pit_lane = (pl.get("lane") if pl else None) or ()
    out = []
    for name, idx in (("xfinish", 0),
                      ("xsector1", n // 3),
                      ("xsector2", 2 * n // 3)):
        x, y, z, half = wps[idx]
        nx, _, nz, _ = wps[(idx + 1) % n]
        fx, fz = nx - x, nz - z
        flen = math.hypot(fx, fz) or 1.0
        fx, fz = fx / flen, fz / flen
        px, pz = -fz, fx
        left_w = max(20.0, half + 10.0)
        right_w = max(20.0, half + 10.0)
        if name == "xfinish" and pit_lane:
            for lx, _ly, lz, _lyaw in pit_lane:
                dx, dz = lx - x, lz - z
                along = abs(dx * fx + dz * fz)
                if along <= 30.0:
                    lat = dx * px + dz * pz
                    if lat < 0.0:
                        left_w = max(left_w, min(60.0, abs(lat) + 12.0))
                    else:
                        right_w = max(right_w, min(60.0, abs(lat) + 12.0))
        y0 = y - 3.0
        y1 = y + 15.0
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


def pitlane_from_ac(pits, wps, ground):
    """Build the pit lane and garages from AC's own AC_PIT_* spawn dummies.

    In AC, AC_PIT_* markers are already the exact obstacle-free spawn positions
    used for Practice and Qualifying. Using them directly for both PitPos and
    GarPos avoids pushing cars backward into pit buildings or neighbouring
    stalls. Parallel pit lanes (like Melbourne) offset the AI pit fast lane
    laterally toward the track when drivable tarmac fits; angled garages
    project forward along the box heading; narrow point-to-point stages where
    pits sit directly on the main road (like Targa Tas S01) keep the lane along
    the boxes without going off-road.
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

    def nearest(p):
        return min(range(len(wps)),
                   key=lambda i: (wps[i][0] - p[0]) ** 2 + (wps[i][2] - p[2]) ** 2)

    entry, exit_ = nearest(boxes[0]), nearest(boxes[-1])
    # Ensure the pit row runs in the same direction as the main track.
    nw = len(wps)
    if entry != exit_:
        if (exit_ - entry) % nw > nw // 2:
            boxes.reverse()
            entry, exit_ = nearest(boxes[0]), nearest(boxes[-1])
    else:
        w0 = wps[entry]
        w1 = wps[(entry + 1) % nw]
        tx, tz = w1[0] - w0[0], w1[2] - w0[2]
        if (boxes[-1][0] - boxes[0][0]) * tx + (boxes[-1][2] - boxes[0][2]) * tz < 0.0:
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
        mid_b = boxes[len(boxes) // 2]
        mid_w = wps[nearest(mid_b)]
        nx, nz = -rz, rx
        if nx * (mid_w[0] - mid_b[0]) + nz * (mid_w[2] - mid_b[2]) < 0.0:
            nx, nz = -nx, -nz
        chosen_off = 0.0
        for sign in (1.0, -1.0):
            found = False
            for off in PIT_PARALLEL_OFFSETS:
                ok = sum(
                    1 for bx, _by, bz, _byaw in boxes
                    if ground.on_road(bx + nx * sign * off, bz + nz * sign * off)
                )
                if ok >= math.ceil(0.75 * len(boxes)):
                    chosen_off = sign * off
                    found = True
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
    # cross(row_dir, lane->box): negative => boxes sit on left side (LeftHandedPits=1).
    cross_sum = 0.0
    for bx, _by, bz, _byaw in boxes:
        near_l = min(lane, key=lambda lp: (lp[0] - bx) ** 2 + (lp[2] - bz) ** 2)
        cross_sum += rx * (bz - near_l[2]) - rz * (bx - near_l[0])
    side = -1 if cross_sum < -0.5 else 1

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


def build(track_dir, out_path, layout):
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
    print("drivable surface keys: %s" % ", ".join(sorted(valid)))
    starts, pits, hotlaps = [], [], []
    road, solid = TriangleBuffer(), TriangleBuffer()
    for path in paths:
        _memory_log(diagnostics, "model collection start",
                    "file=%s bytes=%d" % (os.path.basename(path),
                                           os.path.getsize(path)))
        k = KN5(path, geometry=True, placement=placed.get(path))
        solid_before, road_before = len(solid), len(road)
        hl = []
        st, pt, _rd, _sd = collect(k, valid, road, solid, hotlaps=hl)
        starts += st
        pits += pt
        hotlaps += hl
        del k
        gc.collect()
        _memory_log(
            diagnostics, "model collection complete",
            "file=%s solid_triangles=%d road_triangles=%d" %
            (os.path.basename(path), len(solid) - solid_before,
             len(road) - road_before))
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

    if not starts:
        starts, fb_src = fallback_grid_starts(starts, pits=pits, hotlaps=hotlaps)
        if fb_src:
            print("no AC_START markers found; using %d %s marker(s) as starting grid"
                  % (len(starts), fb_src))

    if not road:
        raise SystemExit("no ROAD meshes found, cannot fit a path")

    ac_line = [mirror_pos(p) for p in read_fast_lane(layout_root)]
    if ac_line:
        pts, length = resample_line(ac_line, SPACING)
        grid = RoadGrid(road, diagnostics=diagnostics, label="road")
        dist = grid.clearance()
        grid.dist = dist
        wps = []
        for x, y, z in pts:
            gi = grid.gz(z) * grid.w + grid.gx(x)
            half = dist[gi] * grid.cell if 0 <= gi < len(dist) else 6.0
            wps.append((x, y, z, half))
        on = sum(1 for x, _y, z, _h in wps if grid.on_road(x, z))
        print("using AC's racing line: %d points -> %d waypoints, %.0f m, "
              "%d on road" % (len(ac_line), len(wps), length, on))
    else:
        loop, grid = fit_loop(road, seed=starts[0][0] if starts else None,
                              diagnostics=diagnostics)
        wps, length = resample(loop)
    if not starts:
        starts, fb_src = fallback_grid_starts(starts, wps=wps)
        if fb_src:
            print("no AC_START/AC_PIT/AC_HOTLAP_START markers found; "
                  "synthesized %d grid spot(s) from waypoints" % len(starts))
    n = len(wps)
    print("grid %d, pits %d, road triangles %d" % (len(starts), len(pits), len(road)))
    print("path %d waypoints, %.1f m around" % (n, length))

    # Keep road coverage for pit/garage checks; the all-surface data is only
    # needed by the exact height probe.
    if hasattr(grid, "dist"):
        del grid.dist
    if ac_line:
        del dist
    del road

    probe = SurfaceProbe(solid)
    ground = grid
    ground.probe = probe
    del solid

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
    pits = on_ground(pits)
    if starts:
        print("grid height %.2f -> %.2f (dropped onto the surface)"
              % (before, starts[0][0][1]))

    pl = pitlane_from_ac(pits, wps, ground) or build_pitlane(wps, ground)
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
    grid_path_offsets, start_wp = start_grid_path_offsets(wps, starts)

    L = []
    a = L.append
    a("//[[gMa1.002f (c)2015    ]] [[ generated from Assetto Corsa ]]")
    a("[Features]")
    a("pitlanes=%d" % (1 if pl else 0))
    a("startinggrid=%d" % max(1, len(starts)))
    a("pitspots=%d" % max(1, len(pit_teams)))
    a("garagespots=3")
    a("auxspots=0")
    a("acceptabledriverlinenoise=1.000000")
    a("StartingStretch=20.000000")
    for pname in ("FASTEST", "LEFT", "RIGHT"):
        a("definepath=%s" % pname)
        a("pathtime=%.4f" % (length / 25.0))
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
    a("sector_1_length=%.6f" % (length / SECTORS))
    a("sector_2_length=%.6f" % (length * 2 / SECTORS))
    a("LeftHandedPits=%d" % (1 if pl and pl["side"] < 0 else 0))
    a("AIBrakingStiffness=(1.0000,1.0000,0.9000)")
    a("LaneSpacing=%.2f" % LANE_SPACING)
    a("AIRange=(0.1000)")
    a("AISpec=(0.0000,0.0000,1.0000,0.0000)")

    dist = 0.0
    for i in range(n):
        x, y, z, half = wps[i]
        nx, _, nz, _ = wps[(i + 1) % n]
        fx, fz = nx - x, nz - z
        flen = math.hypot(fx, fz) or 1.0
        fx, fz = fx / flen, fz / flen
        # normal is up on a flat surface, perp is normal x forward
        px, pz = -fz, fx
        yaw = math.atan2(fx, fz)
        half = max(4.0, min(half, 15.0))

        a("wp_pos=(%.4f,%.4f,%.4f)" % (x, y, z))
        a("wp_perp=(%.4f,0.0000,%.4f)" % (px, pz))
        a("wp_normal=(0.0000,1.0000,0.0000)")
        # rF2 wants three driving lines per waypoint. With one it logs
        # "less than 3 paths defined" and patches in defaults.
        lane_left, lane_right = grid_path_offsets[i]
        for pi, off in ((0, 0.0), (1, lane_left), (2, lane_right)):
            a("wp_pathinfo2=(%d,%.4f,-1.0000,-1.0000)" % (pi, off))
            a("wp_oriantation=(%d,0.0000,%.4f,0.0000)" % (pi, yaw))
            a("wp_pathflags=(%d,0)" % pi)
        a("wp_width=(%.3f,%.3f,%.3f,%.3f)" %
          (half, half, half + AI_BOUNDARY_MARGIN, half + AI_BOUNDARY_MARGIN))
        a("wp_dwidth=(%.3f,%.3f,0.000,0.000)" %
          (half + AI_BOUNDARY_MARGIN, half + AI_BOUNDARY_MARGIN))
        a("wp_lockedAlpha=(0)")
        a("wp_test_speed=(25.000000)")
        a("wp_reverb=(0)")
        sector = min(SECTORS - 1, int(dist / (length / SECTORS)))
        a("wp_score=(%d,%.3f)" % (sector, dist))
        a("wp_wpse=(0,0)")
        a("wp_branchID=(0)")
        a("wp_bitfields=(0)")
        a("wp_pitlane=(%d)" % (1 if pl and i == pl["entry"] else 0))
        if pl and i == pl["entry"]:
            a("WP_PTRS=(%d,%d,%d,1)" % ((i - 1) % n, (i + 1) % n, n))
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
            # Derive pitlane perpendicular from actual lane tangent (not box yaw)
            # so pit gates always span across the lane even when AC_PIT boxes
            # are angled perpendicular to the pit lane.
            if j < m - 1 and math.hypot(vx, vz) > 1e-3:
                tx_, tz_ = vx, vz
            elif j > 0 and math.hypot(x - lane[j - 1][0], z - lane[j - 1][2]) > 1e-3:
                tx_, tz_ = x - lane[j - 1][0], z - lane[j - 1][2]
            else:
                tx_, tz_ = math.sin(yaw), math.cos(yaw)
            tlen = math.hypot(tx_, tz_) or 1.0
            px, pz = -tz_ / tlen, tx_ / tlen
            a("wp_pos=(%.4f,%.4f,%.4f)" % (x, y, z))
            a("wp_perp=(%.4f,0.0000,%.4f)" % (px, pz))
            a("wp_normal=(0.0000,1.0000,0.0000)")
            for pi, off in ((0, 0.0), (1, -1.5), (2, 1.5)):
                a("wp_pathinfo2=(%d,%.4f,-1.0000,-1.0000)" % (pi, off))
                a("wp_oriantation=(%d,0.0000,%.4f,0.0000)" % (pi, yaw))
                a("wp_pathflags=(%d,0)" % pi)
            a("wp_width=(4.000,4.000,6.000,6.000)")
            a("wp_dwidth=(6.000,6.000,0.000,0.000)")
            a("wp_lockedAlpha=(0)")
            a("wp_test_speed=(-1.000000)")
            a("wp_reverb=(0)")
            a("wp_score=(0,%.3f)" % (j * 5.0))
            a("wp_wpse=(0,0)")
            a("wp_branchID=(1)")
            a("wp_bitfields=(0)")
            a("wp_pitlane=(1)")
            a("WP_PTRS=(%d,%d,-1,0)" % (prev, nxt))

        # Pit boxes need waypoints of their own, separate from the [PITS] list.
        # Without them rF2 logs "No pit box waypoints found", cannot seat the
        # cars, and aborts. Each box is a two waypoint stub hanging off the
        # nearest pit lane point: an approach, then the box itself.
        base = n + m
        for bi, ((bx, by, bz, byaw), _gar_slots) in enumerate(pit_teams):
            near = min(range(m), key=lambda j: (lane[j][0] - bx) ** 2
                                               + (lane[j][2] - bz) ** 2)
            lane_idx = n + near
            appr = base + bi * 2
            box = appr + 1
            ax = (lane[near][0] + bx) / 2.0
            az = (lane[near][2] + bz) / 2.0
            for idx, (px_, py_, pz_, ptrs) in (
                    (appr, (ax, by, az, (lane_idx, box))),
                    (box, (bx, by, bz, (appr, box)))):
                fx, fz = math.sin(byaw), math.cos(byaw)
                a("wp_pos=(%.4f,%.4f,%.4f)" % (px_, py_, pz_))
                a("wp_perp=(%.4f,0.0000,%.4f)" % (-fz, fx))
                a("wp_normal=(0.0000,1.0000,0.0000)")
                for pi in (0, 1, 2):
                    a("wp_pathinfo2=(%d,0.0000,-1.0000,-1.0000)" % pi)
                    a("wp_oriantation=(%d,0.0000,%.4f,0.0000)" % (pi, byaw))
                    a("wp_pathflags=(%d,0)" % pi)
                a("wp_width=(3.000,3.000,3.000,3.000)")
                a("wp_dwidth=(3.000,3.000,0.000,0.000)")
                a("wp_lockedAlpha=(0)")
                a("wp_test_speed=(0.000000)")
                a("wp_reverb=(0)")
                a("wp_score=(0,0.000)")
                a("wp_wpse=(0,0)")
                a("wp_branchID=(%d)" % bi)
                a("wp_bitfields=(1)")
                a("wp_pitlane=(1)")
                a("WP_PTRS=(%d,%d,-1,%d)" % (ptrs[0], ptrs[1], bi))

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote %s" % out_path)
    write_sector_polys(wps, os.path.join(os.path.dirname(out_path), "sectors.json"), pl=pl)
    return {"waypoints": n, "length": length, "grid": len(starts), "pits": len(pits)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("track_dir")
    ap.add_argument("out_path")
    ap.add_argument("--layout", default=None)
    args = ap.parse_args()
    build(args.track_dir, args.out_path, args.layout)
