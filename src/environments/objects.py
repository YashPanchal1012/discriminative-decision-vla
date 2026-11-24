"""
Mesh-based tabletop objects and a spacing-aware placement sampler for MultiObjectLift.

Assets (src/environments/assets/):
  pen.xml       YCB 040_large_marker scan (CC-BY 4.0), original texture, 121 x 19 mm;
                hexagonal collision prism so it does not roll out of the jaws
  soda_can.xml  robosuite PickPlace can mesh and label (MIT), slimmed to 34 x 76 mm
"""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from robosuite.models.objects import MujocoXMLObject
from robosuite.utils import RandomizationError
from robosuite.utils.placement_samplers import ObjectPositionSampler

ASSET_DIR = Path(__file__).resolve().parent / "assets"

# Planar footprint used for spacing: a capsule = segment of half-length `half_len` along the object's
# local +Y axis, swept by `radius`. Cubes and cans are plain circles (half_len = 0).
Footprint = Tuple[float, float]  # (half_len, radius)


class PenObject(MujocoXMLObject):
    """Yellow pen lying flat; long axis is local +Y. Visual = marker scan, collision = hex prism."""

    FOOTPRINT: Footprint = (0.0605 - 0.0108, 0.0108)  # covers both the scan and the 21.5 mm-wide hex hull

    def __init__(self, name):
        super().__init__(
            str(ASSET_DIR / "pen.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=False,  # pen.xml already has its own visual geom
        )


class SodaCanObject(MujocoXMLObject):
    """Upright slim soda can."""

    FOOTPRINT: Footprint = (0.0, 0.017)

    def __init__(self, name):
        super().__init__(
            str(ASSET_DIR / "soda_can.xml"),
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,
        )


def _point_segment_dist(p, a, b) -> float:
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom < 1e-12 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _segments_intersect(a, b, c, d) -> bool:
    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return orient(a, b, c) * orient(a, b, d) < 0 and orient(c, d, a) * orient(c, d, b) < 0


def capsule_gap(c1, yaw1, fp1: Footprint, c2, yaw2, fp2: Footprint) -> float:
    """Edge-to-edge distance between two planar capsule footprints (negative = overlapping)."""
    def seg(c, yaw, half_len):
        axis = np.array([-np.sin(yaw), np.cos(yaw)])  # local +Y rotated by yaw
        return c - half_len * axis, c + half_len * axis
    a, b = seg(np.asarray(c1, float), yaw1, fp1[0])
    c, d = seg(np.asarray(c2, float), yaw2, fp2[0])
    if _segments_intersect(a, b, c, d):
        core = 0.0
    else:
        core = min(_point_segment_dist(a, c, d), _point_segment_dist(b, c, d),
                   _point_segment_dist(c, a, b), _point_segment_dist(d, a, b))
    return core - fp1[1] - fp2[1]


class SpacedSectorSampler(ObjectPositionSampler):
    """
    Samples all objects inside a polar sector around the robot base (uniform by area, random yaw) and
    rejects any layout where two footprints are closer than `min_gap` edge-to-edge, so the open jaws
    can descend on one object without striking its neighbours. Whole layouts are resampled on failure.
    """

    def __init__(
        self,
        name,
        mujoco_objects,
        footprints: Dict[str, Footprint],
        base_xy: Tuple[float, float],
        radius_range: Tuple[float, float],
        bearing_max_deg: float,
        min_x: float,
        min_gap: float,
        stand: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
        reference_pos=(0, 0, 0),
        z_offset=0.0,
        rng=None,
        max_layouts: int = 500,
        tries_per_object: int = 200,
    ):
        """`stand` = (radius, tab_radius, tab_half_angle_deg, clearance): keep-out outline around the base."""
        super().__init__(name, mujoco_objects=mujoco_objects, ensure_object_boundary_in_range=True,
                         ensure_valid_placement=True, reference_pos=reference_pos, z_offset=z_offset, rng=rng)
        self.footprints = footprints
        self.base_xy = np.asarray(base_xy, dtype=float)
        self.radius_range = radius_range
        self.bearing_max = np.radians(bearing_max_deg)
        self.min_x = min_x
        self.min_gap = min_gap
        self.stand_r, self.stand_tab_r, tab_deg, self.stand_clear = stand
        self.stand_tab_half = np.radians(tab_deg)
        self.max_layouts = max_layouts
        self.tries_per_object = tries_per_object

    def stand_gap(self, xy, yaw, fp: Footprint) -> float:
        """Smallest distance from the footprint's edge to the stand outline (sampled along the capsule core)."""
        axis = np.array([-np.sin(yaw), np.cos(yaw)])
        gap = np.inf
        for t in np.linspace(-1.0, 1.0, 9 if fp[0] > 0 else 1):
            d = np.asarray(xy, float) + t * fp[0] * axis - self.base_xy
            r, b = float(np.hypot(*d)), float(np.arctan2(d[1], d[0]))
            # The tab counts if any part of the footprint circle (not just its center) faces it.
            half_width = np.arcsin(min(1.0, (fp[1] + self.stand_clear) / max(r, 1e-6)))
            rim = self.stand_tab_r if abs(b) <= self.stand_tab_half + half_width else self.stand_r
            gap = min(gap, r - fp[1] - rim)
        return gap

    def _sample_center(self) -> np.ndarray:
        while True:
            r0, r1 = self.radius_range
            r = np.sqrt(self.rng.uniform(r0 ** 2, r1 ** 2))  # uniform by area
            b = self.rng.uniform(-self.bearing_max, self.bearing_max)
            xy = self.base_xy + r * np.array([np.cos(b), np.sin(b)])
            if xy[0] >= self.min_x:
                return xy

    def _try_layout(self):
        placed = []  # (name, xy, yaw)
        # Largest footprints first: they are the hardest to fit once the table fills up.
        order = sorted(self.mujoco_objects, key=lambda o: -sum(self.footprints[o.name]))
        for obj in order:
            fp = self.footprints[obj.name]
            for _ in range(self.tries_per_object):
                xy = self._sample_center()
                yaw = self.rng.uniform(-np.pi, np.pi)
                if self.stand_gap(xy, yaw, fp) < self.stand_clear:
                    continue
                if all(capsule_gap(xy, yaw, fp, pxy, pyaw, self.footprints[pn]) >= self.min_gap
                       for pn, pxy, pyaw in placed):
                    placed.append((obj.name, xy, yaw))
                    break
            else:
                return None
        return placed

    def sample(self, fixtures=None, reference=None, on_top=True):
        assert reference is None, "SpacedSectorSampler only samples on the table surface"
        placements = {} if fixtures is None else dict(fixtures)
        by_name = {o.name: o for o in self.mujoco_objects}
        for _ in range(self.max_layouts):
            layout = self._try_layout()
            if layout is None:
                continue
            for name, xy, yaw in layout:
                obj = by_name[name]
                z = self.reference_pos[2] + self.z_offset - (obj.bottom_offset[-1] if on_top else 0.0)
                quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])  # (w, x, y, z)
                placements[name] = ((float(xy[0]), float(xy[1]), float(z)), quat, obj)
            return placements
        raise RandomizationError(f"Cannot place {len(self.mujoco_objects)} objects with {self.min_gap*1000:.0f} mm gaps")
