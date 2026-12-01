"""
Pinhole model of the overhead "birdview" camera: image pixels to tabletop coordinates and back.

The camera sits at (-0.2, 0, 3.0) m looking straight down with a 45 degree vertical field of view.
Pixels are projected onto the horizontal plane at the top face of a 4 cm cube (Z = 0.840 m), which is
where the grounding measures object centers (log.md Challenge 23).
"""
from typing import Tuple

import numpy as np

from ..config import CONFIG


class OverheadCamera:
    def __init__(self, width: int = 512, height: int = 512, cam_pos=(-0.2, 0.0, 3.0), plane_z: float = 0.840,
                 fovy: float = 45.0):
        self.width = int(width)
        self.height = int(height)
        self.cam_pos = np.asarray(cam_pos, dtype=float)
        self.plane_z = plane_z
        self.fovy = fovy
        self.focal_length = (height / 2.0) / np.tan(np.deg2rad(fovy / 2.0))
        self.dz = self.cam_pos[2] - plane_z

    def pixel_to_table(self, u: float, v: float) -> Tuple[float, float]:
        """Image pixel (u, v) to tabletop (X, Y) in world metres."""
        u_c = u - (self.width / 2.0)
        v_c = v - (self.height / 2.0)
        # '+' is correct because frames are flipped vertically on capture ([::-1]); with '-' X mirrors about
        # cam_pos[0] and every grasp lands 2 to 16 cm off target (log.md Challenge 41).
        world_x = self.cam_pos[0] + (v_c / self.focal_length) * self.dz
        world_y = self.cam_pos[1] + (u_c / self.focal_length) * self.dz
        return float(world_x), float(world_y)

    def table_to_pixel(self, x: float, y: float) -> Tuple[float, float]:
        """Inverse of pixel_to_table."""
        u = self.width / 2.0 + (y - self.cam_pos[1]) / self.dz * self.focal_length
        v = self.height / 2.0 + (x - self.cam_pos[0]) / self.dz * self.focal_length
        return float(u), float(v)

    def workspace_crop(self, margin_m: float = 0.02) -> Tuple[int, int, int, int]:
        """
        Pixel box (x1, y1, x2, y2) around the perception sector. The camera sees far more than the table,
        so objects are only 10 to 20 px wide in the full frame; grounding crops to this box and enlarges it.
        """
        bx, by = CONFIG.ROBOT_BASE_XY
        r_max = CONFIG.PERCEPTION_RADIUS_M[1]
        y_half = r_max * np.sin(np.radians(min(CONFIG.PERCEPTION_BEARING_MAX_DEG, 90.0)))
        u1, v1 = self.table_to_pixel(CONFIG.PERCEPTION_MIN_X - margin_m, by - y_half - margin_m)
        u2, v2 = self.table_to_pixel(bx + r_max + margin_m, by + y_half + margin_m)
        return (
            int(max(0, np.floor(min(u1, u2)))), int(max(0, np.floor(min(v1, v2)))),
            int(min(self.width, np.ceil(max(u1, u2)))), int(min(self.height, np.ceil(max(v1, v2)))),
        )
