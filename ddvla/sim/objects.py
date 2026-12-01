"""
Mesh objects for the tabletop scene (assets in ddvla/sim/assets/objects/).

  pen.xml       YCB 040_large_marker scan (CC BY 4.0) with its original texture, 121 x 19 mm, and a
                hexagonal collision prism so it does not roll out of the jaws (log.md Challenge 47)
  soda_can.xml  robosuite PickPlace can mesh and label (MIT), slimmed to 34 x 76 mm to fit the jaws

The cubes are plain robosuite BoxObjects, created in scene.py.
"""
from pathlib import Path

from robosuite.models.objects import MujocoXMLObject

from .placement import Footprint

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "objects"


class PenObject(MujocoXMLObject):
    """Pen lying flat; long axis is local +Y. Visual = marker scan, collision = hex prism."""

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
