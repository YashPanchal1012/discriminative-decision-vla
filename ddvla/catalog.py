"""
The five tabletop objects: the names the VLM must use, the color key for HSV grounding, the size used for
placement spacing, and the grasp height.

The pen keeps the name "yellow_pen" so older logs, the eval set and the test fixtures stay readable.
"""
from typing import Any, Dict, List

from .config import CONFIG

OBJECT_CATALOG: Dict[str, Dict[str, Any]] = {
    "red_cube":   {"color": "red",    "display": "red cube",   "half_extent": 0.020,  "grasp_z": CONFIG.ELEVATION_GRASP_CUBE},
    "green_cube": {"color": "green",  "display": "green cube", "half_extent": 0.020,  "grasp_z": CONFIG.ELEVATION_GRASP_CUBE},
    "blue_cube":  {"color": "blue",   "display": "blue cube",  "half_extent": 0.020,  "grasp_z": CONFIG.ELEVATION_GRASP_CUBE},
    "yellow_pen": {"color": "yellow", "display": "yellow pen", "half_extent": 0.0605, "grasp_z": CONFIG.ELEVATION_GRASP_PEN},  # 121 mm marker
    "soda_can":   {"color": "soda",   "display": "soda can",   "half_extent": 0.017,  "grasp_z": CONFIG.ELEVATION_GRASP_CAN},  # 34 mm can
}

OBJECT_NAMES: List[str] = list(OBJECT_CATALOG)


def display(obj: str) -> str:
    """'red_cube' -> 'red cube'."""
    return OBJECT_CATALOG[obj]["display"]


def color_of(obj: str) -> str:
    """'red_cube' -> 'red', the key the HSV and VLM grounding use."""
    return OBJECT_CATALOG[obj]["color"]
