"""Name-based mapping from source-dataset classes to the common schema (configs/label_schema.yaml)."""
from __future__ import annotations

import numpy as np

COMMON = ["floor", "sidewalk", "road", "stairs", "curb", "grass", "wall", "obstacle", "other",
          "alley", "tactile_paving", "crosswalk"]  # ids 9-11 added for AIHub 인도보행 (schema v2)
CID = {n: i for i, n in enumerate(COMMON)}
# alley = Korean shared lane without a sidewalk: pedestrians walk there, but cars do too.
WALKABLE_IDS = [CID["floor"], CID["sidewalk"], CID["alley"], CID["tactile_paving"]]
IGNORE = 255

# lower-case source class name (or first comma-separated alias, ADE20K style) → common
NAME_MAP = {
    # floor-like
    "floor": "floor", "flooring": "floor", "rug": "floor", "carpet": "floor", "path": "floor",
    "runway": "floor", "platform": "floor", "corridor": "floor",
    # sidewalk-like
    "sidewalk": "sidewalk", "pavement": "sidewalk", "crosswalk": "crosswalk",
    "construction--flat--sidewalk": "sidewalk", "construction--flat--pedestrian-area": "sidewalk",
    "construction--flat--curb-cut": "sidewalk",
    "construction--flat--crosswalk-plain": "crosswalk", "marking--discrete--crosswalk-zebra": "crosswalk",
    "marking-only--discrete--crosswalk-zebra": "crosswalk",
    "construction--flat--road-shoulder": "road", "construction--flat--parking-aisle": "road",
    "construction--flat--traffic-island": "curb",
    # road
    "road": "road", "route": "road", "dirt track": "road", "parking": "road", "rail track": "road",
    "construction--flat--road": "road", "construction--flat--parking": "road",
    "construction--flat--bike-lane": "road", "construction--flat--service-lane": "road",
    "construction--flat--rail-track": "road", "construction--flat--driveway": "road",
    # stairs
    "stairs": "stairs", "steps": "stairs", "stairway": "stairs", "staircase": "stairs", "step": "stairs",
    "escalator": "stairs",
    # curb
    "curb": "curb", "construction--barrier--curb": "curb",
    # grass / terrain
    "grass": "grass", "terrain": "grass", "earth": "grass", "ground": "grass", "field": "grass",
    "land": "grass", "sand": "grass", "nature--terrain": "grass", "nature--sand": "grass",
    # wall
    "wall": "wall", "building": "wall", "fence": "wall", "house": "wall", "door": "wall",
    "screen door": "wall", "railing": "wall", "bannister": "wall", "guard rail": "wall",
    "construction--structure--building": "wall", "construction--barrier--wall": "wall",
    "construction--barrier--fence": "wall", "construction--barrier--guard-rail": "wall",
    # obstacles
    "pole": "obstacle", "traffic light": "obstacle", "traffic sign": "obstacle", "person": "obstacle",
    "rider": "obstacle", "car": "obstacle", "truck": "obstacle", "bus": "obstacle", "train": "obstacle",
    "motorcycle": "obstacle", "bicycle": "obstacle", "chair": "obstacle", "table": "obstacle",
    "desk": "obstacle", "bench": "obstacle", "box": "obstacle", "column": "obstacle",
    "pillar": "obstacle", "pot": "obstacle", "plant": "obstacle", "trash can": "obstacle",
    "ashcan": "obstacle", "signboard": "obstacle", "bicycle rack": "obstacle", "bollard": "obstacle",
    "object--support--pole": "obstacle", "object--bench": "obstacle", "object--bike-rack": "obstacle",
    "object--trash-can": "obstacle", "object--fire-hydrant": "obstacle",
    "object--support--utility-pole": "obstacle", "object--traffic-sign--front": "obstacle",
    "human--person": "obstacle", "object--vehicle--car": "obstacle", "object--vehicle--bicycle": "obstacle",
    "object--vehicle--motorcycle": "obstacle", "construction--barrier--temporary": "obstacle",
    "object--sign--advertisement": "obstacle", "object--street-light": "obstacle",
    "vegetation": "other", "sky": "other", "ceiling": "other",
    # AIHub 인도보행 영상 — surface masking (22 classes)
    "background": "other",
    "sidewalk/blocks": "sidewalk", "sidewalk/cement": "sidewalk", "sidewalk/asphalt": "sidewalk",
    "sidewalk/urethane": "sidewalk", "sidewalk/other": "sidewalk", "sidewalk/soil_stone": "sidewalk",
    "sidewalk/damaged": "sidewalk",
    "alley/normal": "alley", "alley/speed_bump": "alley", "alley/damaged": "alley",
    "alley/crosswalk": "crosswalk", "roadway/crosswalk": "crosswalk",
    "roadway/normal": "road", "bike_lane": "road",
    "braille_guide_blocks/normal": "tactile_paving", "braille_guide_blocks/damaged": "tactile_paving",
    "caution_zone/manhole": "sidewalk", "caution_zone/grating": "sidewalk",
    "caution_zone/tree_zone": "grass", "caution_zone/stairs": "stairs",
    "caution_zone/repair_zone": "obstacle",
}


def map_name(name: str) -> int:
    n = name.lower().strip()
    if n in NAME_MAP:
        return CID[NAME_MAP[n]]
    first = n.split(",")[0].strip()  # ADE20K: "floor, flooring"
    if first in NAME_MAP:
        return CID[NAME_MAP[first]]
    for alias in n.split(","):
        a = alias.strip()
        if a in NAME_MAP:
            return CID[NAME_MAP[a]]
    if n.startswith("human--") or n.startswith("object--vehicle"):
        return CID["obstacle"]
    # Mapillary v2.0 paints lane markings as separate classes on top of the road surface
    if n.startswith(("marking--", "marking-only--")):
        return CID["road"]
    if n.startswith("construction--barrier--"):
        return CID["obstacle"]
    if n.startswith("object--"):
        return CID["obstacle"]
    return CID["other"]


def build_lut(id2label: dict, size: int = 256, unlabeled_ids=()) -> np.ndarray:
    lut = np.full(size, IGNORE, dtype=np.uint8)
    for i, name in id2label.items():
        lut[int(i)] = map_name(name)
    for u in unlabeled_ids:
        lut[u] = IGNORE
    return lut
