from __future__ import annotations

COMPMO_FPS = 20
COMPMO_RAW_JOINTS = 24
COMPMO_MODEL_JOINTS = 22
JOINT_DIM = 3
COMPMO_INPUT_DIM = COMPMO_MODEL_JOINTS * JOINT_DIM

# SMPL kinematic tree restricted to the first 22 joints.
SMPL_PARENTS_22 = (
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
)
