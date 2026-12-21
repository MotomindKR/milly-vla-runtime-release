"""Joint order in Milly policy checkpoints."""

SINGLE_POLICY_JOINT_NAMES = (
    "joint_0",
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "gripper",
)

DUAL_POLICY_JOINT_NAMES = tuple(
    f"{side}/{name}" for side in ("left", "right") for name in SINGLE_POLICY_JOINT_NAMES
)
