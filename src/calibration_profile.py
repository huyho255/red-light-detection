"""Read the camera settings shared by the calibration dialog and pipeline."""

from .violation import Monitor

TUNING_FIELDS = (
    "min_s", "min_v", "min_ratio", "margin", "max_gap", "pwm_hold", "scene_breaks", "motion_guard",
)
GEOMETRY_FIELDS = ("stop_line", "light_roi", "direction", "vertical_lamps", *TUNING_FIELDS)


def camera_profile(config: dict) -> dict:
    Monitor(config)
    geometry = config.get("violation", config)
    detection = config.get("detection", config)
    if not isinstance(detection, dict):
        raise ValueError("detection must be a configuration object")
    profile = {name: geometry[name] for name in GEOMETRY_FIELDS if name in geometry}
    for name in ("approach_mode", "side_view"):
        value = detection.get(name, False)
        if type(value) is not bool:
            raise ValueError(f"{name} must be a boolean")
        profile[name] = value
    return profile
