import unittest

from src.calibration_profile import TUNING_FIELDS, camera_profile


class CameraProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = {
            "stop_line": [[0.1, 0.5], [0.9, 0.5]], "direction": "up",
            "light_roi": [0.8, 0.05, 0.95, 0.3], "max_gap": 8,
            "motion_guard": True, "scene_breaks": [12],
        }

    def test_nested_profile_matches_flat_geometry_and_camera_modes(self) -> None:
        mode = {"approach_mode": True, "side_view": False}
        expected = {**self.geometry, **mode}
        self.assertEqual(camera_profile(expected), expected)
        self.assertEqual(camera_profile({"violation": self.geometry, "detection": mode}), expected)

    def test_textual_booleans_do_not_silently_enable_crop_mode(self) -> None:
        for name in ("approach_mode", "side_view"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                camera_profile({"violation": self.geometry, "detection": {name: "false"}})

    def test_invalid_detection_section_is_rejected_before_apply(self) -> None:
        with self.assertRaisesRegex(ValueError, "detection"):
            camera_profile({"violation": self.geometry, "detection": None})

    def test_all_camera_tuning_fields_survive_profile_extraction(self) -> None:
        tuning = {
            "min_s": 55, "min_v": 76, "min_ratio": 0.012, "margin": 0.007,
            "max_gap": 8, "pwm_hold": 2, "scene_breaks": [12], "motion_guard": True,
        }
        profile = camera_profile({
            **self.geometry, **tuning, "weights": "local-model.pt", "device": "cpu",
        })
        self.assertEqual(tuple(tuning), TUNING_FIELDS)
        self.assertEqual({key: profile[key] for key in TUNING_FIELDS}, tuning)
        self.assertNotIn("weights", profile)
        self.assertNotIn("device", profile)
