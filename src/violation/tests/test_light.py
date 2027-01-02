import unittest
import cv2
import numpy as np
from src.violation.traffic_light import TrafficLight
from .fixtures import CONFIG, frame, GREEN, RED


class ColorTest(unittest.TestCase):
    def test_four_colors(self):
        for color, expected in [
            (RED, "red"),
            (GREEN, "green"),
            ((0, 255, 255), "yellow"),
            ((0, 0, 24), "unknown"),
            ((255, 255, 255), "unknown"),
        ]:
            self.assertEqual(TrafficLight(CONFIG).read(frame(color=color).image), expected)

    def test_wrap(self):
        a = cv2.cvtColor(np.full((100, 100, 3), (179, 250, 240), np.uint8), cv2.COLOR_HSV2BGR)
        self.assertEqual(TrafficLight(CONFIG).read(a), "red")

    def test_mixed(self):
        a = frame().image
        a[:15] = GREEN
        self.assertEqual(TrafficLight(CONFIG).read(a), "unknown")

    def test_weak(self):
        a = frame(color=(0, 0, 0)).image
        a[8, 84] = RED
        self.assertEqual(TrafficLight(CONFIG).read(a), "unknown")

    def test_roi(self):
        for roi in [[0.1, 0.1, 0.1, 0.8], [0, -1, 1, 1], [0, 0, 1, 2], [], [0.5, 0.5, 0.6, 0.1]]:
            with self.assertRaises(ValueError):
                TrafficLight(dict(CONFIG, light_roi=roi))
        self.assertEqual(
            TrafficLight(dict(CONFIG, light_roi=[0, 0, 0.001, 0.001])).read(frame().image), "unknown"
        )

    def test_bad_image(self):
        for a in (None, np.zeros((2, 2)), np.zeros((2, 2, 3))):
            with self.assertRaises(ValueError):
                TrafficLight(CONFIG).read(a)

    def test_vertical(self):
        a = frame(color=(0, 0, 0)).image
        a[22:29, 80:93] = RED
        self.assertEqual(TrafficLight(dict(CONFIG, vertical_lamps=True)).read(a), "unknown")

    def test_vertical_row_boundaries_follow_crop_height(self) -> None:
        from itertools import product

        light = TrafficLight(dict(CONFIG, light_roi=[0, 0, 1, 1], vertical_lamps=True, min_ratio=0.005))
        colors = ((RED, "red"), ((0, 255, 255), "yellow"), (GREEN, "green"))
        for height in (25, 175, 1, 2, 50, 25):
            image = np.zeros((height, 2, 3), np.uint8)
            for row, (color, lamp) in product(range(height), colors):
                image[:] = 0
                image[row] = color
                relative_row = (row + 0.5) / height
                expected_lamp = "red" if relative_row < 0.34 else "green" if relative_row > 0.66 else "yellow"
                with self.subTest(height=height, row=row, lamp=lamp):
                    self.assertEqual(light.read(image), lamp if lamp == expected_lamp else "unknown")
                    self.assertFalse(light.dark)

    def test_pwm_flicker_hold(self):
        tl = TrafficLight(dict(CONFIG, pwm_hold=2))
        dark = frame(color=(0, 0, 0)).image
        self.assertEqual(tl.read(frame(color=RED).image), "red")
        self.assertEqual(tl.read(dark), "red")
        self.assertEqual(tl.read(dark), "red")
        self.assertEqual(tl.read(dark), "unknown")
        # Pha vàng khi tắt không được giữ sang khung tối chuyển pha.
        self.assertEqual(tl.read(frame(color=(0, 255, 255)).image), "yellow")
        self.assertEqual(tl.read(dark), "unknown")

    def test_pwm_hold_respects_exact_bright_pixel_threshold(self) -> None:
        light = TrafficLight(dict(CONFIG, light_roi=[0, 0, 1, 1], min_ratio=0.25, pwm_hold=2))
        image = np.zeros((2, 4, 3), np.uint8)
        image[0, :2] = RED
        self.assertEqual(light.read(image), "red")
        image[:] = 0
        image[0, 0] = (255, 255, 255)
        self.assertEqual(light.read(image), "red")
        self.assertTrue(light.dark)
        self.assertEqual(light.source, "held")
        # Exactly 2 of 8 bright pixels cancel the hold, even with no recognized hue.
        image[0, 1] = (255, 255, 255)
        self.assertEqual(light.read(image), "unknown")
        self.assertFalse(light.dark)
        self.assertFalse(light.conflict)
        self.assertEqual(light.source, "unknown")

    def test_mixed_cancels_hold(self):
        light = TrafficLight(dict(CONFIG, pwm_hold=2))
        self.assertEqual(light.read(frame().image), "red")
        mixed = frame().image
        mixed[:15] = GREEN
        self.assertEqual(light.read(mixed), "unknown")
        self.assertEqual(light.source, "mixed")
        self.assertEqual(light.read(frame(color=(0, 0, 0)).image), "unknown")
        self.assertEqual(light.source, "unknown")

    def test_bright_unknown_cancels_hold(self):
        for color in ((255, 255, 255), (255, 0, 0)):
            with self.subTest(color=color):
                light = TrafficLight(dict(CONFIG, pwm_hold=2))
                self.assertEqual(light.read(frame().image), "red")
                self.assertEqual(light.read(frame(color=color).image), "unknown")
                self.assertEqual(light.source, "unknown")
                self.assertEqual(light.read(frame(color=(0, 0, 0)).image), "unknown")

    def test_empty_crop_cancels_hold(self):
        light = TrafficLight(dict(CONFIG, pwm_hold=2))
        self.assertEqual(light.read(frame().image), "red")
        self.assertEqual(light.read(np.zeros((1, 1, 3), np.uint8)), "unknown")
        self.assertEqual(light.source, "unknown")

    def test_gap_cancels_hold(self):
        from src.violation.monitor import Monitor

        monitor = Monitor(dict(CONFIG, pwm_hold=2))
        monitor.observe(frame(0), [])
        monitor.observe(frame(1, color=(0, 0, 0)), [])
        self.assertEqual(monitor.light.source, "held")
        monitor.observe(frame(3, color=(0, 0, 0)), [])
        self.assertEqual(monitor.signal, "unknown")

    def test_exact_percentage_threshold(self) -> None:
        image = np.zeros((10, 10, 3), np.uint8)
        image.reshape(-1, 3)[:7] = RED
        light = TrafficLight(dict(CONFIG, light_roi=[0, 0, 1, 1], min_ratio=0.07))
        self.assertEqual(light.read(image), "red")
        self.assertFalse(light.dark)
        image.reshape(-1, 3)[6] = 0
        self.assertEqual(light.read(image), "unknown")

    def test_invalid_frame_preserves_last_signal_diagnostics(self) -> None:
        light = TrafficLight(CONFIG)
        mixed = frame().image
        mixed[:15] = GREEN
        dark = frame(color=(0, 0, 0)).image
        for image, expected in ((mixed, ("mixed", False)), (dark, ("unknown", True))):
            light.read(image)
            with self.assertRaises(ValueError):
                light.read(None)
            self.assertEqual((light.source, light.dark), expected)

    def test_reset_clears_dark_frame_diagnostic(self) -> None:
        light = TrafficLight(CONFIG)
        light.read(frame(color=(0, 0, 0)).image)
        self.assertTrue(light.dark)
        light.reset()
        self.assertFalse(light.dark)
        self.assertEqual(light.source, "unknown")
