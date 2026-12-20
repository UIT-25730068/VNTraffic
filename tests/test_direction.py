import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from vntraffic.analyzer import TrafficAnalyzer, VehicleView
from vntraffic.config import AnalyzerOptions
from vntraffic.detection import Detection
from vntraffic.direction import FixedFlow, FlowRule, LearnedFlow
from vntraffic.geometry import CountingLine
from vntraffic.taxonomy import CAR
from vntraffic.web.app import create_app
from vntraffic.web.hub import Hub, TrafficWorker


class SequenceDetector:
    def __init__(self, detections):
        self.detections = iter(detections)

    def detect(self, frame):
        return next(self.detections)


def detection(track_id, x, y=50):
    return Detection(track_id, (x - 5, y - 10, x + 5, y), 0.9, CAR)


class FlowRuleTests(unittest.TestCase):
    def setUp(self):
        self.rule = FlowRule(FixedFlow(1, 0))

    def frame(self, time, point):
        self.rule.begin_frame(time)
        if point is not None:
            return self.rule.is_wrong_way(1, point, box_height=10)
        return False

    def test_requires_three_consecutive_opposite_checks(self):
        results = [self.frame(t, (x, 20)) for t, x in enumerate([60, 54, 48, 42, 36, 30])]
        self.assertEqual(results, [False, False, False, False, True, True])

    def test_short_motion_resets_streak(self):
        results = [self.frame(t, (x, 20)) for t, x in enumerate([60, 46, 42, 56, 45, 43, 40])]
        self.assertEqual(results, [False, False, False, False, False, False, True])

    def test_gap_jump_and_video_rewind_restart_the_trajectory(self):
        for time, point in [(3, None), (3, (10, 20)), (0, (42, 20))]:
            with self.subTest(time=time, point=point):
                self.setUp()
                for idx, x in enumerate([60, 46, 42]):
                    self.assertFalse(self.frame(idx, (x, 20)))
                self.assertFalse(self.frame(time, point))
                new_x = point[0] - 4 if point else 38
                self.assertFalse(self.frame(time + 1, (new_x, 20)))

    def test_across_the_flow_is_not_wrong_way(self):
        self.assertFalse(any(self.frame(t, (60, 10 + t * 8)) for t in range(6)))


class LearnedFlowTests(unittest.TestCase):
    def test_learns_only_after_twelve_distinct_tracks(self):
        flow = LearnedFlow()
        for _ in range(20):
            flow.observe(0, (0, 10))
        for track_id in range(1, 11):
            flow.observe(track_id, (0, 5))
        self.assertIsNone(flow.direction)
        flow.observe(11, (0, 15))
        self.assertEqual(flow.direction, (0, 1))

    def test_balanced_road_has_no_dominant_direction(self):
        flow = LearnedFlow()
        for track_id in range(12):
            flow.observe(track_id, (-1 if track_id % 2 else 1, 0))
        self.assertIsNone(flow.direction)


class AnalyzerFlowTests(unittest.TestCase):
    def test_detects_wrong_way_and_preserves_line_counts(self):
        frames = [
            [detection(1, x), detection(2, 80 + 6 * t),
             detection(3, 70, 11 + 6 * t)]
            for t, x in enumerate([60, 54, 48, 42, 36, 30])
        ]
        image = np.zeros((60, 140, 3), dtype=np.uint8)
        line = CountingLine((0, 20), (140, 20))
        with_flow = TrafficAnalyzer(SequenceDetector(frames), line, flow_rule=FlowRule(FixedFlow(1, 0)))
        default = TrafficAnalyzer(SequenceDetector(frames), line)
        for t in range(len(frames)):
            views = with_flow.process(image, t)
            default_views = default.process(image, t)
            self.assertEqual([view.wrong_way for view in views], [t >= 4, False, False])
            self.assertFalse(any(view.wrong_way for view in default_views))
        self.assertEqual(with_flow.wrong_way_tracks, {1})
        self.assertEqual(with_flow.crossings, default.crossings)
        self.assertEqual(sum(with_flow.crossings.values()), 1)


class WebFlowTests(unittest.TestCase):
    def test_marks_wrong_way_in_red_with_label_inside_right_edge(self):
        worker = TrafficWorker(Hub(), 1, 'video', 0, False, False, AnalyzerOptions())
        worker.analyzer = TrafficAnalyzer(SequenceDetector([]), CountingLine((0, 100), (320, 100)))
        frame = np.zeros((120, 320, 3), dtype=np.uint8)
        views = [
            VehicleView(1, CAR.name_vn, (24, 32, 88, 64), color=CAR.color),
            VehicleView(2, CAR.name_vn, (275, 44, 315, 78), color=CAR.color, wrong_way=True),
        ]
        with patch('vntraffic.web.hub.cv2.putText', wraps=cv2.putText) as put_text:
            worker._draw(frame, views)

        self.assertEqual(tuple(frame[50, 24]), CAR.color)
        self.assertEqual(tuple(frame[60, 275]), (0, 0, 255))
        _, label, (label_x, _), font, scale, color, thickness, _ = put_text.call_args.args
        self.assertTrue(label.startswith('NGUOC CHIEU'))
        self.assertEqual(color, (255, 255, 255))
        (label_width, _), _ = cv2.getTextSize(label, font, scale, thickness)
        self.assertGreaterEqual(label_x, 0)
        self.assertLess(label_x + label_width, frame.shape[1])

    def test_saves_one_image_per_track_per_source(self):
        hub = Hub()
        options = AnalyzerOptions(flow='down')
        first = TrafficWorker(hub, 1, 'thứ nhất', 0, False, False, options)
        second = TrafficWorker(hub, 1, 'thứ hai', 1, False, False, options)
        normal = VehicleView(1, CAR.name_vn, (4, 4, 12, 12))
        wrong_way = VehicleView(2, CAR.name_vn, (4, 4, 12, 12), wrong_way=True)
        ok, jpeg = cv2.imencode('.jpg', np.zeros((16, 16, 3), dtype=np.uint8))
        self.assertTrue(ok)
        with TemporaryDirectory() as directory, patch('vntraffic.web.hub.WEB_OUT', Path(directory)):
            first._save_wrong_way_images([normal], jpeg.tobytes())
            self.assertNotIn('anh_nguoc_chieu', first.info())
            first._save_wrong_way_images([normal, wrong_way], jpeg.tobytes())
            first._save_wrong_way_images([wrong_way], b'khung sau')
            second._save_wrong_way_images([wrong_way], jpeg.tobytes())

            names = {worker.info()['anh_nguoc_chieu'] for worker in (first, second)}
            self.assertEqual(len(names), 2)
            images = list(Path(directory).rglob('*.jpg'))
            self.assertEqual(len(images), 2)
            for path in images:
                self.assertEqual(path.name, 'track-2.jpg')
                self.assertEqual(path.read_bytes(), jpeg.tobytes())
                self.assertEqual(cv2.imread(str(path)).shape, (16, 16, 3))

    def test_retries_after_image_write_failure(self):
        worker = TrafficWorker(Hub(), 1, 'video', 0, False, False, AnalyzerOptions(flow='down'))
        view = VehicleView(1, CAR.name_vn, (4, 4, 12, 12), wrong_way=True)
        ok, jpeg = cv2.imencode('.jpg', np.zeros((16, 16, 3), dtype=np.uint8))
        self.assertTrue(ok)
        with TemporaryDirectory() as directory, patch('vntraffic.web.hub.WEB_OUT', Path(directory)):
            with patch.object(Path, 'write_bytes', side_effect=OSError('không ghi được')):
                worker._save_wrong_way_images([view], jpeg.tobytes())
            self.assertTrue(worker.info()['loi_anh_nguoc_chieu'])
            self.assertNotIn('anh_nguoc_chieu', worker.info())
            self.assertFalse(list(Path(directory).rglob('*.jpg')))

            worker._save_wrong_way_images([view], jpeg.tobytes())
            self.assertIn('anh_nguoc_chieu', worker.info())
            self.assertNotIn('loi_anh_nguoc_chieu', worker.info())

    def test_flow_is_validated_and_configured_per_source(self):
        hub = Hub()
        headers = {'X-Traffic': '1'}
        with TestClient(create_app(hub)) as client, patch.object(TrafficWorker, 'run'):
            invalid = client.post('/api/sources', data={'value': '0', 'flow': 'diagonal'}, headers=headers)
            self.assertEqual(invalid.status_code, 400)
            self.assertEqual(hub.workers, {})

            enabled = client.post('/api/sources', data={'value': '0', 'flow': 'auto'}, headers=headers)
            disabled = client.post('/api/sources', data={'value': '1'}, headers=headers)
            self.assertEqual(enabled.status_code, 200)
            self.assertEqual(disabled.status_code, 200)
            first, second = client.get('/api/status').json()['sources']
            self.assertEqual(hub.workers[first['sid']].options.flow, 'auto')
            self.assertEqual(hub.workers[second['sid']].options.flow, 'off')
            self.assertEqual(first['nguoc_chieu'], 0)
            self.assertNotIn('nguoc_chieu', second)


if __name__ == '__main__':
    unittest.main()
