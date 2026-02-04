
import numpy as np
import cv2 as cv
import torch
import time
import os

from ultralytics import YOLO


# TODO: Introduce Builder for different models and keep this as wrapper
class ObjectDetector:

    def __init__(self, camera, cfg, device='cuda:0'):
        self.cfg = cfg
        self.device = device

        self.model_name = 'ultralytics/' + self.cfg['model']
        self.object_classes = self.cfg['object_classes']
        self.objects = self.cfg['objects']

        # Normalize keys: "0" -> 0, "1" -> 1
        if isinstance(self.objects, dict) and len(self.objects) > 0:
            if all(isinstance(k, str) and k.isdigit() for k in self.objects.keys()):
                self.objects = {int(k): v for k, v in self.objects.items()}

        checkpoint = self.cfg['checkpoint']

        dir_path = os.getcwd()
        self.checkpoint = os.path.join(dir_path, checkpoint)
        print(f"self.checkpoint: {self.checkpoint}")

        # self.model = torch.hub.load(
        #     self.model_name, 'custom', path=self.checkpoint
        # )

        self.model = YOLO("yolo11n.pt")

        self.camera = camera
        self.save_results = self.cfg['save_results']
        if self.save_results:
            self.save_path = os.path.join(dir_path, self.cfg['save_path'])
            self.frames = []
            self.detection_results = []

    # def get_observation(self):
    #     clk = time.perf_counter()
    #     frame, timestamp = self.camera.grab_frame()
    #     # frame = cv.addWeighted(frame, 1, np.zeros(frame.shape, frame.dtype), 0, 10)
    #     frame_time = time.perf_counter() - clk
    #
    #     clk = time.perf_counter()
    #     # Switch to RGB and run detection
    #     with torch.no_grad():
    #         result = self.model(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
    #     pos = result.xywh[0]
    #     # cv.imshow("Stream", cv.cvtColor(result.render()[0], cv.COLOR_RGB2BGR))
    #     # cv.waitKey(1)
    #     positions = {}
    #     for k in self.object_classes:
    #         if k == 1:  # Get only best ball detection
    #             p = pos[pos[:, -1] == k]
    #             if p.shape[0] > 0:
    #                 # Above 80% certainty
    #                 mask = p[:, -2] > 0.8
    #                 p = p[mask]
    #                 if p.shape[0] > 0:
    #                     p = torch.max(p, dim=-2, keepdim=True)[0][:, :2]
    #         else:
    #             p = pos[pos[:, -1] == k][:, :2]
    #         name = self.objects[k]['name']
    #         if p.numel() > 0:
    #             positions[name] = self.camera.inverse_projection(p, self.objects[k]['height'])
    #         else:
    #             positions[name] = None
    #     inference_time = time.perf_counter() - clk
    #
    #     if self.save_results:
    #         self.frames.append(frame)
    #         self.detection_results.append(result)
    #
    #     times = {
    #         'Frame Timestamp': timestamp,
    #         'Frame Time': frame_time,
    #         'Frame Inference Time': inference_time
    #     }
    #
    #     result = {
    #         'positions': positions,
    #         'detection_result': result,
    #         'frame': frame,
    #         'times': times
    #     }
    #
    #     return result

    def get_observation(self, frame):
        # import time
        # import cv2 as cv
        # import torch

        clk = time.perf_counter()
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        frame_time = time.perf_counter() - clk

        clk = time.perf_counter()
        with torch.no_grad():
            results = self.model(rgb)  # list[Results]
        inference_time = time.perf_counter() - clk

        r0 = results[0]
        # xywh: (N,4), cls: (N,), conf: (N,)
        boxes_xywh = r0.boxes.xywh
        cls = r0.boxes.cls
        conf = r0.boxes.conf

        print("object_classes:", self.object_classes)
        print("objects keys:", list(self.objects.keys()))

        positions = {}
        for k in self.object_classes:
            if k == 1:
                mask = (cls == k) & (conf > 0.8)
                p = boxes_xywh[mask]
                if p.shape[0] > 0:
                    best = torch.argmax(conf[mask])
                    p = p[best:best + 1, :2]  # (1,2)
                else:
                    p = p[:, :2]  # bleibt leer
            else:
                mask = (cls == k)
                p = boxes_xywh[mask][:, :2]

            name = self.objects[k]["name"]
            if p.numel() > 0:
                positions[name] = self.camera.inverse_projection(p, self.objects[k]["height"])
            else:
                positions[name] = None


        times = {
            "Frame Timestamp": time.time(),
            "Frame Time": frame_time,
            "Frame Inference Time": inference_time,
        }

        if r0.boxes is None or len(r0.boxes) == 0:
            # keine detections
            positions = {self.objects[k]["name"]: None for k in self.object_classes}
            return {
                "positions": positions,
                "detection_result": results,
                "frame": frame,
                "times": times,
            }

        return {
            "positions": positions,
            "detection_result": results,
            "frame": frame,
            "times": times,
        }
