import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import yaml  # type: ignore
except Exception as e:  # pragma: no cover
    raise RuntimeError("PyYAML fehlt. Bitte `pip install pyyaml` installieren.") from e

from src.external.Robust_NDPs_IsaacSim.utilities.system_interfaces.state_estimation.object_detector_maker import (
    ObjectDetector,
)


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    conf: float
    x_c: float
    y_c: float
    w: float
    h: float

    @property
    def x_min(self) -> int:
        return int(round(self.x_c - self.w / 2.0))

    @property
    def y_min(self) -> int:
        return int(round(self.y_c - self.h / 2.0))

    @property
    def x_max(self) -> int:
        return int(round(self.x_c + self.w / 2.0))

    @property
    def y_max(self) -> int:
        return int(round(self.y_c + self.h / 2.0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": int(self.class_id),
            "class_name": str(self.class_name),
            "conf": float(self.conf),
            "x_c": float(self.x_c),
            "y_c": float(self.y_c),
            "w": float(self.w),
            "h": float(self.h),
            "x_min": int(self.x_min),
            "y_min": int(self.y_min),
            "x_max": int(self.x_max),
            "y_max": int(self.y_max),
        }


@dataclass(frozen=True)
class FrameDetections:
    balls: List[Detection]
    markers: List[Detection]
    best_ball: Optional[Detection]
    markers_sorted_x: List[Detection]



def _repo_root_from_file() -> Path:
    # Erwartetes Layout:
    # <repo>/src/foosball_skill_sequencing/postrun_computer_vision/ball_detection.py
    return Path(__file__).resolve().parents[1]



def _parse_object_classes(value: Any) -> List[int]:
    if isinstance(value, list):
        return [int(v) for v in value]
    if isinstance(value, tuple):
        return [int(v) for v in value]
    if isinstance(value, str):
        parsed = ast.literal_eval(value)
        if isinstance(parsed, (list, tuple)):
            return [int(v) for v in parsed]
    raise ValueError(f"Ungültiger object_classes-Eintrag: {value!r}")


# TODO: weg??
def _normalize_object_mapping(value: Any) -> Dict[str, Dict[str, Any]]:
    if not isinstance(value, dict):
        raise ValueError(f"'objects' muss ein Dict sein, erhalten: {type(value)!r}")

    out: Dict[str, Dict[str, Any]] = {}
    for k, v in value.items():
        if not isinstance(v, dict):
            raise ValueError(f"Objektdefinition für Klasse {k!r} ist kein Dict: {v!r}")
        out[str(k)] = dict(v)
    return out



def load_yolo_config(cfg_path: str | Path) -> dict:
    cfg_path = Path(cfg_path)
    with cfg_path.open("r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    cfg = raw_cfg["object_detection"]

    # Falls object_classes versehentlich als String in YAML steht
    if isinstance(cfg.get("object_classes"), str):
        raw = cfg["object_classes"].strip().strip("[]")
        cfg["object_classes"] = [int(x.strip()) for x in raw.split(",") if x.strip()]

    return cfg

# def load_yolo_config(
#     *,
#     repo_root: Optional[Path] = None,
#     cfg_relpath: Path = Path("configs/computer_vision/yolo_cfg.yaml"),
# ) -> Dict[str, Any]:
#     repo_root = Path(repo_root) if repo_root is not None else _repo_root_from_file()
#     cfg_path = repo_root / cfg_relpath
#     if not cfg_path.exists():
#         raise FileNotFoundError(f"YOLO-Config nicht gefunden: {cfg_path}")
#
#     with cfg_path.open("r", encoding="utf-8") as f:
#         raw = yaml.safe_load(f)
#
#     if not isinstance(raw, dict) or "object_detection" not in raw:
#         raise ValueError(f"Ungültige YAML-Struktur in {cfg_path}: erwartet Schlüssel 'object_detection'.")
#
#     cfg = dict(raw["object_detection"])
#
#     cfg["object_classes"] = _parse_object_classes(cfg.get("object_classes", []))
#     cfg["objects"] = _normalize_object_mapping(cfg.get("objects", {}))
#     cfg.setdefault("save_results", False)
#     cfg.setdefault("save_path", "")
#
#     checkpoint = cfg.get("checkpoint")
#     if not isinstance(checkpoint, str) or not checkpoint.strip():
#         raise ValueError(f"Ungültiger checkpoint-Eintrag in {cfg_path}: {checkpoint!r}")
#
#     checkpoint_path = Path(checkpoint)
#
#     external_repo_root_path = Path(__file__).resolve().parents[1]
#     print(f"External repo root path: {external_repo_root_path}")
#     internal_repo_root_path = Path(__file__).resolve().parents[4]
#     print(f"internal_repo_root_path: {internal_repo_root_path}")
#
#     # -- NEU
#     if checkpoint_path.is_absolute():
#         resolved_checkpoint = checkpoint_path
#     else:
#         resolved_checkpoint = (external_repo_root_path / checkpoint_path).resolve()
#
#     cfg["checkpoint"] = str(resolved_checkpoint)
#
#     print(f"checkpoint path BALL DETECTION: {cfg['checkpoint']}")
#     print(f"checkpoint exists: {resolved_checkpoint.exists()}")
#
#     return cfg


class YoloBallDetector:
    """
    Dünner Wrapper um den existierenden ObjectDetector.

    Wichtige fachliche Einschränkung:
    Das aktuelle Modell erkennt nur Klassen `marker` und `ball`.
    Eine direkte Rotationsschätzung durch YOLO ist damit nicht möglich.
    Für Rotation wird daher weiterhin die bestehende Graycode/DFT-Logik verwendet;
    YOLO liefert hier vor allem die Marker-Translation (y-Koordinate) als Hint.
    """

    def __init__(
            self,
            *,
            device: str = "cuda:0",
            repo_root: Optional[Path] = None,
            cfg_relpath: Path = Path("configs/computer_vision/yolo_cfg.yaml"),
    ) -> None:
        self.device = device
        self.repo_root = Path(repo_root) if repo_root is not None else _repo_root_from_file()

        cfg_path = Path(cfg_relpath)
        if not cfg_path.is_absolute():
            cfg_path = self.repo_root / cfg_path

        self.cfg = load_yolo_config(cfg_path)
        self.detector = ObjectDetector(None, self.cfg, self.device)  # aus Janoschs Skript (object_detector_maker)


    @staticmethod
    def _prepare_frame(frame: np.ndarray) -> np.ndarray:
        img = np.asarray(frame)
        if img.ndim != 2:
            raise ValueError(f"Erwartet Graustufenbild mit shape (H,W), erhalten: {img.shape}")

        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        return np.ascontiguousarray(img)

    def detect(self, frame_gray: np.ndarray, *, expected_markers: Optional[int] = None) -> FrameDetections:
        img = self._prepare_frame(frame_gray)
        observation = self.detector.get_observation(img)
        results = observation["detection_result"]
        if not results:
            return FrameDetections(balls=[], markers=[], best_ball=None, markers_sorted_x=[])

        r0 = results[0]
        boxes = r0.boxes.xywh.cpu().numpy() if hasattr(r0.boxes, "xywh") else np.zeros((0, 4), dtype=np.float32)
        cls = r0.boxes.cls.cpu().numpy().astype(int) if hasattr(r0.boxes, "cls") else np.zeros((0,), dtype=np.int32)
        conf = r0.boxes.conf.cpu().numpy() if hasattr(r0.boxes, "conf") else np.zeros((0,), dtype=np.float32)
        names = r0.names if hasattr(r0, "names") else {}

        detections: List[Detection] = []
        for i in range(len(cls)):
            x_c, y_c, w, h = [float(v) for v in boxes[i].tolist()]
            detections.append(
                Detection(
                    class_id=int(cls[i]),
                    class_name=str(names.get(int(cls[i]), str(int(cls[i])))),
                    conf=float(conf[i]),
                    x_c=x_c,
                    y_c=y_c,
                    w=w,
                    h=h,
                )
            )

        balls = [d for d in detections if d.class_name.lower() == "ball" or d.class_id == 1]
        markers = [d for d in detections if d.class_name.lower() == "marker" or d.class_id == 0]

        best_ball = max(balls, key=lambda d: d.conf) if balls else None
        markers_sorted_x = sorted(markers, key=lambda d: d.x_c)

        if expected_markers is not None and 0 < expected_markers < len(markers_sorted_x):
            markers_sorted_x = sorted(markers, key=lambda d: d.conf, reverse=True)[:expected_markers]
            markers_sorted_x = sorted(markers_sorted_x, key=lambda d: d.x_c)

        return FrameDetections(
            balls=balls,
            markers=markers,
            best_ball=best_ball,
            markers_sorted_x=markers_sorted_x,
        )
