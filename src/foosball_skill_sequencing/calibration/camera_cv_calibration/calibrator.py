"""
Ziel: End-to-End “Calibration Run” ausführen.

Methoden:
    - capture_base_image(camera) -> np.ndarray
        nutzt camera_1 (Device Adapter). Das Base-Image wird unverändert gespeichert.
    - interactive_homography(base_img) -> H
        ruft legacy_bridge.pick_points_cv2 und legacy_bridge.compute_H_from_points.
    - interactive_x_lines(base_img) -> x_lines
        ruft legacy_bridge.pick_x_lines_cv2.
    - build_undistort_maps(mtx, dist, image_shape) -> (map1, map2, camera_mtx, roi)
        entspricht der Legacy-Logik mit cv2.getOptimalNewCameraMatrix und cv2.initUndistortRectifyMap
    - build_combined_map(map1, map2, H, image_shape) -> combined_map
        entspricht der Legacy-Logik: Koordinatengitter, H_inv, Remap von map1/map2 auf homographierte Koordinaten, Stack zu map_combined
    - apply_calibration(base_img_raw, combined_map, interpolation) -> base_img_calibrated
        analog zum späteren Live-Betrieb (cv2.remap)
"""

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import numpy as np
import cv2

from .types import (
    CalibrationId,
    CalibrationRunSpec,
    CalibrationMetadata,
    LegacyImportSpec,
)
from .io import (
    artifacts_for,
    save_calibration_arrays,
    save_metadata,
    save_image,
)
from foosball_skill_sequencing.common.registry import write_active_calibration_pointer
from .legacy_bridge_calib import (
    load_legacy_calib_modules, # load_legacy_modules
    compute_H_via_legacy_get_H,
    pick_x_lines_via_legacy,
)
from .qc import qc_homography, qc_x_lines


# ------------
#   help-functions
# -----------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _ensure_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unsupported image shape for gray conversion: {img.shape}")


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Unsupported image shape for bgr conversion: {img.shape}")




def build_undistort_maps(
    *,
    mtx: np.ndarray,
    dist: np.ndarray,
    image_shape_hw: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Identisch zur Legacy-Logik:
      camera_mtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w,h), 0, (w,h))
      map1, map2 = cv2.initUndistortRectifyMap(..., cv2.CV_32FC1)
    """
    h, w = image_shape_hw
    camera_mtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 0, (w, h))
    map1, map2 = cv2.initUndistortRectifyMap(
        mtx, dist, None, camera_mtx, (w, h), cv2.CV_32FC1
    )
    roi_dict = {"x": int(roi[0]), "y": int(roi[1]), "w": int(roi[2]), "h": int(roi[3])}
    return map1, map2, camera_mtx, roi_dict


def undistort_points_px(raw_pts_xy: np.ndarray, K: np.ndarray, dist: np.ndarray, newK: np.ndarray) -> np.ndarray:
    pts = raw_pts_xy.reshape(-1, 1, 2).astype(np.float32)
    und = cv2.undistortPoints(pts, K, dist, P=newK)   # zurück in Pixelkoordinaten des undistorted Bildes
    return und.reshape(-1, 2)


def apply_homography_pts(pts_xy: np.ndarray, H: np.ndarray) -> np.ndarray:
    pts = pts_xy.reshape(-1, 1, 2).astype(np.float32)
    out = cv2.perspectiveTransform(pts, H)
    return out.reshape(-1, 2)


def draw_points(img_bgr: np.ndarray, pts: List[List[float]], prefix: str = "P") -> np.ndarray:
    out = img_bgr.copy()
    for i, (x, y) in enumerate(pts):
        xi, yi = int(round(x)), int(round(y))
        cv2.circle(out, (xi, yi), 6, (0, 255, 255), 2)
        cv2.putText(out, f"{prefix}{i+1}", (xi + 8, yi - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return out


def build_combined_map_like_legacy(
    *,
    map1: np.ndarray,
    map2: np.ndarray,
    H: np.ndarray,
    image_shape_hw: Tuple[int, int],
    interpolation: str,
) -> np.ndarray:
    """
    Repliziert exakt den Legacy-Block zur Kombination:
      xx,yy meshgrid -> dst_coords -> H_inv -> src_coords_calibrated
      map1_combined = remap(map1, src_x, src_y, INTER_LINEAR)
      map2_combined = remap(map2, src_x, src_y, INTER_LINEAR)
      stack -> float32 (linear) else int16
    """
    h, w = image_shape_hw

    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    dst_coords = np.stack([xx, yy, np.ones_like(xx)], axis=-1).astype(np.float64)

    H_inv = np.linalg.inv(H)
    src_coords = dst_coords @ H_inv.T
    src_coords[..., 0] /= src_coords[..., 2]
    src_coords[..., 1] /= src_coords[..., 2]

    src_x = src_coords[..., 0].astype(np.float32)
    src_y = src_coords[..., 1].astype(np.float32)

    map1_combined = cv2.remap(map1, src_x, src_y, cv2.INTER_LINEAR)
    map2_combined = cv2.remap(map2, src_x, src_y, cv2.INTER_LINEAR)

    if interpolation.lower() == "linear":
        combined = np.stack([map1_combined, map2_combined], axis=-1).astype(np.float32)
    elif interpolation.lower() == "nearest":
        combined = np.stack([map1_combined, map2_combined], axis=-1).astype(np.int16)
    else:
        raise ValueError(f"Unsupported interpolation: {interpolation} (use 'linear' or 'nearest')")

    return combined


def apply_calibration_via_combined_map(
    img: np.ndarray,
    combined_map: np.ndarray,
    interpolation: str = "linear",
) -> np.ndarray:
    interp = cv2.INTER_LINEAR if interpolation.lower() == "linear" else cv2.INTER_NEAREST
    # cv2.remap akzeptiert map1 als (H,W,2) bei dtype float32/int16
    return cv2.remap(img, combined_map, None, interp)


def draw_preview_overlay(img_bgr: np.ndarray, x_lines: List[int], H_points: Optional[List[List[int]]] = None) -> np.ndarray:
    out = img_bgr.copy()
    h, w = out.shape[:2]

    # x_lines (vertikale Linien)
    for x in x_lines:
        cv2.line(out, (int(x), 0), (int(x), h - 1), (0, 0, 255), 1)

    # H-Punkte (Kreise + Index)
    if H_points:
        for i, (x, y) in enumerate(H_points):
            x_i, y_i = int(x), int(y)
            cv2.circle(out, (x_i, y_i), 6, (0, 255, 255), 2)  # gelber Kreis
            cv2.putText(out, f"P{i+1}", (x_i + 8, y_i - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    return out




class CalibrationRunner:
    """
    Producer für das Kalibrierungsprodukt:
      - nimmt genau 1 Base-Frame aus camera_1
      - interaktive Legacy-Berechnung H + x_lines
      - baut und speichert undistort maps + combined map
      - kalibriert base image einmal und speichert es
      - schreibt Metadaten (JSON + YAML)
      - setzt optional ACTIVE pointer
    """

    def __init__(self, run_spec: CalibrationRunSpec) -> None:
        self.run_spec = run_spec

    def _load_intrinsics(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.run_spec.intrinsics_mtx is None or self.run_spec.dist is None:
            raise ValueError("Intrinsics missing: expected intrinsics_mtx and dist in run_spec (values-only YAML).")

        mtx = np.asarray(self.run_spec.intrinsics_mtx, dtype=float)
        dist = np.asarray(self.run_spec.dist, dtype=float)

        # OpenCV akzeptiert dist als (N,) oder (1,N)
        if dist.ndim == 1:
            dist = dist.reshape(1, -1)

        return mtx, dist

    def run(
            self,
            *,
            base_frame_image: np.ndarray,
            camera_meta: Dict[str, Any],
            source_config_files: Dict[str, str],
            calib_id: str,
            repo_root: Path,  # <-- add this
            notes: Optional[str] = None,
            make_active: bool = True,
            legacy_import: Optional[LegacyImportSpec] = None,
    ) -> Dict[str, Any]:
        cid = CalibrationId(calib_id)
        artifacts_root = (repo_root / "artifacts").resolve()
        a = artifacts_for(cid, artifacts_root=artifacts_root)

        # 1) Save base raw
        base_raw = base_frame_image
        save_image(a.base_raw_image, base_raw)


        # 3) Load legacy modules
        legacy = legacy_import or self.run_spec.legacy
        if legacy is None:
            raise ValueError("Missing legacy import spec (paths or modules).")

        # statedet, cvfuncs = load_legacy_modules(
        #     cv_statedetection_path=legacy.get("cv_statedetection_path"),
        #     cv_functions_path=legacy.get("cv_functions_path"),
        #     cv_statedetection_module=legacy.get("cv_statedetection_module"),
        #     cv_functions_module=legacy.get("cv_functions_module"),
        # )

        cv_state = legacy.get("cv_statedetection_path")
        cv_funcs = legacy.get("cv_functions_path")
        if not cv_state or not cv_funcs:
            raise ValueError(f"Legacy import spec incomplete: {legacy}")

        statedet, cvfuncs = load_legacy_calib_modules(
            cv_statedetection_path=Path(cv_state),
            cv_functions_path=Path(cv_funcs),
        )

        if not legacy.get("cv_statedetection_path") or not legacy.get("cv_functions_path"):
            raise ValueError(f"Legacy import spec incomplete: {legacy}")

        safe_import_info = {}
        if getattr(statedet, "__safe_import__", False):
            safe_import_info = {
                "legacy_safe_import": True,
                "legacy_safe_import_patches": getattr(statedet, "__safe_import_patches__", {}),
                "legacy_files": {
                    "CV_statedetection": getattr(statedet, "__file__", None),
                    "cv_functions": getattr(cvfuncs, "__file__", None),
                },
            }

        # print("cvfuncs.__file__ =", cvfuncs.__file__)
        # print("has pick_lines_cv2 =", hasattr(cvfuncs, "pick_lines_cv2"))
        # print("statedet.__file__ =", statedet.__file__)

        # 2.1) Load intrinsics/dist
        intrinsics_mtx, dist = self._load_intrinsics()

        # 2.2) image shape
        img_gray = _ensure_gray(base_raw)
        h, w = img_gray.shape[:2]

        # 2.3) Undistort maps + camera_mtx früh bauen (für Punkt-Transformation)
        map1, map2, camera_mtx, roi = build_undistort_maps(
            mtx=intrinsics_mtx,
            dist=dist,
            image_shape_hw=(h, w),
        )

        """
        wurde ersetzt weil falsche Reihenfolge!
        """
        # ===
        # H_raw, H_points = compute_H_via_legacy_get_H(statedet, img_gray)
        # # raw overlay speichern
        # raw_points_img = draw_points(_ensure_bgr(base_raw), H_points, prefix="P")
        # save_image(a.raw_points_image, raw_points_img)
        # # undistorted points in Pixelkoordinaten des undistorted Bildes
        # raw_pts = np.asarray(H_points, dtype=np.float32)
        # und_pts = undistort_points_px(raw_pts, intrinsics_mtx, dist, camera_mtx)
        # # Zielpunkte definieren: Output-Rechteck (hier: volle Bildfläche)
        # dst_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        # # Falls ihr ein anderes Zielrechteck wollt (z. B. Top-View mit anderer Größe), muss dst_pts entsprechend gesetzt werden.
        # # Homography: undistorted -> calibrated
        # H = cv2.getPerspectiveTransform(und_pts.astype(np.float32), dst_pts)
        # # ====

        # undistorted image
        base_und = cv2.remap(base_raw, map1, map2, cv2.INTER_LINEAR)
        # save_image(a.base_undistorted_image, base_und)  # falls du ein Artifact willst

        # H auf undistorted image angewendet via pick-points, NUTZT legacy!!
        H_legacy, H_points_selected = compute_H_via_legacy_get_H(statedet, _ensure_gray(base_und))
        H = H_legacy
        pts = np.asarray(H_points_selected, dtype=np.float32)
        if pts.shape != (4, 2):
            pts = pts.reshape(4, 2)
        # H_points = pts.tolist(),  # points selected on undistorted image
        H_points = [[int(round(x)), int(round(y))] for x, y in pts.tolist()]

        # raw overlay speichern
        und_points_img = draw_points(_ensure_bgr(base_und), pts.tolist(), prefix="P")
        save_image(a.undistorted_points_image, und_points_img)
        #
        # # schon in legacy gemacht
        # pts_und = np.asarray(H_points_und, dtype=np.float32).reshape(4, 2)
        # dst_pts = np.asarray([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32).reshape(4, 2)
        # H = cv2.getPerspectiveTransform(pts_und, dst_pts)

        combined_map = build_combined_map_like_legacy(
            map1=map1,
            map2=map2,
            H=H,
            image_shape_hw=(h, w),
            interpolation=self.run_spec.interpolation,
        )

        # das vollständig kalibrierte image
        base_cal = apply_calibration_via_combined_map(base_raw, combined_map, self.run_spec.interpolation)
        save_image(a.base_calibrated_image, base_cal)

        # TODO # image mit den kalibrierten PUNKTEN auf dem kalibrierten image??
        cal_pts = apply_homography_pts(pts, H)  # -> calibrated Pixel
        cal_points_img = draw_points(_ensure_bgr(base_cal), cal_pts.tolist(), prefix="P")
        save_image(a.calibrated_points_image, cal_points_img)

        # picking lines with markers
        x_lines = pick_x_lines_via_legacy(cvfuncs, _ensure_bgr(base_cal), self.run_spec.n_lines)
        cal_x = draw_preview_overlay(_ensure_bgr(base_cal), x_lines, None)
        save_image(a.calibrated_x_lines_image, cal_x)

        # # Reihenfolge von H und x_lines mathematisch unabhängig!
        # # 4) Pick x_lines
        # img_bgr = _ensure_bgr(base_raw)
        # x_lines = pick_x_lines_via_legacy(cvfuncs, img_bgr, self.run_spec.n_lines)

        final_preview = draw_preview_overlay(_ensure_bgr(base_cal), x_lines, cal_pts.tolist())
        save_image(a.preview_overlay_image, final_preview)

        # QC
        h, w = img_gray.shape[:2]
        qcH = qc_homography(H)
        qcx = qc_x_lines(x_lines, width=w, expected_n=self.run_spec.n_lines)
        if not qcH.ok:
            raise RuntimeError(f"QC failed for H: {qcH.messages}")
        if not qcx.ok:
            raise RuntimeError(f"QC failed for x_lines: {qcx.messages}")

        # # 6) Undistort maps + combined map (legacy-equivalent)
        # map1, map2, camera_mtx, roi = build_undistort_maps(
        #     mtx=intrinsics_mtx,
        #     dist=dist,
        #     image_shape_hw=(h, w),
        # )
        #
        # combined_map = build_combined_map_like_legacy(
        #     map1=map1,
        #     map2=map2,
        #     H=H,
        #     image_shape_hw=(h, w),
        #     interpolation=self.run_spec.interpolation,
        # )
        #
        # # 7) Apply calibration once to base image
        # base_cal = apply_calibration_via_combined_map(base_raw, combined_map, self.run_spec.interpolation)
        # save_image(a.base_calibrated_image, base_cal)
        #
        # # 8) Preview overlay on calibrated image (x_lines)
        # preview = draw_preview_overlay(_ensure_bgr(base_cal), x_lines, H_points)
        # save_image(a.preview_overlay_image, preview)

        # 9) Persist all arrays + metadata
        save_calibration_arrays(
            a,
            intrinsics_mtx=intrinsics_mtx,
            dist=dist,
            camera_mtx=camera_mtx,
            roi=roi,
            homography_H=H,
            x_lines=x_lines,
            H_points=H_points, # points selected on undistorted image
            undistort_map1=map1,
            undistort_map2=map2,
            combined_map=combined_map,
        )

        meta = CalibrationMetadata(
            calib_id=str(cid),
            method=self.run_spec.method,
            created_utc=_utc_now_iso(),
            source_config_files=source_config_files,
            camera_meta=camera_meta,
            image_shape_hw=[int(h), int(w)],
            interpolation=self.run_spec.interpolation,
            notes=notes,
            # extra={
            #     "qc": {"H": qcH.messages, "x_lines": qcx.messages},
            #     "H_points": np.asarray(H_points).reshape(-1,2).tolist(),
            #     # "H_points_raw": np.asarray(H_points).reshape(-1,2).tolist(),
            #     # "H_points_calibrated": np.asarray(cal_pts).reshape(-1,2).tolist(),
            #     "homography_H_npy": "arrays/homography_H.npy",
            #     "homography_H_json": "json/homography_H.json",
            #     **safe_import_info,
            # },
        )

        # payload = asdict(meta)
        #
        # def find_ndarrays(obj, path="root"):
        #     if isinstance(obj, np.ndarray):
        #         print("NDARRAY at", path, obj.shape, obj.dtype)
        #     elif isinstance(obj, dict):
        #         for k, v in obj.items():
        #             find_ndarrays(v, f"{path}.{k}")
        #     elif isinstance(obj, list):
        #         for i, v in enumerate(obj):
        #             find_ndarrays(v, f"{path}[{i}]")
        #
        # find_ndarrays(payload)

        save_metadata(a, meta)

        pointer_path = None
        if make_active:
            pointer_path = str(write_active_calibration_pointer(str(cid)))

        # return {
        #     "calib_id": str(cid),
        #     # "artifacts_dir": str(a.root),
        #     # "base_raw_image": str(a.base_raw_image),
        #     # "base_calibrated_image": str(a.base_calibrated_image),
        #     # "preview_overlay_image": str(a.preview_overlay_image),
        #     "x_lines": x_lines,
        #     # "active_pointer_path": pointer_path,
        #     "H": H,
        # }

        return {
            "calib_id": str(cid),
            "artifacts_dir": str(a.root.resolve()),
            "base_raw_image": str(a.base_raw_image),
            "base_calibrated_image": str(a.base_calibrated_image),
            "preview_overlay_image": str(a.preview_overlay_image),
            "x_lines": x_lines,
            "active_pointer_path": pointer_path,
        }


def run_calibration_producer(
    *,
    calib_id: str,
    run_spec: CalibrationRunSpec,
    base_frame_image: np.ndarray,
    camera_meta: Dict[str, Any],
    source_config_files: Dict[str, str],
    make_active: bool,
    notes: Optional[str],
    legacy_import: LegacyImportSpec,
    repo_root: Path
) -> Dict[str, Any]:
    runner = CalibrationRunner(run_spec=run_spec)
    # artifacts_root = (repo_root / "artifacts").resolve()
    # a = artifacts_for(calib_id, artifacts_root=artifacts_root)
    return runner.run(
        calib_id=calib_id,
        base_frame_image=base_frame_image,
        camera_meta=camera_meta,
        source_config_files=source_config_files,
        make_active=make_active,
        notes=notes,
        legacy_import=legacy_import,
        repo_root=repo_root,
    )
