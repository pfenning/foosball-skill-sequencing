"""
zustandsloer Service

2 TODOS :
    Stellen sind bewusst da: Legacy gibt häufig Tupel/Listen/Structs aus. Du musst genau einmal definieren, wie du daraus y_trans_px, corr_peak, angle_deg extrahierst. Das ist keine Algorithmik, sondern Adapter-Parsing.
"""

# src/foosball_skill_sequencing/computer_vision_3/cv_engine.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from pathlib import Path

import numpy as np

from foosball_skill_sequencing.computer_vision_3.types import CVFrameInput, CVFrameResult, FrameStatus, RodObservation
from foosball_skill_sequencing.computer_vision_3.preprocessing import preprocess_frame, PreprocessPolicy
from foosball_skill_sequencing.computer_vision_3.legacy_adapter import load_legacy, legacy_extract_line_mean, legacy_translation, legacy_rotation
from foosball_skill_sequencing.computer_vision_3.qc import qc_corr_peak


@dataclass(frozen=True)
class CVEngineDeps:
    legacy_modules: Any
    combined_map: Optional[np.ndarray]


class CVEngine:
    """
    Stateless CV engine:
      - preprocess (optional remap)
      - per rod: extract 1D line -> legacy translation -> legacy rotation
      - QC gating
    """

    def __init__(self, cfg, deps: CVEngineDeps):
        self.cfg = cfg
        self.deps = deps

        self._policy = PreprocessPolicy(
            input_is_calibrated=cfg.input.input_is_calibrated,
            fail_on_error=cfg.input.fail_on_preprocess_error,
            roi=cfg.input.roi,
            normalize_to_uint8=cfg.input.normalize_to_uint8,
            gaussian_blur_ksize=cfg.input.gaussian_blur_ksize,
        )

    @classmethod
    def build(cls, cfg, combined_map: Optional[np.ndarray]):
        legacy = load_legacy(cfg.legacy)
        deps = CVEngineDeps(legacy_modules=legacy, combined_map=combined_map)
        return cls(cfg, deps)

    def process_frame(self, inp: CVFrameInput) -> CVFrameResult:
        try:
            pre = preprocess_frame(
                inp.frame,
                policy=self._policy,
                combined_map=self.deps.combined_map,
            )
            if pre.image is None or pre.status.value != "ok":
                return CVFrameResult(
                    status=FrameStatus.DROPPED,
                    preprocess_meta=pre.meta,
                    rods=[],
                    error=f"preprocess:{pre.status.value}",
                )

            img = pre.image
            rods_out: List[RodObservation] = []

            legacy_state = self.deps.legacy_modules.cv_state
            legacy_funcs = self.deps.legacy_modules.cv_functions

            for r in self.cfg.rods:
                line_mean = legacy_extract_line_mean(legacy_funcs, img, r.x_line, r.line_width_px)

                # Translation (legacy)
                y_trans_px = None
                corr_peak = None
                debug: Dict[str, Any] = {}

                if self.cfg.translation.method == "legacy":
                    trans = legacy_translation(legacy_state, line_mean)
                    debug["translation_raw"] = trans["raw"]
                    # TODO: Map to numeric y_trans_px + corr_peak from your legacy output structure
                    # Set y_trans_px, corr_peak accordingly.

                # Rotation (legacy)
                angle_deg = None
                if self.cfg.rotation.enabled and y_trans_px is not None:
                    rot = legacy_rotation(legacy_state, img, y_trans_px, r.x_line)
                    debug["rotation_raw"] = rot["raw"]
                    # TODO: Map to numeric angle_deg from your legacy output structure

                status = "ok"
                if self.cfg.qc.enabled:
                    q = qc_corr_peak(corr_peak, self.cfg.qc.min_corr_peak)
                    if not q.ok:
                        status = f"qc_fail:{q.reason}"

                rods_out.append(
                    RodObservation(
                        rod_name=r.rod_name,
                        x_line=r.x_line,
                        y_trans_px=y_trans_px,
                        angle_deg=angle_deg,
                        corr_peak=corr_peak,
                        status=status,
                        debug=debug,
                    )
                )

            return CVFrameResult(
                status=FrameStatus.OK,
                preprocess_meta=pre.meta,
                rods=rods_out,
            )
        except Exception as e:
            return CVFrameResult(
                status=FrameStatus.ERROR,
                preprocess_meta={"exception": repr(e)},
                rods=[],
                error=repr(e),
            )
