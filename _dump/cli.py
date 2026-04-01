"""

            ACHTUNG

Dieses file stammt aus foosball_skill_sequencing.acquisition.postrun_computer_vision
Ursprüngliche Funktion:
    CV ausführen OHNE vollständige acquisition loop!

"""


import argparse
from pathlib import Path

from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.run_cv_legacy import run_posthoc_qc
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision import LiveQcConfig


def main() -> int:
    ap = argparse.ArgumentParser(description="Post-hoc live QC on a recorded run (translation & rotation).")
    ap.add_argument("--run-dir", type=str, required=True, help="Path to run directory containing raw_chunks/")
    ap.add_argument("--artifacts-root", type=str, default="artifacts", help="Artifacts root containing calibrations/")
    ap.add_argument("--n", type=int, default=25, help="Number of sampled frames for QC.")
    ap.add_argument("--strategy", type=str, default="uniform", choices=["uniform", "head", "tail"])
    args = ap.parse_args()

    cfg = LiveQcConfig(
        artifacts_root=Path(args.artifacts_root),
        sample_n_frames=int(args.n),
        sample_strategy=str(args.strategy),
    )
    res = run_posthoc_qc(run_dir=Path(args.run_dir), config=cfg)

    # knapper stdout-report
    print(f"[QC] calib_id={res.calib_id}")
    for s in res.per_rod_summary:
        print(
            f"[QC] rod={s.rod_index:02d} n={s.n:3d} "
            f"y_med={s.y_trans_median_px:8.3f} y_std={s.y_trans_std_px:7.3f} "
            f"a_med={s.angle_median_deg:8.3f} a_std={s.angle_std_deg:7.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
