# import argparse
# import json
#
# from foosball_skill_sequencing.calibration.scaling_script_px_mm import (
#     calc_x_y_world_pos,
#     compute_world_cs_scaling_factors,
#     test_min_max_mm,
# )
#
#
# def main() -> int:
#     ap = argparse.ArgumentParser()
#     ap.add_argument(
#         "--mode",
#         type=str,
#         default="compute",
#         choices=["compute", "test", "convert"],
#     )
#     ap.add_argument(
#         "--make-active",
#         action="store_true",
#         help="Aktualisiert den active_calibration_pointer mit world_scaling_id.",
#     )
#     ap.add_argument(
#         "--rod-calib-id",
#         type=str,
#         default=None,
#         help="Optional: explizite rod_calib_id statt der ID aus dem Pointer verwenden.",
#     )
#     ap.add_argument("--x-px", type=float, default=None)
#     ap.add_argument("--y-px", type=float, default=None)
#     args = ap.parse_args()
#
#     if args.mode == "compute":
#         result = compute_world_cs_scaling_factors(
#             make_active=args.make_active,
#             # rod_calib_id=args.rod_calib_id,
#         )
#         print(json.dumps(result, indent=2, ensure_ascii=False))
#         return 0
#
#     if args.mode == "test":
#         # result = test_min_max_mm(rod_calib_id=args.rod_calib_id)
#         print(json.dumps(result, indent=2, ensure_ascii=False))
#         return 0
#
#     if args.mode == "convert":
#         if args.x_px is None or args.y_px is None:
#             raise ValueError("For --mode convert, both --x-px and --y-px are required.")
#
#         x_mm, y_mm = calc_x_y_world_pos(args.x_px, args.y_px)
#         result = {
#             "x_px": args.x_px,
#             "y_px": args.y_px,
#             "x_mm": float(x_mm),
#             "y_mm": float(y_mm),
#         }
#         print(json.dumps(result, indent=2, ensure_ascii=False))
#         return 0
#
#     raise RuntimeError(f"Unsupported mode: {args.mode}")
#
#
# if __name__ == "__main__":
#     raise SystemExit(main())

import argparse
import json

from foosball_skill_sequencing.calibration.scaling_script_px_mm import (
    compute_world_cs_scaling_factors,
    test_min_max_mm,
    calc_x_y_world_pos,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        type=str,
        default="compute",
        choices=["compute", "test", "convert"],
    )
    ap.add_argument(
        "--make-active",
        action="store_true",
        help="Aktualisiert den active_calibration_pointer mit world_scaling_id.",
    )
    ap.add_argument(
        "--rod-calib-id",
        type=str,
        default=None,
        help="Optional: explizite rod_calib_id statt der ID aus dem Pointer verwenden.",
    )
    ap.add_argument("--x-px", type=float, default=None)
    ap.add_argument("--y-px", type=float, default=None)
    args = ap.parse_args()

    if args.mode == "compute":
        result = compute_world_cs_scaling_factors(
            make_active=args.make_active,
            rod_calib_id=args.rod_calib_id,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "test":
        result = test_min_max_mm(rod_calib_id=args.rod_calib_id)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "convert":
        if args.x_px is None or args.y_px is None:
            raise ValueError("For --mode convert, both --x-px and --y-px are required.")
        x_mm, y_mm = calc_x_y_world_pos(args.x_px, args.y_px)
        result = {
            "x_px": args.x_px,
            "y_px": args.y_px,
            "x_mm": float(x_mm),
            "y_mm": float(y_mm),
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    raise RuntimeError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())