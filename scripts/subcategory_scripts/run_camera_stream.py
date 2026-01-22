from pathlib import Path
import threading
import time
import argparse
import cv2

from foosball_skill_sequencing.common.config_loader import select_domain_config
from foosball_skill_sequencing.camera_1.camera_config import load_camera_config
from foosball_skill_sequencing.camera_1.frame_grabber import FrameGrabber
from foosball_skill_sequencing.camera_1.basler_device import BaslerDevice
from foosball_skill_sequencing.camera_1.calibrated_device import CalibratedDevice
from foosball_skill_sequencing.camera_1.factory import build_device


def _stop_on_enter(grabber: FrameGrabber) -> None:
    input("Press 'q' to stop acquisition...\n")
    grabber.stop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--camera-config",
        default=None,
        help="Override filename inside configs/camera/, e.g. basler_fast.yaml",
    )
    ap.add_argument(
        "--raw",
        action="store_true",
        help="Show raw (uncalibrated) frames. Default is calibrated output if an active calibration exists.",
    )
    args = ap.parse_args()

    configs_root = Path("configs")

    selection = select_domain_config(
        configs_root,
        "camera",
        override_filename=args.camera_config,
        strict_active=True,
    )

    print(f"[CONFIG] camera source   : {selection.source}")
    print(f"[CONFIG] camera active   : {selection.active_file}")
    print(f"[CONFIG] camera resolved : {selection.resolved_file}")

    camera_cfg = load_camera_config(selection.resolved_file)

    # raw_dev = BaslerDevice(camera_cfg)
    # dev = raw_dev if args.raw else CalibratedDevice(raw_dev

    dev = build_device(camera_cfg, calibrated=not args.raw)

    try:
        with FrameGrabber(
            dev,
            buffer_count=camera_cfg.buffer_count,
            drop_policy=camera_cfg.drop_policy,
        ) as grabber:
            threading.Thread(target=_stop_on_enter, args=(grabber,), daemon=True).start()

            last_print = time.time()
            frames_iter = grabber.frames(timeout_s=2.0)

            win = "Basler Preview (Mono8)"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 1200, 800)
            cv2.moveWindow(win, 50, 50)
            cv2.waitKey(1)

            while grabber.is_running():
                try:
                    frame = next(frames_iter)
                except TimeoutError as e:
                    print(f"[TIMEOUT] {e} | stats={grabber.stats.snapshot()}")
                    continue
                except RuntimeError as e:
                    print(f"[RUNTIME ERROR] {e}")
                    break

                img = frame.image

                # overlay minimal info
                cv2.putText(img, f"id={frame.frame_id}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2)
                cal = (frame.camera_meta or {}).get("calibration", {})
                if isinstance(cal, dict) and cal.get("applied", False):
                    cv2.putText(img, f"calib={cal.get('calib_id','?')}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
                else:
                    cv2.putText(img, "calib=OFF/NA", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)

                cv2.imshow(win, img)

                # 'q' to quit
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    grabber.stop()
                    break

                # periodic stats
                if time.time() - last_print > 2.0:
                    print("[STATS]", grabber.stats.snapshot())
                    last_print = time.time()

    except KeyboardInterrupt:
        print("KeyboardInterrupt -> stopping.")
    except RuntimeError as e:
        print(f"[RUNTIME ERROR] {e}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()