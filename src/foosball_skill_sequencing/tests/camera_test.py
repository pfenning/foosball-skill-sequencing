"""
Ziel:
    > verifizieren, dass ``MockCameraDevice`` + ``FrameGrabber`` zusammen arbeiten
    > sicherstellen, dass Frames kommen, IDs steigen, Shapes stimmen
    > Stats plausibel sind (produce ~ delivered, dropped abhängig von Buffer/Delay)
"""

# temporary local test (e.g., in a notebook or quick file)
# from foosball_skill_sequencing.camera_1 import FrameGrabber, MockCameraDevice
from foosball_skill_sequencing.camera_1.frame_grabber import FrameGrabber
from foosball_skill_sequencing.camera_1.simulation import MockCameraDevice
from foosball_skill_sequencing.camera_1.basler_device import BaslerDevice

# dev = MockCameraDevice(width=320, height=240, fps=20.0)

import threading
from foosball_skill_sequencing.camera_1.frame_grabber import FrameGrabber
from foosball_skill_sequencing.camera_1.basler_device import BaslerDevice


import threading
import time

import cv2



def _stop_on_enter(grabber: FrameGrabber) -> None:
    input("Press 'q'' to stop acquisition...\n")
    grabber.stop()


def main() -> None:
    camera_cfg = {
        "serial_number": None,  # setze hier ggf. deine Seriennummer als String
        "pixel_format": "Mono8",
        "exposure_time_us": 2500.0,
        "acquisition_fps": 70.0,
        "roi": {"width": 1432, "height": 900, "offset_x": 24, "offset_y": 96},
        "buffer_count": 10,
        "debug_on": True,
    }

    dev = BaslerDevice(camera_cfg)

    try:
        with FrameGrabber(dev, buffer_count=camera_cfg["buffer_count"], drop_policy="drop_oldest") as grabber:
            threading.Thread(target=_stop_on_enter, args=(grabber,), daemon=True).start()

            print("is_running right after start:", grabber.is_running())

            last_print = time.time()

            frames_iter = grabber.frames(timeout_s=2.0)

            win = "Basler Preview (Mono8)"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)  # resizable
            cv2.resizeWindow(win, 1200, 800)  # initiale Fenstergroesse
            cv2.moveWindow(win, 50, 50)  # optional: Position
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

                # Preview
                img = frame.image
                # Optional: Overlay minimal info
                cv2.putText(img, f"id={frame.frame_id}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2)
                cv2.imshow("Basler Preview (Mono8)", img)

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
        # Hier landet z.B. "Producer thread stopped due to: ..."
        print(f"[RUNTIME ERROR] {e}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
