# """
# Ziel:
#     > verifizieren, dass ``MockCameraDevice`` + ``FrameGrabber`` zusammen arbeiten
#     > sicherstellen, dass Frames kommen, IDs steigen, Shapes stimmen
#     > Stats plausibel sind (produce ~ delivered, dropped abhängig von Buffer/Delay)
# """
#
# # import threading
# from pathlib import Path
#
# from foosball_skill_sequencing.common.config_loader import select_domain_config
# from foosball_skill_sequencing.config_classes.camera_config import load_camera_config
#
# from foosball_skill_sequencing.camera_1.frame_grabber import FrameGrabber
# from foosball_skill_sequencing.camera_1.basler_device import BaslerDevice
#
#
# import threading
# import time
# import argparse
# import cv2
#
#
#
# def _stop_on_enter(grabber: FrameGrabber) -> None:
#     input("Press 'q'' to stop acquisition...\n")
#     grabber.stop()
#
#
# def main() -> None:
#     # config_path = get_config_path_from_repo_root("configs/camera/basler_default.yaml")
#     # print("path of config file:", config_path)
#
#     ap = argparse.ArgumentParser()
#     ap.add_argument(
#         "--camera-config",
#         default=None,
#         help="Override filename inside configs/camera/, e.g. basler_fast.yaml",
#     )
#     args = ap.parse_args()
#
#     configs_root = Path("configs")
#
#     selection = select_domain_config(
#         configs_root,
#         "camera",
#         override_filename=args.camera_config,
#         strict_active=True,
#     )
#
#     print(f"[CONFIG] camera source   : {selection.source}")
#     print(f"[CONFIG] camera active   : {selection.active_file}")
#     print(f"[CONFIG] camera resolved : {selection.resolved_file}")
#
#     camera_cfg = load_camera_config(selection.resolved_file)
#     # camera_cfg = load_camera_config(Path("configs/camera/basler_default.yaml"))
#     dev = BaslerDevice(camera_cfg)
#
#     try:
#         with FrameGrabber(
#                 dev,
#                 buffer_count=camera_cfg.buffer_count,
#                 drop_policy=camera_cfg.drop_policy,
#         ) as grabber:
#             threading.Thread(target=_stop_on_enter, args=(grabber,), daemon=True).start()
#
#             print("is_running right after start:", grabber.is_running())
#
#             last_print = time.time()
#
#             frames_iter = grabber.frames(timeout_s=2.0)
#
#             win = "Basler Preview (Mono8)"
#             cv2.namedWindow(win, cv2.WINDOW_NORMAL)  # resizable
#             cv2.resizeWindow(win, 1200, 800)  # initiale Fenstergroesse
#             cv2.moveWindow(win, 50, 50)  # optional: Position
#             cv2.waitKey(1)
#
#             while grabber.is_running():
#                 try:
#                     frame = next(frames_iter)
#                 except TimeoutError as e:
#                     print(f"[TIMEOUT] {e} | stats={grabber.stats.snapshot()}")
#                     continue
#                 except RuntimeError as e:
#                     print(f"[RUNTIME ERROR] {e}")
#                     break
#
#                 # Preview
#                 img = frame.image
#                 # Optional: Overlay minimal info
#                 cv2.putText(img, f"id={frame.frame_id}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2)
#                 cv2.imshow("Basler Preview (Mono8)", img)
#
#                 # 'q' to quit
#                 if (cv2.waitKey(1) & 0xFF) == ord("q"):
#                     grabber.stop()
#                     break
#
#                 # periodic stats
#                 if time.time() - last_print > 2.0:
#                     print("[STATS]", grabber.stats.snapshot())
#                     last_print = time.time()
#
#     except KeyboardInterrupt:
#         print("KeyboardInterrupt -> stopping.")
#     except RuntimeError as e:
#         # Hier landet z.B. "Producer thread stopped due to: ..."
#         print(f"[RUNTIME ERROR] {e}")
#     finally:
#         cv2.destroyAllWindows()
#
#
# if __name__ == "__main__":
#     main()
#
#
# # default:
# #     python src/foosball_skill_sequencing/tests/test_camera.py
# # override: (ohne active.yaml anzufassen)
# #     python src/foosball_skill_sequencing/tests/test_camera.py --camera-config basler_fast.yaml
#
