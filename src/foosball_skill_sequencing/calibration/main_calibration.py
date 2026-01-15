from project_pfenning.calibration.wrappers.legacy_wrappers import LegacyCalibrationWrapper

w = LegacyCalibrationWrapper(safe_state_import=True)
assert w.cv_functions is not None
assert w.cv_statedetection is not None



#################################################################################
# ZIEL
########################

from project_pfenning.calibration.wrappers.legacy_wrappers import LegacyCalibrationWrapper

def main():
    cfg = LegacyConfig(...)
    state = LegacyState()

    img = load_mono_image(...)
    result, state = run_cv(img, timestamp=0.0, cfg=cfg, state=state)

    # persist results + metadata.json

if __name__ == "__main__":
    main()