import sys
import os
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Optional, Dict
import importlib.util

from project_pfenning.calibration.legacy_leoni import cv_functions

# HERE.parents[0] = wrappers
# HERE.parents[1] = calibration
# HERE.parents[2] = project_pfenning
# HERE.parents[3] = src
# HERE.parents[4] = project_root (repo)

# path of cv_functions (.../calibration/wrappers)
HERE = Path(__file__).resolve().parent
LEGACY_DIR = HERE.parent / "legacy_leoni" # All of the legacy files lay here



class LegacyImportError(RuntimeError):
    """Raised when legacy modules cannot be imported"""

def _import_module_from_path(module_name: str, file_path: Path) -> ModuleType:
    """
    Function that imports a python module from the file path without changing sys.path globally
    :param module_name: the name of the file that needs to be imported ("cv_functions")
    :param file_path: for example: ( LEGACY_DIR / "cv_functions.py" )
    :return: python module that can be imported
    """
    if not file_path.exists():
        raise LegacyImportError(f"Legacy files not found: {file_path}")

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise LegacyImportError(f"Couldn't create import-spec for: {file_path}")

    # print("module imported")
    module = importlib.util.module_from_spec(spec)

    sys.modules[module_name] = module

    print("[IMPORT] exec_module ...", flush=True)
    spec.loader.exec_module(module)
    print("[IMPORT] done", flush=True)

    return module

# test Import
# _import_module_from_path("cv_functions", LEGACY_DIR / "cv_functions.py")


def _safe_exec_until_marker( #####################################################################################
        module_name: str,
        file_path: Path,
        stop_marker: str,
        extra_globals: Optional[Dict[str, Any]] = None,
) -> ModuleType:
    """
    Loads a legacy python file but executes only the part BEFORE the stop_marker.
    Use this if CV_statedetection.py has non-guarded main code at module level
    :param module_name:
    :param file_path:
    :param stop_marker:
    :param extra_globals:
    :return:
    """
    if not file_path.exists():
        raise LegacyImportError(f"Legacy files not found: {file_path}")

    lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines(True)

    cut_idx = None
    for i, line in enumerate(lines):
        if stop_marker in line:
            cut_idx = i
            break

    if cut_idx is None:
        raise LegacyImportError(f"Stop marker not found in {file_path}. Expected a line containing: {stop_marker!r}"
        )

    safe_src = "".join(lines[:cut_idx])

    module = ModuleType(module_name)
    module.__file__ = str(file_path)

    g = module.__dict__
    if extra_globals is not None:
        g.update(extra_globals)

    exec(compile(safe_src, str(file_path), "exec"), g, g)
    sys.modules[module_name] = module
    return module







@dataclass(frozen=True) #############################################################
class LegacyPaths:
    """
    Correct definition of the legacy paths.
    Expects following structure:
        src/project_pfenning/calibration/wrappers/legacy_wrappers.py
        src/project_pfenning/calibration/legacy_leoni/cv_functions.py
        src/project_pfenning/calibration/legacy_leoni/CV_statedetection.py
    """
    legacy_dir: Path

    @staticmethod
    def from_repo_layout() -> "LegacyPaths":
        this_file = Path(__file__).resolve()
        calibration_dir = this_file.parents[1] # .../src/calibration
        legacy_dir = calibration_dir / "legacy_leoni"
        return LegacyPaths(legacy_dir=legacy_dir)

    @property
    def cv_functions(self) -> Path:
        return self.legacy_dir/"cv_functions.py"

    @property
    def cv_statedetection(self) -> Path:
        return self.legacy_dir/"CV_statedetection.py"



class LegacyCalibrationWrapper:
    """
    Wrapper for a controlled inclusion of the legacy-cv-code

    - cv_functions: normal import
    - CV_statedetection: optionally "safe load" (definitions-only)
    """

    def __init__(
            self,
            paths: Optional[LegacyPaths]=None,
            *,
            safe_state_import: bool=True,
            stop_marker: str = "# ==== Main-Programm ====",
    ) -> None: ##################################################################################
        self.paths = paths or LegacyPaths.from_repo_layout()

        self.safe_state_import = safe_state_import
        self.stop_marker = stop_marker

        self._cv_functions: Optional[ModuleType] = None
        self._cv_statedetection: Optional[ModuleType] = None

    #####################
    ### module import ###
    #####################
    @property
    def cv_functions(self) -> ModuleType:
        if self._cv_functions is None:
            self._cv_functions = _import_module_from_path(
                "cv_functions",
                file_path=self.paths.cv_functions,
            )
        return self._cv_functions

    @property
    def cv_statedetection(self) -> ModuleType:
        if self._cv_statedetection is None:
            # making sure that "cv_functions" is available under this name, if "CV_statedetection" calls upon this with "import cv_functions" or "from cv_functions import * "
            _ = self._cv_functions
            sys.modules.setdefault("cv_functions", self._cv_functions)

            if self.safe_state_import:
                self._cv_statedetection = _safe_exec_until_marker(
                    "CV_statedetection",
                    file_path=self.paths.cv_statedetection,
                    stop_marker=self.stop_marker,
                )
            else:
                self._cv_statedetection = _import_module_from_path(
                    "CV_statedetection",
                    file_path=self.paths.cv_statedetection,
                )
        return self._cv_statedetection


    ################
    ### API ########
    ################

    def run_on_image(self, img_mono, timestamp: float = 0.0):
        """
        Convenience call into legacy run function
        :param img_mono:
        :param timestamp:
        :return:
        """
        mod = self.cv_statedetection
        if not hasattr(mod, "run_cv"):
            raise LegacyImportError(
                "Legacy module CV_statedetection does not provide 'run_cv'. "
                "Check stop_marker / safe_state_import configuration."
            )
        return mod.run_cv(img_mono, timestamp)



    ####################
    ### run function ###
    ####################
    def run_calibration(self):



        return


###################################################################################
# MUSS VOR JEDE KAMERABENUTZUNG!!!
# if use_cam_on and not PYLON_AVAILABLE:
#     raise RuntimeError("Pylon nicht verfügbar – lokaler Testmodus")
