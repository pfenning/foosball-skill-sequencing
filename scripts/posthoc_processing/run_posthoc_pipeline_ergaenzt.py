#
# """
# Run the complete posthoc processing waterfall over stored demonstration runs.
#
# The pipeline processes valid raw demonstration runs through the following levels:
#
#     trajectory -> filtered -> segmented -> representation
#
# DMP hyperparameter optimization is performed as an auxiliary skill-level step
# between segmentation and representation. It is intentionally not treated as a
# canonical dataset processing level.
#
# Filtering parameters are read from:
#
#     configs/posthoc_processing/filter_params.yaml
#
# Skill-specific DMP parameters are read from:
#
#     configs/posthoc_processing/dmp_params.yaml
#
# If --grid-search-done is not specified, the DMP grid search is executed once
# per selected session/skill after segmentation and before representation.
#
# Runs can be restricted by session, skill, and run identifier. Processing may
# also start at an intermediate level or stop after a selected level, provided
# that the required outputs of preceding stages already exist.
#
# Invalid runs stored outside the regular demonstration hierarchy are
# intentionally excluded from automatic run discovery.
# """
#
#
# # =============================================================================
# # Example commands
# # =============================================================================
#
# # Run from the repository root.
# #
# # Process all valid runs in the dataset through the complete pipeline:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2
# #
# # Process all valid runs of one session:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25
# #
# # Process all valid runs of one skill within one session:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007
# #
# # Process one specific run:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007 --run se-02_run_17-38-46
# #
# # Stop after trajectory generation:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --cut-after trajectory
# #
# # Stop after filtering:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --cut-after filtered
# #
# # Stop after segmentation:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --cut-after segmented
# #
# # Continue an already processed dataset starting at segmentation:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --start-at segmented
# #
# # Start directly at representation. Unless --grid-search-done is supplied,
# # the skill-specific DMP grid search is executed first:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --start-at representation
# #
# # Skip DMP grid search and use parameters already stored in dmp_params.yaml:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --grid-search-done
# #
# # Use CPU instead of the default CUDA device for trajectory detection:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --device cpu
# #
# # Use a different trimming configuration:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --trimming-config configs\posthoc_processing\trimming.yaml
# #
# # Disable generation of the DMP diagnostic plot:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --no-dmp-plot
# #
# # Abort the complete batch immediately when one run fails:
# #   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --stop-on-error
# #
# # Notes:
# # - --start-at and --cut-after are inclusive.
# # - Starting at an intermediate processing level requires the preceding
# #   processing artifacts to exist.
# # - Filtering parameters are always loaded from filter_params.yaml.
# # - DMP parameters are always loaded from dmp_params.yaml.
# # - The DMP grid search is executed once per session/skill, not once per run.
# # - The grid search runs only when representation is part of the selected
# #   processing range.
# # - --grid-search-done skips the grid search and requires an existing DMP
# #   configuration for every represented session/skill.
# # - Segmentation requires manual trimming limits in the trimming configuration.
# # - Representation is skipped if no segmented trajectory is available.
# # - Only valid runs below demonstration/<session>/<skill>/<run> are discovered.
#
#
# # =============================================================================
# # Imports and repository setup
# # =============================================================================
#
# import argparse
# from dataclasses import dataclass
# from pathlib import Path
# import sys
# from typing import Any
#
# import yaml
#
#
# REPO_ROOT = Path(
#     __file__
# ).resolve().parents[2]
#
# SRC_ROOT = (
#     REPO_ROOT
#     / "src"
# )
#
# for path in (
#     REPO_ROOT,
#     SRC_ROOT,
# ):
#
#     if str(path) not in sys.path:
#         sys.path.insert(
#             0,
#             str(path),
#         )
#
#
# from scripts.posthoc_processing.param_analysing.run_dmp_grid_search import (
#     run_skill_grid_search,
# )
#
# from src.foosball_skill_sequencing.dataset_acquisition.directories_counter_setup.data_layout import (
#     build_processing_level_paths,
#     build_run_layout,
# )
#
# from src.foosball_skill_sequencing.posthoc_processing.calibration_resolver import (
#     resolve_calibration_for_run,
# )
#
# from src.foosball_skill_sequencing.posthoc_processing.filtering import (
#     FilterParams,
#     filter_trajectory,
# )
#
# from src.foosball_skill_sequencing.posthoc_processing.representation import (
#     build_representation,
# )
#
# from src.foosball_skill_sequencing.posthoc_processing.segmentation import (
#     get_trim_range,
#     load_trimming_config,
#     segment_trajectory,
# )
#
# from src.foosball_skill_sequencing.posthoc_processing.trajectory import (
#     build_trajectory,
# )
#
# from src.foosball_skill_sequencing.meta_templates.dictionary import (
#     initialize_dictionary,
#     update_dictionary_from_metadata,
# )
#
# from src.foosball_skill_sequencing.meta_templates.skill_catalog import (
#     initialize_skill_catalog,
#     update_skill_catalog_for_run,
# )
#
#
# # =============================================================================
# # Canonical repository configuration
# # =============================================================================
#
# FILTER_PARAMS_PATH = (
#     REPO_ROOT
#     / "configs"
#     / "posthoc_processing"
#     / "filter_params.yaml"
# )
#
# DMP_PARAMS_PATH = (
#     REPO_ROOT
#     / "configs"
#     / "posthoc_processing"
#     / "dmp_params.yaml"
# )
#
#
# # =============================================================================
# # Pipeline definition
# # =============================================================================
#
# PIPELINE_ORDER = (
#     "trajectory",
#     "filtered",
#     "segmented",
#     "representation",
# )
#
#
# # =============================================================================
# # Data structures
# # =============================================================================
#
# @dataclass(frozen=True)
# class RunRef:
#     """Identify one valid demonstration run within the dataset hierarchy."""
#
#     session_id: str
#     skill_id: str
#     run_id: str
#
#
# @dataclass(frozen=True)
# class DMPParams:
#     """Store one skill-specific DMP configuration."""
#
#     num_rbfs: int
#     gain_scale: float
#     tau_scale: float
#     weight_scale: float
#     kernel: str
#
#
# # =============================================================================
# # Configuration loading
# # =============================================================================
#
# def _load_yaml_mapping(
#     path: Path,
# ) -> dict[str, Any]:
#     """
#     Load a YAML file and require a mapping at its root.
#
#     :param path: YAML configuration path.
#
#     :return dict[str, Any]: Parsed YAML mapping.
#
#     :raise FileNotFoundError: If the configuration file does not exist.
#     :raise ValueError: If the YAML root is not a mapping.
#     """
#
#     path = Path(
#         path
#     )
#
#     if not path.is_file():
#
#         raise FileNotFoundError(
#             f"Configuration file not found: {path}"
#         )
#
#     with path.open(
#         "r",
#         encoding="utf-8",
#     ) as file:
#
#         data = yaml.safe_load(
#             file
#         )
#
#     if not isinstance(
#         data,
#         dict,
#     ):
#
#         raise ValueError(
#             "Configuration must contain a YAML mapping: "
#             f"{path}"
#         )
#
#     return data
#
#
# def load_filter_params(
#     path: Path = FILTER_PARAMS_PATH,
# ) -> FilterParams:
#     """
#     Load filtering parameters from the canonical repository configuration.
#
#     No hard-coded fallback values are used.
#
#     Expected structure:
#
#         Kalman_filter:
#           eta: 10000.0
#           var: 0.01
#         Savitzky_golay:
#           window_length: 21
#           polyorder: 3
#
#     :param path: Filtering configuration path.
#
#     :return FilterParams: Validated filtering parameters.
#     """
#
#     data = _load_yaml_mapping(
#         path
#     )
#
#     try:
#
#         kalman = data[
#             "Kalman_filter"
#         ]
#
#         savgol = data[
#             "Savitzky_golay"
#         ]
#
#         params = FilterParams(
#             kalman_eta=float(
#                 kalman[
#                     "eta"
#                 ]
#             ),
#             kalman_var=float(
#                 kalman[
#                     "var"
#                 ]
#             ),
#             savgol_window_length=int(
#                 savgol[
#                     "window_length"
#                 ]
#             ),
#             savgol_polyorder=int(
#                 savgol[
#                     "polyorder"
#                 ]
#             ),
#         )
#
#     except (
#         KeyError,
#         TypeError,
#         ValueError,
#     ) as exc:
#
#         raise ValueError(
#             "Invalid filtering configuration in "
#             f"{path}. Expected keys: "
#             "Kalman_filter.eta, Kalman_filter.var, "
#             "Savitzky_golay.window_length, "
#             "Savitzky_golay.polyorder."
#         ) from exc
#
#     return params
#
#
# def load_dmp_params(
#     *,
#     session_id: str,
#     skill_id: str,
#     path: Path = DMP_PARAMS_PATH,
# ) -> DMPParams:
#     """
#     Load the selected DMP configuration for one session and skill.
#
#     The configuration must have been generated by the DMP grid search.
#     No fallback parameter values are used.
#
#     Expected structure:
#
#         session-01_2026-08-24:
#           skill_004:
#             num_rbfs: 200
#             gain_scale: 10.0
#             tau_scale: 1.0
#             weight_scale: 1.0
#             kernel: gaussian
#
#     :param session_id: Acquisition session identifier.
#     :param skill_id: Skill identifier.
#     :param path: DMP parameter configuration path.
#
#     :return DMPParams: Selected DMP parameters.
#
#     :raise KeyError: If no configuration exists for the session/skill.
#     """
#
#     data = _load_yaml_mapping(
#         path
#     )
#
#     try:
#
#         params = data[
#             session_id
#         ][
#             skill_id
#         ]
#
#         result = DMPParams(
#             num_rbfs=int(
#                 params[
#                     "num_rbfs"
#                 ]
#             ),
#             gain_scale=float(
#                 params[
#                     "gain_scale"
#                 ]
#             ),
#             tau_scale=float(
#                 params[
#                     "tau_scale"
#                 ]
#             ),
#             weight_scale=float(
#                 params[
#                     "weight_scale"
#                 ]
#             ),
#             kernel=str(
#                 params[
#                     "kernel"
#                 ]
#             ),
#         )
#
#     except (
#         KeyError,
#         TypeError,
#         ValueError,
#     ) as exc:
#
#         raise KeyError(
#             "No valid DMP configuration found for "
#             f"{session_id}/{skill_id} in {path}. "
#             "Run the DMP grid search first or omit "
#             "--grid-search-done."
#         ) from exc
#
#     return result
#
#
# # =============================================================================
# # Run discovery
# # =============================================================================
#
# def discover_runs(
#     data_root: Path,
#     *,
#     session_filter: str | None = None,
#     skill_filter: str | None = None,
#     run_filter: str | None = None,
# ) -> list[RunRef]:
#     """
#     Discover valid raw demonstration runs matching optional hierarchy filters.
#
#     A run is considered available when its raw metadata file, frame-mapping
#     CSV, and raw-chunk directory are present. Invalid runs stored outside the
#     regular demonstration hierarchy are intentionally not searched.
#
#     :param data_root: Dataset root directory.
#     :param session_filter: Optional exact session identifier.
#     :param skill_filter: Optional exact skill identifier.
#     :param run_filter: Optional exact run identifier.
#
#     :return list[RunRef]: Matching valid demonstration runs.
#     """
#
#     demonstration_root = (
#         Path(data_root)
#         / "demonstration"
#     )
#
#     if not demonstration_root.is_dir():
#
#         raise FileNotFoundError(
#             "demonstration directory not found: "
#             f"{demonstration_root}"
#         )
#
#     runs = []
#
#     for session_dir in sorted(
#         demonstration_root.glob(
#             "session-*"
#         )
#     ):
#
#         if not session_dir.is_dir():
#             continue
#
#         if (
#             session_filter
#             and session_dir.name != session_filter
#         ):
#             continue
#
#         for skill_dir in sorted(
#             session_dir.glob(
#                 "skill_*"
#             )
#         ):
#
#             if not skill_dir.is_dir():
#                 continue
#
#             if (
#                 skill_filter
#                 and skill_dir.name != skill_filter
#             ):
#                 continue
#
#             for run_dir in sorted(
#                 skill_dir.iterdir()
#             ):
#
#                 if not run_dir.is_dir():
#                     continue
#
#                 if (
#                     run_filter
#                     and run_dir.name != run_filter
#                 ):
#                     continue
#
#                 raw_meta = (
#                     run_dir
#                     / f"{run_dir.name}_raw.meta.json"
#                 )
#
#                 frames_csv = (
#                     run_dir
#                     / f"{run_dir.name}_frames.csv"
#                 )
#
#                 raw_chunks = (
#                     run_dir
#                     / "raw_chunks"
#                 )
#
#                 if (
#                     raw_meta.is_file()
#                     and frames_csv.is_file()
#                     and raw_chunks.is_dir()
#                 ):
#
#                     runs.append(
#                         RunRef(
#                             session_id=
#                                 session_dir.name,
#
#                             skill_id=
#                                 skill_dir.name,
#
#                             run_id=
#                                 run_dir.name,
#                         )
#                     )
#
#     return runs
#
#
# # =============================================================================
# # Dataset documentation
# # =============================================================================
#
# def initialize_dataset_documentation(
#     data_root: Path,
# ) -> None:
#     """
#     Initialize dataset-wide documentation before posthoc processing.
#
#     Existing RAW and derived metadata are scanned so both documents reflect
#     the complete dataset state already available at pipeline start.
#     """
#
#     dictionary_path = initialize_dictionary(
#         data_root
#     )
#
#     skill_catalog_path = initialize_skill_catalog(
#         data_root
#     )
#
#     print(
#         "[META] dictionary: "
#         f"{dictionary_path}"
#     )
#
#     print(
#         "[META] skill catalog: "
#         f"{skill_catalog_path}"
#     )
#
#
# def update_dataset_documentation(
#     *,
#     data_root: Path,
#     session_id: str,
#     skill_id: str,
#     run_id: str,
#     metadata_path: Path,
# ) -> None:
#     """Update dataset-wide documentation after one successful stage."""
#
#     update_dictionary_from_metadata(
#         data_root=
#             data_root,
#
#         metadata_path=
#             metadata_path,
#     )
#
#     update_skill_catalog_for_run(
#         data_root=
#             data_root,
#
#         session_id=
#             session_id,
#
#         skill_id=
#             skill_id,
#
#         run_id=
#             run_id,
#
#         metadata_path=
#             metadata_path,
#     )
#
#
# # =============================================================================
# # Pipeline stage selection
# # =============================================================================
#
# def selected_stages(
#     start_at: str,
#     cut_after: str | None,
# ) -> tuple[str, ...]:
#     """
#     Select the inclusive section of the processing waterfall to execute.
#
#     :param start_at: First processing level to execute.
#     :param cut_after: Optional final processing level.
#
#     :return tuple[str, ...]: Selected ordered processing levels.
#
#     :raise ValueError: If the requested final stage precedes the start stage.
#     """
#
#     start_index = PIPELINE_ORDER.index(
#         start_at
#     )
#
#     end_index = (
#         PIPELINE_ORDER.index(
#             cut_after
#         )
#         if cut_after is not None
#         else len(
#             PIPELINE_ORDER
#         ) - 1
#     )
#
#     if end_index < start_index:
#
#         raise ValueError(
#             f"--cut-after {cut_after} is before "
#             f"--start-at {start_at}."
#         )
#
#     return PIPELINE_ORDER[
#         start_index:
#         end_index + 1
#     ]
#
#
# # =============================================================================
# # Grid-search preparation
# # =============================================================================
#
# def _skill_keys(
#     runs: list[RunRef],
# ) -> list[tuple[str, str]]:
#     """Return unique session/skill pairs in deterministic order."""
#
#     return sorted(
#         {
#             (
#                 ref.session_id,
#                 ref.skill_id,
#             )
#
#             for ref in runs
#         }
#     )
#
#
# def _segmented_input_available(
#     *,
#     data_root: Path,
#     ref: RunRef,
# ) -> bool:
#     """Return whether the segmented CSV and metadata exist for one run."""
#
#     segmented = build_processing_level_paths(
#         data_root,
#         ref.session_id,
#         ref.skill_id,
#         ref.run_id,
#         "segmented",
#     )
#
#     return (
#         segmented.data_file.is_file()
#         and segmented.metadata_file.is_file()
#     )
#
#
# def require_complete_skill_segmentation(
#     *,
#     data_root: Path,
#     session_id: str,
#     skill_id: str,
# ) -> None:
#     """
#     Require segmented trajectories for all valid runs of one skill.
#
#     DMP hyperparameters are selected skill-wide. Running the grid search on
#     only a partially segmented skill would make the selected configuration
#     depend on an incomplete subset of demonstrations.
#
#     :param data_root: Dataset root.
#     :param session_id: Session identifier.
#     :param skill_id: Skill identifier.
#
#     :raise RuntimeError: If at least one valid run has no segmented output.
#     """
#
#     skill_runs = discover_runs(
#         data_root,
#         session_filter=
#             session_id,
#
#         skill_filter=
#             skill_id,
#     )
#
#     missing = []
#
#     for ref in skill_runs:
#
#         if not _segmented_input_available(
#             data_root=data_root,
#             ref=ref,
#         ):
#
#             missing.append(
#                 ref.run_id
#             )
#
#     if missing:
#
#         missing_text = ", ".join(
#             missing
#         )
#
#         raise RuntimeError(
#             "Cannot run the skill-wide DMP grid search for "
#             f"{session_id}/{skill_id}. "
#             "Segmented trajectories are missing for the following "
#             f"valid runs: {missing_text}"
#         )
#
#
# # =============================================================================
# # Argument parser
# # =============================================================================
#
# def build_arg_parser(
# ) -> argparse.ArgumentParser:
#     """Create the command-line parser for posthoc batch processing."""
#
#     parser = argparse.ArgumentParser(
#         description=(
#             "Posthoc waterfall: trajectory -> filtered -> segmented -> "
#             "representation. RAW acquisition is assumed to be complete."
#         )
#     )
#
#     parser.add_argument(
#         "data_root",
#         type=Path,
#     )
#
#     parser.add_argument(
#         "--session",
#         type=str,
#         default=None,
#     )
#
#     parser.add_argument(
#         "--skill",
#         type=str,
#         default=None,
#     )
#
#     parser.add_argument(
#         "--run",
#         type=str,
#         default=None,
#     )
#
#     parser.add_argument(
#         "--start-at",
#         choices=PIPELINE_ORDER,
#         default="trajectory",
#         help=(
#             "First processing level to execute. "
#             "Default: trajectory."
#         ),
#     )
#
#     parser.add_argument(
#         "--cut-after",
#         choices=PIPELINE_ORDER,
#         default=None,
#         help="Optional last processing level to execute.",
#     )
#
#     parser.add_argument(
#         "--trimming-config",
#         type=Path,
#         default=(
#             REPO_ROOT
#             / "configs"
#             / "posthoc_processing"
#             / "trimming.yaml"
#         ),
#     )
#
#     parser.add_argument(
#         "--device",
#         type=str,
#         default="cuda:0",
#     )
#
#     parser.add_argument(
#         "--grid-search-done",
#         action="store_true",
#         default=False,
#         help=(
#             "Skip the skill-specific DMP grid search and use existing "
#             "parameters from configs/posthoc_processing/dmp_params.yaml. "
#             "Default: grid search has not yet been performed."
#         ),
#     )
#
#     parser.add_argument(
#         "--no-dmp-plot",
#         action="store_true",
#     )
#
#     parser.add_argument(
#         "--stop-on-error",
#         action="store_true",
#         help="Abort the complete batch at the first failed run.",
#     )
#
#     return parser
#
#
# # =============================================================================
# # Main pipeline
# # =============================================================================
#
# def main(
# ) -> int:
#     """Execute the selected posthoc processing stages."""
#
#     args = build_arg_parser().parse_args()
#
#     repo_root = REPO_ROOT.resolve()
#
#     data_root = (
#         args.data_root
#         .expanduser()
#         .resolve()
#     )
#
#     stages = selected_stages(
#         args.start_at,
#         args.cut_after,
#     )
#
#     # -------------------------------------------------------------------------
#     # Load only configurations required by the selected processing range.
#     # -------------------------------------------------------------------------
#
#     filter_params = None
#
#     if "filtered" in stages:
#
#         filter_params = load_filter_params(
#             FILTER_PARAMS_PATH
#         )
#
#         print(
#             "[CONFIG] filtering: "
#             f"{FILTER_PARAMS_PATH}"
#         )
#
#     trimming_config_path = (
#         args.trimming_config
#         .expanduser()
#         .resolve()
#     )
#
#     trim_config = None
#
#     if "segmented" in stages:
#
#         trim_config = load_trimming_config(
#             trimming_config_path
#         )
#
#     # -------------------------------------------------------------------------
#     # Initialize dataset-wide documentation.
#     # -------------------------------------------------------------------------
#
#     initialize_dataset_documentation(
#         data_root
#     )
#
#     # -------------------------------------------------------------------------
#     # Discover requested valid runs.
#     # -------------------------------------------------------------------------
#
#     runs = discover_runs(
#         data_root,
#         session_filter=
#             args.session,
#
#         skill_filter=
#             args.skill,
#
#         run_filter=
#             args.run,
#     )
#
#     if not runs:
#
#         print(
#             "No matching runs found."
#         )
#
#         return 0
#
#     print(
#         f"Found {len(runs)} run(s)."
#     )
#
#     print(
#         "Stages: "
#         + " -> ".join(
#             stages
#         )
#     )
#
#     if "representation" in stages:
#
#         print(
#             "DMP grid search: "
#             + (
#                 "skip; use existing configuration"
#                 if args.grid_search_done
#                 else "required before representation"
#             )
#         )
#
#     failures: list[RunRef] = []
#
#     failed_runs: set[RunRef] = set()
#
#     # =========================================================================
#     # Phase 1:
#     # trajectory -> filtered -> segmented
#     #
#     # Representation is intentionally deferred until all selected runs have
#     # completed segmentation. This creates the required skill-level barrier
#     # before DMP hyperparameter optimization.
#     # =========================================================================
#
#     preprocessing_stages = tuple(
#         stage
#         for stage in stages
#         if stage != "representation"
#     )
#
#     if preprocessing_stages:
#
#         for index, ref in enumerate(
#             runs,
#             start=1,
#         ):
#
#             print(
#                 "\n"
#                 + "=" * 90
#             )
#
#             print(
#                 f"[{index}/{len(runs)}] "
#                 f"{ref.session_id} / "
#                 f"{ref.skill_id} / "
#                 f"{ref.run_id}"
#             )
#
#             print(
#                 "=" * 90
#             )
#
#             raw_layout = build_run_layout(
#                 data_root,
#                 ref.session_id,
#                 ref.skill_id,
#                 ref.run_id,
#             )
#
#             trajectory = build_processing_level_paths(
#                 data_root,
#                 ref.session_id,
#                 ref.skill_id,
#                 ref.run_id,
#                 "trajectory",
#             )
#
#             filtered = build_processing_level_paths(
#                 data_root,
#                 ref.session_id,
#                 ref.skill_id,
#                 ref.run_id,
#                 "filtered",
#             )
#
#             segmented = build_processing_level_paths(
#                 data_root,
#                 ref.session_id,
#                 ref.skill_id,
#                 ref.run_id,
#                 "segmented",
#             )
#
#             try:
#
#                 # -------------------------------------------------------------
#                 # Trajectory
#                 # -------------------------------------------------------------
#
#                 if "trajectory" in stages:
#
#                     trajectory.create_directories()
#
#                     calibration = resolve_calibration_for_run(
#                         repo_root=
#                             repo_root,
#
#                         raw_metadata_path=
#                             raw_layout.metadata.run_json,
#                     )
#
#                     build_trajectory(
#                         repo_root=
#                             repo_root,
#
#                         data_root=
#                             data_root,
#
#                         session_id=
#                             ref.session_id,
#
#                         skill_id=
#                             ref.skill_id,
#
#                         run_id=
#                             ref.run_id,
#
#                         raw_chunks_dir=
#                             raw_layout.raw.raw_chunks_dir,
#
#                         frames_csv=
#                             raw_layout.raw.frames_csv,
#
#                         raw_metadata_path=
#                             raw_layout.metadata.run_json,
#
#                         output_csv=
#                             trajectory.data_file,
#
#                         output_metadata=
#                             trajectory.metadata_file,
#
#                         state_detection_dir=
#                             trajectory.state_detection_dir,
#
#                         calibration=
#                             calibration,
#
#                         device=
#                             args.device,
#                     )
#
#                     update_dataset_documentation(
#                         data_root=
#                             data_root,
#
#                         session_id=
#                             ref.session_id,
#
#                         skill_id=
#                             ref.skill_id,
#
#                         run_id=
#                             ref.run_id,
#
#                         metadata_path=
#                             trajectory.metadata_file,
#                     )
#
#                     print(
#                         f"[OK] trajectory: {trajectory.data_file}"
#                     )
#
#                 # -------------------------------------------------------------
#                 # Filtering
#                 # -------------------------------------------------------------
#
#                 if "filtered" in stages:
#
#                     if (
#                         not trajectory.data_file.is_file()
#                         or not trajectory.metadata_file.is_file()
#                     ):
#
#                         raise FileNotFoundError(
#                             "Trajectory input is incomplete for "
#                             f"{ref.run_id}."
#                         )
#
#                     if filter_params is None:
#
#                         raise RuntimeError(
#                             "Filtering parameters were not loaded."
#                         )
#
#                     filtered.create_directories()
#
#                     filter_trajectory(
#                         repo_root=
#                             repo_root,
#
#                         data_root=
#                             data_root,
#
#                         session_id=
#                             ref.session_id,
#
#                         skill_id=
#                             ref.skill_id,
#
#                         run_id=
#                             ref.run_id,
#
#                         input_csv=
#                             trajectory.data_file,
#
#                         source_metadata=
#                             trajectory.metadata_file,
#
#                         output_csv=
#                             filtered.data_file,
#
#                         output_metadata=
#                             filtered.metadata_file,
#
#                         params=
#                             filter_params,
#                     )
#
#                     update_dataset_documentation(
#                         data_root=
#                             data_root,
#
#                         session_id=
#                             ref.session_id,
#
#                         skill_id=
#                             ref.skill_id,
#
#                         run_id=
#                             ref.run_id,
#
#                         metadata_path=
#                             filtered.metadata_file,
#                     )
#
#                     print(
#                         f"[OK] filtered: {filtered.data_file}"
#                     )
#
#                 # -------------------------------------------------------------
#                 # Segmentation
#                 # -------------------------------------------------------------
#
#                 if "segmented" in stages:
#
#                     if (
#                         not filtered.data_file.is_file()
#                         or not filtered.metadata_file.is_file()
#                     ):
#
#                         raise FileNotFoundError(
#                             "Filtered input is incomplete for "
#                             f"{ref.run_id}."
#                         )
#
#                     if trim_config is None:
#
#                         raise RuntimeError(
#                             "Trimming configuration was not loaded."
#                         )
#
#                     trim_range = get_trim_range(
#                         trim_config,
#
#                         session_id=
#                             ref.session_id,
#
#                         skill_id=
#                             ref.skill_id,
#
#                         run_id=
#                             ref.run_id,
#                     )
#
#                     if trim_range is None:
#
#                         print(
#                             "[SKIP] segmented: "
#                             "no manual trimming limits available."
#                         )
#
#                         continue
#
#                     segmented.create_directories()
#
#                     (
#                         start_frame,
#                         end_frame,
#                     ) = trim_range
#
#                     segment_trajectory(
#                         repo_root=
#                             repo_root,
#
#                         data_root=
#                             data_root,
#
#                         session_id=
#                             ref.session_id,
#
#                         skill_id=
#                             ref.skill_id,
#
#                         run_id=
#                             ref.run_id,
#
#                         input_csv=
#                             filtered.data_file,
#
#                         source_metadata=
#                             filtered.metadata_file,
#
#                         output_csv=
#                             segmented.data_file,
#
#                         output_metadata=
#                             segmented.metadata_file,
#
#                         skill_logging_path=
#                             raw_layout.metadata.skill_logging_json,
#
#                         trimming_config_path=
#                             trimming_config_path,
#
#                         start_frame=
#                             start_frame,
#
#                         end_frame=
#                             end_frame,
#                     )
#
#                     update_dataset_documentation(
#                         data_root=
#                             data_root,
#
#                         session_id=
#                             ref.session_id,
#
#                         skill_id=
#                             ref.skill_id,
#
#                         run_id=
#                             ref.run_id,
#
#                         metadata_path=
#                             segmented.metadata_file,
#                     )
#
#                     print(
#                         f"[OK] segmented: {segmented.data_file}"
#                     )
#
#             except Exception as exc:
#
#                 failures.append(
#                     ref
#                 )
#
#                 failed_runs.add(
#                     ref
#                 )
#
#                 print(
#                     f"[ERROR] "
#                     f"{type(exc).__name__}: {exc}"
#                 )
#
#                 if args.stop_on_error:
#                     raise
#
#     # =========================================================================
#     # Phase 2:
#     # DMP grid search
#     #
#     # This is a skill-level auxiliary analysis and therefore runs only once
#     # per session/skill after segmentation has completed.
#     # =========================================================================
#
#     dmp_params_by_skill: dict[
#         tuple[str, str],
#         DMPParams,
#     ] = {}
#
#     if "representation" in stages:
#
#         print(
#             "\n"
#             + "=" * 90
#         )
#
#         print(
#             "DMP PARAMETER PREPARATION"
#         )
#
#         print(
#             "=" * 90
#         )
#
#         available_runs = [
#             ref
#             for ref in runs
#             if ref not in failed_runs
#         ]
#
#         for (
#             session_id,
#             skill_id,
#         ) in _skill_keys(
#             available_runs
#         ):
#
#             skill_refs = [
#                 ref
#                 for ref in available_runs
#                 if (
#                     ref.session_id == session_id
#                     and ref.skill_id == skill_id
#                 )
#             ]
#
#             segmented_refs = [
#                 ref
#                 for ref in skill_refs
#                 if _segmented_input_available(
#                     data_root=data_root,
#                     ref=ref,
#                 )
#             ]
#
#             if not segmented_refs:
#
#                 print(
#                     "[SKIP] DMP parameter preparation: "
#                     f"no segmented trajectories available for "
#                     f"{session_id}/{skill_id}."
#                 )
#
#                 continue
#
#             try:
#
#                 if not args.grid_search_done:
#
#                     # Ensure the grid search represents the complete valid
#                     # demonstration set of the skill rather than a partial
#                     # subset that happened to be processed in this command.
#                     require_complete_skill_segmentation(
#                         data_root=
#                             data_root,
#
#                         session_id=
#                             session_id,
#
#                         skill_id=
#                             skill_id,
#                     )
#
#                     print(
#                         "\n"
#                         f"[GRID SEARCH] "
#                         f"{session_id} / {skill_id}"
#                     )
#
#                     run_skill_grid_search(
#                         data_root=
#                             data_root,
#
#                         session_id=
#                             session_id,
#
#                         skill_id=
#                             skill_id,
#
#                         verbose_fit=
#                             False,
#
#                         restart=
#                             False,
#                     )
#
#                 # Always read the selected parameters from the canonical
#                 # configuration, regardless of whether the grid search was
#                 # executed now or previously.
#                 dmp_params = load_dmp_params(
#                     session_id=
#                         session_id,
#
#                     skill_id=
#                         skill_id,
#
#                     path=
#                         DMP_PARAMS_PATH,
#                 )
#
#                 dmp_params_by_skill[
#                     (
#                         session_id,
#                         skill_id,
#                     )
#                 ] = dmp_params
#
#                 print(
#                     "[CONFIG] DMP parameters: "
#                     f"{session_id}/{skill_id} -> "
#                     f"rbfs={dmp_params.num_rbfs}, "
#                     f"gain={dmp_params.gain_scale}, "
#                     f"tau={dmp_params.tau_scale}, "
#                     f"weight_scale={dmp_params.weight_scale}, "
#                     f"kernel={dmp_params.kernel}"
#                 )
#
#             except Exception as exc:
#
#                 print(
#                     f"[ERROR] DMP parameter preparation for "
#                     f"{session_id}/{skill_id}: "
#                     f"{type(exc).__name__}: {exc}"
#                 )
#
#                 for ref in skill_refs:
#
#                     if ref not in failed_runs:
#
#                         failures.append(
#                             ref
#                         )
#
#                         failed_runs.add(
#                             ref
#                         )
#
#                 if args.stop_on_error:
#                     raise
#
#     # =========================================================================
#     # Phase 3:
#     # Representation
#     # =========================================================================
#
#     if "representation" in stages:
#
#         print(
#             "\n"
#             + "=" * 90
#         )
#
#         print(
#             "REPRESENTATION"
#         )
#
#         print(
#             "=" * 90
#         )
#
#         for index, ref in enumerate(
#             runs,
#             start=1,
#         ):
#
#             if ref in failed_runs:
#                 continue
#
#             print(
#                 "\n"
#                 + "-" * 90
#             )
#
#             print(
#                 f"[{index}/{len(runs)}] "
#                 f"{ref.session_id} / "
#                 f"{ref.skill_id} / "
#                 f"{ref.run_id}"
#             )
#
#             segmented = build_processing_level_paths(
#                 data_root,
#                 ref.session_id,
#                 ref.skill_id,
#                 ref.run_id,
#                 "segmented",
#             )
#
#             representation = build_processing_level_paths(
#                 data_root,
#                 ref.session_id,
#                 ref.skill_id,
#                 ref.run_id,
#                 "representation",
#             )
#
#             if (
#                 not segmented.data_file.is_file()
#                 or not segmented.metadata_file.is_file()
#             ):
#
#                 print(
#                     "[SKIP] representation: "
#                     "segmented input is not available."
#                 )
#
#                 continue
#
#             try:
#
#                 dmp_params = dmp_params_by_skill[
#                     (
#                         ref.session_id,
#                         ref.skill_id,
#                     )
#                 ]
#
#                 representation.create_directories()
#
#                 build_representation(
#                     repo_root=
#                         repo_root,
#
#                     data_root=
#                         data_root,
#
#                     session_id=
#                         ref.session_id,
#
#                     skill_id=
#                         ref.skill_id,
#
#                     run_id=
#                         ref.run_id,
#
#                     input_csv=
#                         segmented.data_file,
#
#                     source_metadata=
#                         segmented.metadata_file,
#
#                     output_dir=
#                         representation.run_dir,
#
#                     output_metadata=
#                         representation.metadata_file,
#
#                     num_rbfs=
#                         dmp_params.num_rbfs,
#
#                     kernel=
#                         dmp_params.kernel,
#
#                     gain_scale=
#                         dmp_params.gain_scale,
#
#                     tau_scale=
#                         dmp_params.tau_scale,
#
#                     weight_scale=
#                         dmp_params.weight_scale,
#
#                     make_plot=
#                         not args.no_dmp_plot,
#                 )
#
#                 update_dataset_documentation(
#                     data_root=
#                         data_root,
#
#                     session_id=
#                         ref.session_id,
#
#                     skill_id=
#                         ref.skill_id,
#
#                     run_id=
#                         ref.run_id,
#
#                     metadata_path=
#                         representation.metadata_file,
#                 )
#
#                 print(
#                     "[OK] representation: "
#                     f"{representation.run_dir}"
#                 )
#
#             except Exception as exc:
#
#                 failures.append(
#                     ref
#                 )
#
#                 failed_runs.add(
#                     ref
#                 )
#
#                 print(
#                     f"[ERROR] "
#                     f"{type(exc).__name__}: {exc}"
#                 )
#
#                 if args.stop_on_error:
#                     raise
#
#     # =========================================================================
#     # Final status
#     # =========================================================================
#
#     if failures:
#
#         print(
#             "\nFailed runs:"
#         )
#
#         unique_failures = []
#
#         for ref in failures:
#
#             if ref not in unique_failures:
#                 unique_failures.append(
#                     ref
#                 )
#
#         for ref in unique_failures:
#
#             print(
#                 f"  - "
#                 f"{ref.session_id}/"
#                 f"{ref.skill_id}/"
#                 f"{ref.run_id}"
#             )
#
#         return 1
#
#     print(
#         "\nPosthoc pipeline completed successfully."
#     )
#
#     return 0
#
#
# if __name__ == "__main__":
#
#     raise SystemExit(
#         main()
#     )
#
#

"""
Run the complete posthoc processing waterfall over stored demonstration runs.
The pipeline processes valid raw demonstration runs through the following levels:
    trajectory -> filtered -> segmented -> representation

Runs can be restricted by session, skill, and run identifier. Processing may also start at an intermediate level or stop after a selected level, provided that the required outputs of preceding stages already exist.

Invalid runs stored outside the regular demonstration hierarchy are intentionally excluded from automatic run discovery.
"""

# =============================================================================
# Example commands
# =============================================================================
#
# Run from the repository root.
#
# Process all valid runs in the dataset through the complete pipeline:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2
#
# Process all valid runs of one session:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25
#
# Process all valid runs of one skill within one session:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007
#
# Process one specific run:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007 --run se-02_run_17-38-46
#
# Stop after trajectory generation:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007 --run se-02_run_17-38-46 --cut-after trajectory
#
# Stop after filtering:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007 --run se-02_run_17-38-46 --cut-after filtered
#
# Continue an already processed run starting at segmentation:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007 --run se-02_run_17-38-46 --start-at segmented
#
# Execute only filtering:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007 --run se-02_run_17-38-46 --start-at filtered --cut-after filtered
#
# Use CPU instead of the default CUDA device for trajectory detection:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --device cpu
#
# Use a different trimming configuration:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --trimming-config configs\_posthoc_processing\trimming.yaml
#
# Override filtering parameters:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --kalman-eta 10000 --kalman-var 0.01 --savgol-window-length 21 --savgol-polyorder 3
#
# Override DMP parameters:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --dmp-num-rbfs 200 --dmp-gain-scale 10 --dmp-tau-scale 1 --dmp-weight-scale 1 --dmp-kernel gaussian
#
# Disable generation of the DMP plot:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --no-dmp-plot
#
# Abort the complete batch immediately when one run fails:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --stop-on-error
#
# Notes:
# - --start-at and --cut-after are inclusive.
# - Starting at an intermediate processing level requires the preceding
#   processing artifacts to exist.
# - Segmentation requires manual trimming limits in the trimming configuration.
# - Representation is skipped if no segmented trajectory is available.
# - Only valid runs below demonstration/<session>/<skill>/<run> are discovered.
#
# =============================================================================

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

REPO_ROOT = (Path(__file__).resolve().parents[2])

SRC_ROOT = (REPO_ROOT / "src")

for path in (REPO_ROOT,SRC_ROOT,):
    if str(path) not in sys.path:
        sys.path.insert(0,str(path),)

from src.foosball_skill_sequencing.dataset_acquisition.directories_counter_setup.data_layout import (
    build_processing_level_paths,
    build_run_layout,
)

from src.foosball_skill_sequencing.posthoc_processing.calibration_resolver import (
    resolve_calibration_for_run,
)

from src.foosball_skill_sequencing.posthoc_processing.filtering import (
    FilterParams,
    filter_trajectory,
)

from src.foosball_skill_sequencing.posthoc_processing.representation import (
    build_representation,
)

from src.foosball_skill_sequencing.posthoc_processing.segmentation import (
    get_trim_range,
    load_trimming_config,
    segment_trajectory,
)

from src.foosball_skill_sequencing.posthoc_processing.trajectory import (
    build_trajectory,
)


PIPELINE_ORDER = (
    "trajectory",
    "filtered",
    "segmented",
    "representation",
)


@dataclass(frozen=True)
class RunRef:
    """Identify one valid demonstration run within the dataset hierarchy."""

    session_id: str
    skill_id: str
    run_id: str


def discover_runs(
    data_root: Path,
    *,
    session_filter: str | None = None,
    skill_filter: str | None = None,
    run_filter: str | None = None,
) -> list[RunRef]:
    """
    Discover valid raw demonstration runs matching optional hierarchy filters.

    A run is considered available when its raw metadata file, frame-mapping CSV, and raw-chunk directory are present. Invalid runs stored outside the
    regular demonstration hierarchy are intentionally not searched.

    :param data_root: Dataset root directory.
    :param session_filter: Optional exact session identifier.
    :param skill_filter: Optional exact skill identifier.
    :param run_filter: Optional exact run identifier.

    :returnlist[RunRef]: Matching valid demonstration runs.
    """
    demonstration_root = (Path(data_root) / "demonstration")

    if not demonstration_root.is_dir():
        raise FileNotFoundError("demonstration directory not found: {demonstration_root}")

    runs = []

    for session_dir in sorted(demonstration_root.glob("session-*")):
        if not session_dir.is_dir():
            continue
        if session_filter and session_dir.name != session_filter:
            continue
        for skill_dir in sorted(session_dir.glob("skill_*")):
            if not skill_dir.is_dir():
                continue
            if skill_filter and skill_dir.name != skill_filter:
                continue

            for run_dir in sorted(skill_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                if run_filter and run_dir.name != run_filter:
                    continue

                raw_meta = run_dir / f"{run_dir.name}_raw.meta.json"
                frames_csv = (run_dir / f"{run_dir.name}_frames.csv")
                raw_chunks = (run_dir / "raw_chunks")

                if raw_meta.is_file() and frames_csv.is_file() and raw_chunks.is_dir():
                    runs.append(RunRef(session_id=session_dir.name,
                                       skill_id=skill_dir.name,
                                       run_id=run_dir.name,
                        )
                    )
    return runs


def selected_stages(
    start_at: str,
    cut_after: str | None,
) -> tuple[str, ...]:
    """
    Select the inclusive section of the processing waterfall to execute.

    :param start_at: First processing level to execute.
    :param cut_after: Optional final processing level. If omitted, processing continues through the representation level.

    :return tuple[str, ...]: Ordered processing levels between the requested boundaries.

    :raise ValueError: If the requested final stage precedes the requested start stage.
    """

    start_index = PIPELINE_ORDER.index(start_at)

    end_index = (PIPELINE_ORDER.index(cut_after) if cut_after is not None else len(PIPELINE_ORDER) - 1)

    if end_index < start_index:
        raise ValueError(f"--cut-after {cut_after} is before --start-at {start_at}.")

    return PIPELINE_ORDER[start_index:end_index + 1]


def build_arg_parser(
) -> argparse.ArgumentParser:
    """Create the command-line parser for posthoc batch processing."""

    parser = argparse.ArgumentParser(description="Posthoc waterfall: trajectory -> filtered -> segmented -> representation. RAW acquisition is assumed to be complete."
    )

    parser.add_argument("data_root",type=Path,)
    parser.add_argument("--session",type=str,default=None,)
    parser.add_argument("--skill",type=str,default=None,)
    parser.add_argument("--run",type=str,default=None,)
    parser.add_argument("--start-at", choices=PIPELINE_ORDER, default="trajectory", help="First processing level to execute. Default: trajectory.", )
    parser.add_argument("--cut-after", choices=PIPELINE_ORDER, default=None, help="Optional last processing level to execute.", )
    parser.add_argument("--trimming-config",type=Path,default=(REPO_ROOT / "configs" / "posthoc_processing" / "trimming.yaml"),)
    parser.add_argument("--device",type=str,default="cuda:0",)

    # Filtering parameters.
    parser.add_argument("--kalman-eta",type=float,default=10000.0,)
    parser.add_argument("--kalman-var",type=float,default=0.01,)
    parser.add_argument("--savgol-window-length",type=int,default=21,)
    parser.add_argument("--savgol-polyorder",type=int,default=3,)

    # Legacy global ball-position cutoff retained for reference.
    # parser.add_argument("--ball-x-cutoff-mm, type=float,default=617.0,)

    # DMP representation parameters.
    parser.add_argument("--dmp-num-rbfs",type=int,default=200,)
    parser.add_argument("--dmp-gain-scale",type=float,default=10.0,)
    parser.add_argument("--dmp-tau-scale",type=float,default=1.0,)
    parser.add_argument("--dmp-weight-scale",type=float,default=1.0,)
    parser.add_argument("--dmp-kernel",type=str,default="gaussian",)
    parser.add_argument("--no-dmp-plot",action="store_true",)
    parser.add_argument("--stop-on-error", action="store_true", help="Abort the complete batch at the first failed run.", )

    return parser


def main(
) -> int:
    """Execute the selected posthoc processing stages for all matching runs."""

    args = (build_arg_parser().parse_args())
    repo_root = (REPO_ROOT.resolve())
    data_root = (args.data_root.expanduser().resolve())

    trimming_config_path = (args.trimming_config.expanduser().resolve())
    stages = selected_stages(args.start_at,args.cut_after,)
    trim_config = load_trimming_config(trimming_config_path)

    runs = discover_runs(data_root,
                         session_filter=args.session,
                         skill_filter=args.skill,
                         run_filter=args.run,
    )
    if not runs:
        print("No matching runs found.")
        return 0

    print(f"Found {len(runs)} run(s).")
    print("Stages: "+ " -> ".join(stages))

    failures = []

    for index, ref in enumerate(runs,start=1,):
        print("\n"+ "=" * 90)
        print(f"[{index}/{len(runs)}] {ref.session_id} / {ref.skill_id} / {ref.run_id}")
        print("=" * 90)

        # Resolve the persisted raw acquisition layout.
        raw_layout = build_run_layout(data_root,ref.session_id,ref.skill_id,ref.run_id)

        # Resolve output paths for all derived processing levels.
        trajectory = build_processing_level_paths(data_root,ref.session_id,ref.skill_id,ref.run_id,"trajectory",)
        filtered = build_processing_level_paths(data_root,ref.session_id,ref.skill_id,ref.run_id,"filtered",)
        segmented = build_processing_level_paths(data_root,ref.session_id,ref.skill_id,ref.run_id,"segmented",)
        representation = build_processing_level_paths(data_root,ref.session_id,ref.skill_id,ref.run_id,"representation",)

        try:
            can_continue = True

            # Build the complete state trajectory from persisted raw frames.
            if "trajectory" in stages:
                trajectory.create_directories()
                calibration = resolve_calibration_for_run(repo_root=repo_root,
                                                          raw_metadata_path=raw_layout.metadata.run_json,
                )
                build_trajectory(repo_root=repo_root,
                                 data_root=data_root,
                                 session_id=ref.session_id,
                                 skill_id=ref.skill_id,
                                 run_id=ref.run_id,
                                 raw_chunks_dir=raw_layout.raw.raw_chunks_dir,
                                 frames_csv=raw_layout.raw.frames_csv,
                                 raw_metadata_path=raw_layout.metadata.run_json,
                                 output_csv=trajectory.data_file,
                                 output_metadata=trajectory.metadata_file,
                                 state_detection_dir=trajectory.state_detection_dir,
                                 calibration=calibration,
                                 device=args.device,
                )

                print(f"[OK] trajectory: {trajectory.data_file}")

            # Filter trajectory states and derive kinematic quantities.
            if "filtered" in stages and can_continue:
                if not trajectory.data_file.is_file() or not trajectory.metadata_file.is_file():
                    raise FileNotFoundError(f"Trajectory input is incomplete for {ref.run_id}.")

                filtered.create_directories()

                filter_trajectory(repo_root=repo_root,
                                  data_root=data_root,
                                  session_id=ref.session_id,
                                  skill_id=ref.skill_id,
                                  run_id=ref.run_id,
                                  input_csv=trajectory.data_file,
                                  source_metadata=trajectory.metadata_file,
                                  output_csv=filtered.data_file,
                                  output_metadata=filtered.metadata_file,
                                  params=FilterParams(kalman_eta=args.kalman_eta,
                                                      kalman_var=args.kalman_var,
                                                      savgol_window_length=args.savgol_window_length,
                                                      savgol_polyorder=args.savgol_polyorder,

                            # Legacy global ball-position cutoff retained
                            # for reference.
                            # ball_x_cutoff_mm=
                            #     args.ball_x_cutoff_mm,
                        ),
                )

                print(f"[OK] filtered: {filtered.data_file}")

            # Segment the filtered trajectory using manually defined frame limits and retain only the skill-relevant rod states.
            if "segmented" in stages and can_continue:
                if not filtered.data_file.is_file() or not filtered.metadata_file.is_file():
                    raise FileNotFoundError(f"Filtered input is incomplete for {ref.run_id}."                    )

                trim_range = get_trim_range(trim_config,
                                            session_id=ref.session_id,
                                            skill_id=ref.skill_id,
                                            run_id=ref.run_id,
                )

                if trim_range is None:
                    print("[SKIP] segmented: no manual trimming limits available.")
                    can_continue = False
                else:
                    segmented.create_directories()
                    start_frame,end_frame, = trim_range

                    segment_trajectory(repo_root=repo_root,
                                       data_root=data_root,
                                       session_id=ref.session_id,
                                       skill_id=ref.skill_id,
                                       run_id=ref.run_id,
                                       input_csv=filtered.data_file,
                                       source_metadata=filtered.metadata_file,
                                       output_csv=segmented.data_file,
                                       output_metadata=segmented.metadata_file,
                                       skill_logging_path=raw_layout.metadata.skill_logging_json,
                                       trimming_config_path=trimming_config_path,
                                       start_frame=start_frame,
                                       end_frame=end_frame,
                    )

                    print(f"[OK] segmented: {segmented.data_file}")

            # Fit and store the DMP representation of the segmented trajectory.
            if "representation" in stages and can_continue:
                if not segmented.data_file.is_file() or not segmented.metadata_file.is_file():
                    print("[SKIP] representation: segmented input is not available.")
                else:
                    representation.create_directories()
                    build_representation(repo_root=repo_root,
                                         data_root=data_root,
                                         session_id=ref.session_id,
                                         skill_id=ref.skill_id,
                                         run_id=ref.run_id,
                                         input_csv=segmented.data_file,
                                         source_metadata=segmented.metadata_file,
                                         output_dir=representation.run_dir,
                                         output_metadata=representation.metadata_file,
                                         num_rbfs=args.dmp_num_rbfs,
                                         kernel=args.dmp_kernel,
                                         gain_scale=args.dmp_gain_scale,
                                         tau_scale=args.dmp_tau_scale,
                                         weight_scale=args.dmp_weight_scale,
                                         make_plot=not args.no_dmp_plot,
                    )

                    print(f"[OK] representation: {representation.run_dir}"                    )

        except Exception as exc:
            failures.append(ref)

            print(f"[ERROR] {type(exc).__name__}: {exc}")

            if args.stop_on_error:
                raise

    if failures:
        print("\nFailed runs:")
        for ref in failures:
            print(f"  - {ref.session_id}/{ref.skill_id}/{ref.run_id}")
        return 1

    print("\nPosthoc pipeline completed successfully.")

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )