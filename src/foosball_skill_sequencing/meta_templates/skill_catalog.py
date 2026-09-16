"""Generate the ontology-aligned foosball skill catalog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


CATALOG_FILENAME = "skill_catalog.json"

SCHEMA_NAME = "foosball_skill_catalog"
SCHEMA_VERSION = "1.0.0"

DATASET_ID = "foosball_skill_dataset"


SKILL_CLASSES = {
    "shot": "ShotSkill",
    "control": "ControlSkill",
    "pass": "PassSkill",
}


LEVEL_OBJECT_CLASSES = {
    "raw": "RawDataObject",
    "trajectory": "TrajectoryDataObject",
    "filtered": "FilteredTrajectoryDataObject",
    "segmented": "SegmentedTrajectoryDataObject",
    "representation": "MovementRepresentationDataObject",
}


EXPERT_KEYS = (
    "expert_used",
    "experts_used",
    "expert_ids",
    "expert_id",
    "experts",
    "expert",
)


def _catalog_path(
    data_root: Path,
) -> Path:
    """Return the canonical skill catalog path."""

    return (
        Path(data_root)
        / "documentation"
        / CATALOG_FILENAME
    )


def _load_json(
    path: Path,
) -> dict[str, Any]:
    """Load one JSON object."""

    data = json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected JSON object: {path}"
        )

    return data


def _write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    """Write indented UTF-8 JSON."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _skill_logging_path(
    data_root: Path,
    session_id: str,
    skill_id: str,
) -> Path:
    """Return the in-session logging file of one skill."""

    return (
        Path(data_root)
        / "demonstration"
        / session_id
        / "in_session_logging"
        / f"{skill_id}_logging_file.json"
    )


def _skill_block(
    logging: dict[str, Any],
) -> dict[str, Any]:
    """Return the skill-description block from a logging file."""

    skill = logging.get(
        "skill"
    )

    if isinstance(skill, dict):
        return skill

    return logging


def _is_meaningful(
    value: Any,
) -> bool:
    """Return whether a metadata value contains useful information."""

    return value not in (
        None,
        "",
        [],
        {},
    )


def _first_present(
    mapping: dict[str, Any],
    *keys: str,
    default: Any = None,
) -> Any:
    """Return the first meaningful value from a sequence of keys."""

    for key in keys:

        if (
            key in mapping
            and _is_meaningful(
                mapping[key]
            )
        ):
            return mapping[
                key
            ]

    return default


def _first_from_mappings(
    mappings: list[dict[str, Any]],
    *keys: str,
    default: Any = None,
) -> Any:
    """Return the first meaningful value across multiple mappings."""

    for mapping in mappings:

        if not isinstance(
            mapping,
            dict,
        ):
            continue

        value = _first_present(
            mapping,
            *keys,
            default=None,
        )

        if _is_meaningful(
            value
        ):
            return value

    return default


def _find_first_recursive(
    value: Any,
    keys: tuple[str, ...],
) -> Any:
    """
    Recursively search a JSON-compatible structure for metadata.

    Empty values are ignored so that an empty field on a higher level does
    not hide a populated field deeper in the logging structure.
    """

    if isinstance(
        value,
        dict,
    ):

        # Prefer matching keys on the current hierarchy level.
        for key in keys:

            if (
                key in value
                and _is_meaningful(
                    value[key]
                )
            ):
                return value[
                    key
                ]

        # Continue recursively through nested objects.
        for nested_value in value.values():

            result = _find_first_recursive(
                nested_value,
                keys,
            )

            if _is_meaningful(
                result
            ):
                return result

    elif isinstance(
        value,
        list,
    ):

        for nested_value in value:

            result = _find_first_recursive(
                nested_value,
                keys,
            )

            if _is_meaningful(
                result
            ):
                return result

    return None


def _normalise_experts(
    value: Any,
) -> list[str]:
    """
    Normalise one or more expert identifiers.

    Supported input forms include strings, comma-separated strings,
    lists and simple dictionaries containing an expert identifier.
    """

    if value is None:
        return []

    if isinstance(
        value,
        dict,
    ):

        identifier = _first_present(
            value,
            "expert_id",
            "id",
            "@id",
            "name",
        )

        if identifier is None:
            return []

        return _normalise_experts(
            identifier
        )

    if isinstance(
        value,
        (
            list,
            tuple,
            set,
        ),
    ):

        result = []

        for item in value:

            for expert_id in _normalise_experts(
                item
            ):

                if expert_id not in result:
                    result.append(
                        expert_id
                    )

        return result

    text = str(
        value
    ).strip()

    if not text:
        return []

    parts = (
        text
        .replace(
            ";",
            ",",
        )
        .split(
            ","
        )
    )

    result = []

    for part in parts:

        expert_id = part.strip()

        if expert_id.startswith(
            "foosball:"
        ):
            expert_id = expert_id[
                len(
                    "foosball:"
                ):
            ]

        if (
            expert_id
            and expert_id not in result
        ):
            result.append(
                expert_id
            )

    return result


def _expert_entities(
    expert_ids: list[str],
) -> list[dict[str, Any]]:
    """Build ontology-aligned human expert entities."""

    return [
        {
            "@id":
                f"foosball:{expert_id}",

            "@type": [
                "foosball:HumanExpert",
                "sumo:Human",
            ],

            "foosball:expert_id":
                expert_id,
        }

        for expert_id
        in expert_ids
    ]


def _agent_entities(
    expert_ids: list[str],
) -> list[dict[str, Any]]:
    """Build SUMO agent references for a demonstration run."""

    return [
        {
            "@id":
                f"foosball:{expert_id}",

            "@type": [
                "foosball:HumanExpert",
                "sumo:Human",
            ],
        }

        for expert_id
        in expert_ids
    ]


def _normalise_bars(
    value: Any,
) -> list[str]:
    """
    Normalise one or more rod identifiers.

    Comma- and semicolon-separated representations are split so values such
    as "B5, B3" become ["B5", "B3"].
    """

    if value is None:
        return []

    if isinstance(
        value,
        (
            list,
            tuple,
            set,
        ),
    ):

        result = []

        for item in value:

            for bar_id in _normalise_bars(
                item
            ):

                if bar_id not in result:
                    result.append(
                        bar_id
                    )

        return result

    text = str(
        value
    ).strip()

    if not text:
        return []

    parts = (
        text
        .replace(
            ";",
            ",",
        )
        .split(
            ","
        )
    )

    result = []

    for part in parts:

        bar_id = part.strip()

        if (
            bar_id
            and bar_id not in result
        ):
            result.append(
                bar_id
            )

    return result


def _parse_ball_position(
    value: Any,
    *,
    session_id: str,
    skill_id: str,
) -> tuple[str | None, str | None]:
    """
    Parse the canonical [start_zone, end_zone] convention.

    The second element may be null when no explicit end zone is defined.
    """

    if (
        not isinstance(
            value,
            list,
        )
        or len(
            value
        ) != 2
    ):
        raise ValueError(
            "Invalid ball_position for "
            f"{session_id}/{skill_id}: {value!r}. "
            "Expected exactly [start_zone, end_zone]."
        )

    start_zone = value[
        0
    ]

    end_zone = value[
        1
    ]

    if start_zone is not None:
        start_zone = str(
            start_zone
        )

    if end_zone is not None:
        end_zone = str(
            end_zone
        )

    return (
        start_zone,
        end_zone,
    )


def _zone_entity(
    zone: str | None,
) -> dict[str, Any] | None:
    """Build an ontology-aligned ball-zone reference."""

    if zone is None:
        return None

    return {
        "@id":
            f"foosball:{zone}",

        "@type":
            "foosball:FoosballBallZone",

        "foosball:zone_label":
            zone,
    }


def _extract_run_entries(
    logging: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return run entries from known in-session logging layouts."""

    for key in (
        "runs",
        "recorded_runs",
        "run_results",
    ):

        value = logging.get(
            key
        )

        if (
            isinstance(
                value,
                list,
            )
            and all(
                isinstance(
                    item,
                    dict,
                )
                for item
                in value
            )
        ):
            return value

    return []


def _run_logging_map(
    logging: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Index logged run entries by run_id."""

    result = {}

    for index, entry in enumerate(
        _extract_run_entries(
            logging
        ),
        start=1,
    ):

        run_id = entry.get(
            "run_id"
        )

        if run_id is None:
            continue

        run_entry = dict(
            entry
        )

        run_entry.setdefault(
            "_logging_index",
            index,
        )

        result[
            str(
                run_id
            )
        ] = run_entry

    return result


def _metadata_path_for_level(
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    level: str,
) -> Path:
    """Resolve the expected metadata path of one processing level."""

    data_root = Path(
        data_root
    )

    if level == "raw":

        return (
            data_root
            / "demonstration"
            / session_id
            / skill_id
            / run_id
            / f"{run_id}_raw.meta.json"
        )

    return (
        data_root
        / "derived"
        / session_id
        / level
        / skill_id
        / run_id
        / f"{run_id}_{level}.meta.json"
    )


def _dataset_relative(
    path: Path,
    data_root: Path,
) -> str:
    """Return a dataset-relative POSIX path."""

    return (
        Path(
            path
        )
        .resolve()
        .relative_to(
            Path(
                data_root
            ).resolve()
        )
        .as_posix()
    )


def _load_raw_metadata(
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
) -> dict[str, Any]:
    """Load the RAW metadata of one valid run."""

    path = _metadata_path_for_level(
        data_root,
        session_id,
        skill_id,
        run_id,
        "raw",
    )

    return _load_json(
        path
    )


def _run_index_session(
    raw_metadata: dict[str, Any],
) -> int | None:
    """Extract the recorded run index from hierarchy_id."""

    hierarchy_id = raw_metadata.get(
        "hierarchy_id"
    )

    if not hierarchy_id:
        return None

    parts = str(
        hierarchy_id
    ).split(
        "_"
    )

    if len(
        parts
    ) != 5:
        return None

    try:
        return int(
            parts[
                3
            ]
        )

    except ValueError:
        return None


def _run_index_within_skill(
    logged_run: dict[str, Any] | None,
) -> int | None:
    """Resolve the run index within the demonstrated skill."""

    if logged_run is None:
        return None

    explicit = _first_present(
        logged_run,
        "run_index_within_skill",
        "skill_run_index",
    )

    if explicit is not None:

        try:
            return int(
                explicit
            )

        except (
            TypeError,
            ValueError,
        ):
            pass

    logging_index = logged_run.get(
        "_logging_index"
    )

    if logging_index is None:
        return None

    return int(
        logging_index
    )


def _processed_files(
    *,
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
) -> dict[str, Any]:
    """Build references to all currently available processing levels."""

    result = {
        "@type":
            "foosball:ProcessedFilesSet",
    }

    for level, object_class in (
        LEVEL_OBJECT_CLASSES.items()
    ):

        metadata_path = (
            _metadata_path_for_level(
                data_root,
                session_id,
                skill_id,
                run_id,
                level,
            )
        )

        if not metadata_path.is_file():
            continue

        result[
            f"foosball:{level}_data_object"
        ] = {
            "@id": (
                "foosball:"
                f"{session_id}_"
                f"{skill_id}_"
                f"{run_id}_"
                f"{level}"
            ),

            "@type":
                f"foosball:{object_class}",

            "foosball:meta_path":
                _dataset_relative(
                    metadata_path,
                    data_root,
                ),
        }

    return result


# def _dmp_representation(
#     *,
#     data_root: Path,
#     session_id: str,
#     skill_id: str,
#     run_id: str,
# ) -> dict[str, Any] | None:
#     """Return a DMP representation reference when available."""
#
#     metadata_path = (
#         _metadata_path_for_level(
#             data_root,
#             session_id,
#             skill_id,
#             run_id,
#             "representation",
#         )
#     )
#
#     if not metadata_path.is_file():
#         return None
#
#     return {
#         "@id": (
#             "foosball:"
#             f"{session_id}_"
#             f"{skill_id}_"
#             f"{run_id}_dmp"
#         ),
#
#         "@type":
#             "foosball:DynamicMovementPrimitiveRepresentation",
#
#         "foosball:meta_path":
#             _dataset_relative(
#                 metadata_path,
#                 data_root,
#             ),
#     }


def _segmentation_available(
    *,
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
) -> bool:
    """Return whether segmented metadata exists for the run."""

    return (
        _metadata_path_for_level(
            data_root,
            session_id,
            skill_id,
            run_id,
            "segmented",
        )
        .is_file()
    )


def _valid_run_dirs(
    data_root: Path,
    session_id: str,
    skill_id: str,
) -> list[Path]:
    """Return valid physical run directories of one skill."""

    skill_dir = (
        Path(
            data_root
        )
        / "demonstration"
        / session_id
        / skill_id
    )

    if not skill_dir.is_dir():
        return []

    return [
        path
        for path
        in sorted(
            skill_dir.iterdir()
        )
        if (
            path.is_dir()
            and (
                path
                / f"{path.name}_raw.meta.json"
            ).is_file()
        )
    ]


def _invalid_run_dirs(
    data_root: Path,
    session_id: str,
    skill_id: str,
) -> list[Path]:
    """Return invalid physical run directories of one skill."""

    skill_dir = (
        Path(
            data_root
        )
        / "demonstration"
        / session_id
        / "invalid_skills"
        / skill_id
    )

    if not skill_dir.is_dir():
        return []

    return [
        path
        for path
        in sorted(
            skill_dir.iterdir()
        )
        if path.is_dir()
    ]


def _camera_context(
    data_root: Path,
) -> list[dict[str, Any]]:
    """Build the supporting-device entry from RAW camera metadata."""

    raw_metadata_paths = sorted(
        (
            Path(
                data_root
            )
            / "demonstration"
        ).rglob(
            "*_raw.meta.json"
        )
    )

    if not raw_metadata_paths:
        return []

    raw_metadata = _load_json(
        raw_metadata_paths[
            0
        ]
    )

    parameters = (
        raw_metadata
        .get(
            "processing",
            {},
        )
        .get(
            "parameters",
            {},
        )
    )

    serial = parameters.get(
        "camera_serial_number"
    )

    device_id = (
        "basler_camera"
        if serial is None
        else f"basler_camera_{serial}"
    )

    device = {
        "@id":
            f"foosball:{device_id}",

        "@type": [
            "foosball:VisionSystem",
            "sumo:ElectricDevice",
        ],
    }

    if serial is not None:

        device[
            "foosball:serial_number"
        ] = str(
            serial
        )

    return [
        device
    ]


def _build_run(
    *,
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    skill_entity_id: str,
    expert_ids: list[str],
    logged_run: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build one ontology-aligned demonstration-run entry."""

    raw_metadata = _load_raw_metadata(
        data_root,
        session_id,
        skill_id,
        run_id,
    )

    run = {
        "@id":
            f"foosball:{run_id}",

        "@type": [
            "foosball:HumanDemonstrationRun",
            "sumo:Process",
        ],

        "foosball:hierarchy_id":
            raw_metadata.get(
                "hierarchy_id"
            ),

        "foosball:run_id":
            run_id,

        "foosball:run_index_session":
            _run_index_session(
                raw_metadata
            ),

        "foosball:run_index_within_skill":
            _run_index_within_skill(
                logged_run
            ),

        "foosball:demonstrates_skill": {
            "@id":
                skill_entity_id,
        },

        "sumo:agent":
            _agent_entities(
                expert_ids
            ),

        "foosball:is_robot_motion":
            False,

        "foosball:segmentation_available":
            _segmentation_available(
                data_root=data_root,
                session_id=session_id,
                skill_id=skill_id,
                run_id=run_id,
            ),

        "foosball:processed_files_available":
            _processed_files(
                data_root=data_root,
                session_id=session_id,
                skill_id=skill_id,
                run_id=run_id,
            ),
    }

    # dmp = _dmp_representation(
    #     data_root=data_root,
    #     session_id=session_id,
    #     skill_id=skill_id,
    #     run_id=run_id,
    # )
    #
    # if dmp is not None:
    #
    #     run[
    #         "foosball:has_dmp_representation"
    #     ] = dmp

    return run


def _build_skill(
    *,
    data_root: Path,
    session_id: str,
    skill_id: str,
    logging: dict[str, Any],
) -> dict[str, Any]:
    """Build one skill entry from logging and available run metadata."""

    skill = _skill_block(
        logging
    )

    skill_description = skill.get(
        "description",
        {},
    )

    if not isinstance(
        skill_description,
        dict,
    ):
        skill_description = {}

    logging_description = logging.get(
        "description",
        {},
    )

    if not isinstance(
        logging_description,
        dict,
    ):
        logging_description = {}

    sources = [
        skill,
        skill_description,
        logging,
        logging_description,
    ]

    skill_type = _first_from_mappings(
        sources,
        "skill_type",
        "type",
    )

    if skill_type is None:
        raise KeyError(
            "Missing skill type in "
            f"{session_id}/{skill_id} logging."
        )

    skill_type = str(
        skill_type
    ).strip().lower()

    if skill_type not in SKILL_CLASSES:
        raise ValueError(
            "Unsupported skill type "
            f"'{skill_type}' for {session_id}/{skill_id}. "
            f"Expected one of {sorted(SKILL_CLASSES)}."
        )

    # Search the complete logging structure because expert metadata may be
    # stored below a nested description or metadata block.
    expert_value = _find_first_recursive(
        logging,
        EXPERT_KEYS,
    )

    if not _is_meaningful(
        expert_value
    ):
        raise KeyError(
            "No expert information found in "
            f"{session_id}/{skill_id} logging. "
            f"Expected one of the keys: {EXPERT_KEYS}."
        )

    expert_ids = _normalise_experts(
        expert_value
    )

    if not expert_ids:
        raise ValueError(
            "Expert information was found but could not be parsed for "
            f"{session_id}/{skill_id}: {expert_value!r}"
        )

    bar_ids = _normalise_bars(
        _first_from_mappings(
            sources,
            "bar_used",
            "bars_used",
            default=[],
        )
    )

    ball_position = _first_from_mappings(
        sources,
        "ball_position",
    )

    start_zone, end_zone = (
        _parse_ball_position(
            ball_position,
            session_id=session_id,
            skill_id=skill_id,
        )
    )

    valid_runs = _valid_run_dirs(
        data_root,
        session_id,
        skill_id,
    )

    invalid_runs = _invalid_run_dirs(
        data_root,
        session_id,
        skill_id,
    )

    logged_runs = _run_logging_map(
        logging
    )

    skill_entity_id = (
        f"foosball:{session_id}_{skill_id}"
    )

    description = {
        "@type":
            "foosball:SkillDescription",

        "foosball:notes":
            _first_from_mappings(
                sources,
                "notes",
                default="",
            ),
    }

    skill_entry = {
        "@id":
            skill_entity_id,

        "@type": [
            "foosball:FoosballSkill",
            (
                "foosball:"
                f"{SKILL_CLASSES[skill_type]}"
            ),
        ],

        "foosball:skill_id":
            skill_id,

        "foosball:skill_type":
            skill_type,

        "foosball:skill_name":
            _first_from_mappings(
                sources,
                "skill_name",
                "name",
            ),

        "foosball:mode":
            _first_from_mappings(
                sources,
                "mode",
            ),

        "foosball:goal_direction":
            _first_from_mappings(
                sources,
                "goal_direction",
            ),
        #
        # "foosball:expert_used":
        #     _expert_entities(
        #         expert_ids
        #     ),

        "foosball:bar_used":
            bar_ids,

        "foosball:description":
            description,

        "foosball:ball_position": {
            "@type":
                "foosball:BallPositionSpecification",

            "foosball:start_zone":
                _zone_entity(
                    start_zone
                ),

            "foosball:end_zone":
                _zone_entity(
                    end_zone
                ),

            "foosball:end_zone_available":
                end_zone is not None,
        },

        "foosball:run_statistics": {
            "@type":
                "foosball:SkillRunStatistics",

            "foosball:attempted_runs_total":
                (
                    len(
                        valid_runs
                    )
                    + len(
                        invalid_runs
                    )
                ),

            "foosball:valid_runs_included":
                len(
                    valid_runs
                ),
        },

        "foosball:has_recorded_run": [
            _build_run(
                data_root=data_root,
                session_id=session_id,
                skill_id=skill_id,
                run_id=run_dir.name,
                skill_entity_id=skill_entity_id,
                expert_ids=expert_ids,
                logged_run=logged_runs.get(
                    run_dir.name
                ),
            )

            for run_dir
            in valid_runs
        ],
    }

    return skill_entry


def _discover_logging_files(
    data_root: Path,
) -> list[tuple[str, str, Path]]:
    """Discover all session-level skill logging files."""

    result = []

    demonstration_root = (
        Path(
            data_root
        )
        / "demonstration"
    )

    if not demonstration_root.is_dir():
        return result

    for session_dir in sorted(
        demonstration_root.glob(
            "session-*"
        )
    ):

        logging_dir = (
            session_dir
            / "in_session_logging"
        )

        if not logging_dir.is_dir():
            continue

        for path in sorted(
            logging_dir.glob(
                "skill_*_logging_file.json"
            )
        ):

            skill_id = (
                path.name
                .removesuffix(
                    "_logging_file.json"
                )
            )

            result.append(
                (
                    session_dir.name,
                    skill_id,
                    path,
                )
            )

    return result


def build_skill_catalog(
    data_root: Path,
) -> dict[str, Any]:
    """Rebuild the complete skill catalog from the current dataset state."""

    data_root = Path(
        data_root
    )

    logging_files = (
        _discover_logging_files(
            data_root
        )
    )

    skills = []
    sessions = []

    attempted_runs_total = 0
    valid_runs_total = 0
    invalid_runs_total = 0

    for (
        session_id,
        skill_id,
        logging_path,
    ) in logging_files:

        if session_id not in sessions:
            sessions.append(
                session_id
            )

        logging = _load_json(
            logging_path
        )

        skill_entry = _build_skill(
            data_root=data_root,
            session_id=session_id,
            skill_id=skill_id,
            logging=logging,
        )

        skills.append(
            skill_entry
        )

        statistics = skill_entry[
            "foosball:run_statistics"
        ]

        attempted_runs = int(
            statistics[
                "foosball:attempted_runs_total"
            ]
        )

        valid_runs = int(
            statistics[
                "foosball:valid_runs_included"
            ]
        )

        attempted_runs_total += (
            attempted_runs
        )

        valid_runs_total += (
            valid_runs
        )

        invalid_runs_total += (
            attempted_runs
            - valid_runs
        )

    session_value: (
        str
        | list[str]
        | None
    )

    if len(
        sessions
    ) == 1:

        session_value = sessions[
            0
        ]

    elif sessions:
        session_value = sessions

    else:
        session_value = None

    return {
        "@id":
            "foosball:foosball_skill_catalog",

        "@type":
            "foosball:SkillCatalog",

        "foosball:catalog_metadata": {
            "@type":
                "foosball:CatalogMetadata",

            "foosball:schema_name":
                SCHEMA_NAME,

            "foosball:schema_version":
                SCHEMA_VERSION,
        },

        "foosball:ontology_alignment": {
            "@type":
                "foosball:OntologyAlignment",

            "foosball:used_for_current_dataset": [
                {
                    "@id":
                        "cora:Robot",
                },
                {
                    "@id":
                        "cora:RoboticSystem",
                },
                {
                    "@id":
                        "cora:RoboticEnvironment",
                },
                {
                    "@id":
                        "sumo:Human",
                },
                {
                    "@id":
                        "sumo:Process",
                },
                {
                    "@id":
                        "sumo:ElectricDevice",
                },
            ],
        },

        "foosball:hierarchy": {
            "@id":
                "foosball:foosball_dataset_hierarchy",

            "@type":
                "foosball:DatasetHierarchy",

            "foosball:dataset":
                DATASET_ID,

            "foosball:session":
                session_value,
        },

        "foosball:data_summary": {
            "@type":
                "foosball:DataSummary",

            "foosball:skills_total_in_source_metadata":
                len(
                    logging_files
                ),

            "foosball:skills_included":
                len(
                    skills
                ),

            "foosball:attempted_runs_total":
                attempted_runs_total,

            "foosball:valid_runs_included":
                valid_runs_total,

            "foosball:invalid_runs_excluded":
                invalid_runs_total,
        },

        "foosball:recording_system_context": {
            "@id":
                "foosball:foosball_table_environment",

            "@type": [
                "foosball:FoosballTableEnvironment",
                "cora:RoboticEnvironment",
            ],

            "cora:equippedWith": {
                "@id":
                    "foosball:foosball_robotic_system",

                "@type": [
                    "foosball:FoosballRoboticSystem",
                    "cora:RoboticSystem",
                ],

                "foosball:has_robot": {
                    "@id":
                        "foosball:foosball_robot",

                    "@type": [
                        "foosball:FoosballRobot",
                        "cora:Robot",
                    ],
                },

                "foosball:has_supporting_device":
                    _camera_context(
                        data_root
                    ),
            },
        },

        "foosball:skill_catalog":
            skills,
    }


def initialize_skill_catalog(
    data_root: Path,
) -> Path:
    """
    Create the catalog from logging, RAW metadata and all processing levels
    already available in the dataset.
    """

    data_root = Path(
        data_root
    )

    path = _catalog_path(
        data_root
    )

    catalog = build_skill_catalog(
        data_root
    )

    _write_json(
        path,
        catalog,
    )

    return path


def update_skill_catalog_for_run(
    *,
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    metadata_path: Path,
) -> Path:
    """
    Refresh the complete catalog after one pipeline stage.

    The catalog is rebuilt from the complete dataset state so repeated pipeline
    executions remain deterministic and idempotent.
    """

    metadata_path = Path(
        metadata_path
    )

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}"
        )

    # Keep the explicit run context in the public update interface.
    _ = (
        session_id,
        skill_id,
        run_id,
    )

    return initialize_skill_catalog(
        data_root
    )