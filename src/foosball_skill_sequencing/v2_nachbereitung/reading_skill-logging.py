import json
from pathlib import Path

SESSION_DIR = Path(
    r"D:\DATASET_Aufnahme_v2\demonstration\session-02_2026-08-25"
)

SKILL_ID = "skill_007"

FPS = 250.0


# ------------------------------------------------------------
# Pfade
# ------------------------------------------------------------

LOG_FILE = (
    SESSION_DIR
    / "in_session_logging"
    / f"{SKILL_ID}_logging_file.json"
)

if not LOG_FILE.exists():
    raise FileNotFoundError(
        f"Logging-File nicht gefunden: {LOG_FILE}"
    )


# ------------------------------------------------------------
# Logging laden
# ------------------------------------------------------------

with LOG_FILE.open("r", encoding="utf-8") as f:
    data = json.load(f)


# ------------------------------------------------------------
# Skill-Beschreibung
# ------------------------------------------------------------

def get_skill_description(data):
    if isinstance(data, dict):
        for key in ("skill_description", "skill_name", "description"):
            if key in data and data[key]:
                return data[key]

        if "skill" in data and isinstance(data["skill"], dict):
            for key in ("description", "skill_description", "skill_name"):
                if key in data["skill"] and data["skill"][key]:
                    return data["skill"][key]

    return "-"


description = get_skill_description(data)

print("Skill:", SKILL_ID)
print("Description:", description)
print()


# ------------------------------------------------------------
# Runs aus Logging lesen
# ------------------------------------------------------------

runs = []


def find_runs(obj):
    if isinstance(obj, dict):
        if "run_id" in obj:
            runs.append(obj)

        for value in obj.values():
            find_runs(value)

    elif isinstance(obj, list):
        for value in obj:
            find_runs(value)


find_runs(data)


# ------------------------------------------------------------
# Run-Metadaten lesen
# ------------------------------------------------------------
def get_run_metadata(run_id, valid):
    if valid:
        run_dir = SESSION_DIR / SKILL_ID / run_id
    else:
        run_dir = SESSION_DIR / "invalid_skills" / SKILL_ID / run_id

    if not run_dir.exists():
        raise FileNotFoundError(
            f"Run-Ordner nicht gefunden: {run_dir}"
        )

    meta_file = run_dir / f"{run_id}_raw.meta.json"

    if not meta_file.exists():
        raise FileNotFoundError(
            f"Run-Metadatei nicht gefunden: {meta_file}"
        )

    with meta_file.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    parameters = meta["processing"]["parameters"]

    frames = int(parameters["num_recorded_frames"])
    fps = float(parameters["frame_rate_applied_fps"])

    duration_s = frames / fps

    return frames, duration_s

# ------------------------------------------------------------
# Ausgabe
# ------------------------------------------------------------
print("duration_s run_id valid qc_done frames")

for run in runs:
    run_id = run["run_id"]

    is_valid = run.get("valid") is True
    valid = 1 if is_valid else 0

    qc_done = (
        1
        if run.get("qc_summary") not in (None, {}, [], "")
        else 0
    )

    frames, duration_s = get_run_metadata(
        run_id,
        is_valid
    )

    # print(
    #     qc_done,
    #     frames if qc_done == 1 else "",
    #     round(duration_s, 1),
    #     run_id,
    #     valid,
    #
    #
    # )

    print(

        # round(duration_s, 1),
        run_id,
        # "",
        # "",
        # valid,
        # "",
        # "",
        # qc_done,
        # frames if qc_done == 1 else "",
    )