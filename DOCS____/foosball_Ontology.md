# Foosball Skill Ontology and Ontology Mapping

## 1. Purpose

This document describes the semantic model used for the **Foosball Skill Sequencing Dataset**.

The dataset introduces a small domain-specific vocabulary under the prefix:

```text
foosball:
```

The vocabulary is used to describe:

- the foosball recording environment,
- the robotic system,
- human experts,
- demonstrated foosball skills,
- individual human demonstration runs,
- ball-position specifications,
- dataset processing levels,
- and the relation between demonstrations and their derived data objects.

The model is intentionally lightweight. It does not attempt to reproduce concepts that are already available in established ontologies. Instead, domain-specific foosball concepts are introduced where necessary and aligned with more general concepts from existing ontologies.

The main external ontology alignments used in the skill catalog are:

```text
CORA:
    Robot
    RoboticSystem
    RoboticEnvironment

SUMO:
    Human
    Process
    ElectricDevice
```

The custom `foosball:` vocabulary therefore provides the dataset-specific semantic layer, while CORA and SUMO provide more general upper-level concepts.

---

## 2. Design Principle

The ontology follows a specialization-based approach:

```text
general ontology concept
        ↑
foosball-specific concept
        ↑
dataset instance
```

For example:

```text
cora:RoboticEnvironment
        ↑
foosball:FoosballTableEnvironment
        ↑
foosball:foosball_table_environment
```

Similarly:

```text
sumo:Process
        ↑
foosball:HumanDemonstrationRun
        ↑
foosball:<run-id>
```

The dataset-specific classes provide the terminology required for the foosball application, while the external ontology classes establish a broader semantic interpretation.

---

## 3. Namespace Roles

### 3.1 `foosball:`

The `foosball:` namespace contains the domain-specific vocabulary developed for this dataset.

It describes concepts that are specific to:

- foosball skills,
- foosball demonstration runs,
- foosball ball zones,
- the experimental foosball system,
- and the processing hierarchy of the dataset.

Examples are:

```text
foosball:FoosballSkill
foosball:ShotSkill
foosball:ControlSkill
foosball:PassSkill
foosball:HumanDemonstrationRun
foosball:FoosballBallZone
foosball:MovementRepresentationDataObject
```

### 3.2 CORA

CORA is used for general robotics concepts.

The current dataset uses:

```text
cora:Robot
cora:RoboticSystem
cora:RoboticEnvironment
```

These classes provide the semantic abstraction for the physical robotic setup.

### 3.3 SUMO

SUMO is used for general concepts that are not specific to robotics.

The current dataset uses:

```text
sumo:Human
sumo:Process
sumo:ElectricDevice
```

These concepts are used for:

- human experts,
- demonstration processes,
- and the camera system.

---

## 4. Core Ontology Structure

The main semantic structure can be summarized as:

```text
FoosballTableEnvironment
│
└── equippedWith
    │
    └── FoosballRoboticSystem
        │
        ├── has_robot
        │   └── FoosballRobot
        │
        └── has_supporting_device
            └── VisionSystem


FoosballSkill
│
├── ShotSkill
├── ControlSkill
└── PassSkill
│
└── has_recorded_run
    │
    └── HumanDemonstrationRun
        │
        ├── demonstrates_skill ───────► FoosballSkill
        ├── sumo:agent ──────────────► HumanExpert
        └── processed_files_available
            └── ProcessedFilesSet
                ├── RawDataObject
                ├── TrajectoryDataObject
                ├── FilteredTrajectoryDataObject
                ├── SegmentedTrajectoryDataObject
                └── MovementRepresentationDataObject
```

---

## 5. Recording-System Ontology

### 5.1 Foosball Table Environment

#### Custom class

```text
foosball:FoosballTableEnvironment
```

#### External mapping

```text
cora:RoboticEnvironment
```

#### Dataset instance

```text
foosball:foosball_table_environment
```

The foosball table and its surrounding experimental setup are interpreted as the robotic environment in which demonstrations are performed.

The same entity is therefore typed as:

```json
"@type": [
  "foosball:FoosballTableEnvironment",
  "cora:RoboticEnvironment"
]
```

### 5.2 Foosball Robotic System

#### Custom class

```text
foosball:FoosballRoboticSystem
```

#### External mapping

```text
cora:RoboticSystem
```

#### Dataset instance

```text
foosball:foosball_robotic_system
```

The robotic system is connected to the table environment through:

```text
cora:equippedWith
```

Conceptually:

```text
FoosballTableEnvironment
    cora:equippedWith
FoosballRoboticSystem
```

### 5.3 Foosball Robot

#### Custom class

```text
foosball:FoosballRobot
```

#### External mapping

```text
cora:Robot
```

#### Dataset instance

```text
foosball:foosball_robot
```

The relation from the robotic system to the robot is represented by:

```text
foosball:has_robot
```

Resulting in:

```text
FoosballRoboticSystem
    foosball:has_robot
FoosballRobot
```

### 5.4 Vision System

#### Custom class

```text
foosball:VisionSystem
```

#### External mapping

```text
sumo:ElectricDevice
```

The Basler camera used for recording is represented as both a domain-specific vision system and a general electric device.

The camera is linked to the robotic system using:

```text
foosball:has_supporting_device
```

Its serial number can additionally be represented through:

```text
foosball:serial_number
```

---

## 6. Human Expert

### Custom class

```text
foosball:HumanExpert
```

### External mapping

```text
sumo:Human
```

Experts are represented through anonymized identifiers such as:

```text
foosball:E001
foosball:E002
```

The semantic typing is:

```json
"@type": [
  "foosball:HumanExpert",
  "sumo:Human"
]
```

Experts are intentionally associated with **demonstration runs**, rather than globally with a skill.

The relation is expressed through:

```text
sumo:agent
```

For example:

```text
HumanDemonstrationRun
    sumo:agent
HumanExpert
```

This represents the fact that a specific human expert acted as the agent of a particular recorded demonstration.

---

## 7. Skill Model

### 7.1 Generic Skill Class

All represented foosball skills are instances of:

```text
foosball:FoosballSkill
```

A skill additionally receives one of three more specific skill classes.

### 7.2 Shot Skill

```text
foosball:ShotSkill
```

A shot skill describes a demonstrated behavior whose primary purpose is to shoot the ball toward the opponent's goal.

### 7.3 Control Skill

```text
foosball:ControlSkill
```

A control skill describes manipulation of the ball without the primary purpose of immediately passing it to another rod or shooting it at the goal.

Typical examples include:

- repositioning the ball,
- pin-to-pin transitions,
- side-to-pin transitions,
- and repeated ball-control movements.

### 7.4 Pass Skill

```text
foosball:PassSkill
```

A pass skill describes a ball transfer intended to move the ball from one controlled position or rod to another.

### 7.5 Skill Typing

Each represented skill is therefore typed twice:

```json
"@type": [
  "foosball:FoosballSkill",
  "foosball:ShotSkill"
]
```

or correspondingly:

```text
FoosballSkill + ControlSkill
FoosballSkill + PassSkill
```

The implemented mapping is:

| Logged `skill_type` | Domain class |
|---|---|
| `shot` | `foosball:ShotSkill` |
| `control` | `foosball:ControlSkill` |
| `pass` | `foosball:PassSkill` |

---

## 8. Skill Properties

A `foosball:FoosballSkill` can contain the following descriptive properties.

| Property | Meaning |
|---|---|
| `foosball:skill_id` | Dataset-specific skill identifier |
| `foosball:skill_type` | Skill category: shot, control, or pass |
| `foosball:skill_name` | Human-readable skill name |
| `foosball:mode` | Execution mode, e.g. single or double |
| `foosball:goal_direction` | Intended directional description |
| `foosball:bar_used` | Rod or rods involved in the skill |
| `foosball:description` | Additional skill description |
| `foosball:ball_position` | Structured start/end ball-position specification |
| `foosball:run_statistics` | Summary of recorded demonstrations |
| `foosball:has_recorded_run` | Links the skill to its valid recorded demonstration runs |

### Rod Representation

Rods are deliberately represented through:

```text
foosball:bar_used
```

with identifiers such as:

```text
B1
B2
B3
B5
```

No separate `FoosballRod` ontology class is introduced in the current model.

The rod identifier is therefore treated as a descriptive domain value rather than an independent ontology entity.

---

## 9. Ball-Position Model

Skill start and end conditions are represented through:

```text
foosball:BallPositionSpecification
```

A ball-position specification contains:

```text
foosball:start_zone
foosball:end_zone
foosball:end_zone_available
```

The input convention is:

```text
[start_zone, end_zone]
```

For example:

```json
["f2_B5_rs", "f1_B3_bf"]
```

A skill without a defined end zone can use:

```json
["f1_B3_fp", null]
```

The second case results in:

```text
foosball:end_zone_available = false
```

The current convention requires exactly two entries in this ball-position specification; the second value may be `null`.

### 9.1 Ball-Zone Class

Each defined ball zone becomes an entity of:

```text
foosball:FoosballBallZone
```

For example:

```text
foosball:f2_B5_rs
```

with:

```text
foosball:zone_label = "f2_B5_rs"
```

The compact zone identifier encodes information such as:

```text
figure
rod
ball-contact region
```

For example:

```text
f2_B5_rs
│  │  └── right side
│  └───── black five-player midfield rod
└──────── second figure
```

The ontology deliberately treats the complete zone identifier as one domain entity rather than decomposing every component into additional ontology classes.

---

## 10. Human Demonstration Runs

### Custom class

```text
foosball:HumanDemonstrationRun
```

### External mapping

```text
sumo:Process
```

A recorded run is interpreted as a process in which a human expert performs a foosball skill.

Each run is therefore typed as:

```json
"@type": [
  "foosball:HumanDemonstrationRun",
  "sumo:Process"
]
```

The current implementation also explicitly records:

```text
foosball:is_robot_motion = false
```

because the demonstrations in this dataset originate from human experts rather than autonomous execution.

### 10.1 Run Properties

| Property | Meaning |
|---|---|
| `foosball:hierarchy_id` | Dataset hierarchy identifier |
| `foosball:run_id` | Run identifier |
| `foosball:run_index_session` | Run index within the session |
| `foosball:run_index_within_skill` | Run index within the skill |
| `foosball:demonstrates_skill` | Skill demonstrated by the run |
| `sumo:agent` | Human expert performing the demonstration |
| `foosball:is_robot_motion` | Distinguishes human demonstration from robot motion |
| `foosball:segmentation_available` | Indicates whether segmented data exist |
| `foosball:processed_files_available` | References available data-processing levels |

---

## 11. Skill–Run Relationship

The ontology represents the relation in both directions.

From skill to run:

```text
foosball:has_recorded_run
```

Example:

```text
FoosballSkill
    foosball:has_recorded_run
HumanDemonstrationRun
```

From run to skill:

```text
foosball:demonstrates_skill
```

Example:

```text
HumanDemonstrationRun
    foosball:demonstrates_skill
FoosballSkill
```

This distinction is important because the **skill** represents the abstract demonstrated behavior, whereas the **run** represents one concrete recorded execution of that behavior.

Only valid demonstration runs are represented through `foosball:has_recorded_run`.

---

## 12. Skill Description

Additional non-structural textual information is grouped under:

```text
foosball:SkillDescription
```

The current implementation stores:

```text
foosball:notes
```

inside this object.

This separates free-text description from the structured semantic properties of the skill.

---

## 13. Run Statistics

Each skill contains a:

```text
foosball:SkillRunStatistics
```

object.

The current statistics include:

```text
foosball:attempted_runs_total
foosball:valid_runs_included
```

The total number of attempted runs includes both valid and invalid recordings, while only valid runs are represented through `foosball:has_recorded_run`.

This preserves information about the acquisition process without interpreting invalid runs as expert demonstrations.

---

## 14. Data-Object Model

The ontology distinguishes the processing state of a recording through dedicated data-object classes.

The following classes are used:

| Dataset level | Ontology class |
|---|---|
| RAW | `foosball:RawDataObject` |
| trajectory | `foosball:TrajectoryDataObject` |
| filtered | `foosball:FilteredTrajectoryDataObject` |
| segmented | `foosball:SegmentedTrajectoryDataObject` |
| representation | `foosball:MovementRepresentationDataObject` |

These classes correspond directly to the dataset processing hierarchy:

```text
RAW
 ↓
TrajectoryDataObject
 ↓
FilteredTrajectoryDataObject
 ↓
SegmentedTrajectoryDataObject
 ↓
MovementRepresentationDataObject
```

### 14.1 Processed Files Set

The available data objects of a run are grouped in:

```text
foosball:ProcessedFilesSet
```

Depending on which processing stages already exist, it may contain references such as:

```text
foosball:raw_data_object
foosball:trajectory_data_object
foosball:filtered_data_object
foosball:segmented_data_object
foosball:representation_data_object
```

Each data object points to the corresponding metadata file through:

```text
foosball:meta_path
```

The ontology therefore describes the semantic availability of processing levels, while the detailed numerical and processing provenance remains in the respective `.meta.json` files.

---

## 15. Movement Representation

The final derived stage is represented generically as:

```text
foosball:MovementRepresentationDataObject
```

This design is intentional.

The current implementation uses **Dynamic Movement Primitives (DMPs)**, but the ontology does not define a separate:

```text
DynamicMovementPrimitiveRepresentation
```

entity.

Instead, the concrete representation method and its parameters are documented inside the representation metadata.

This keeps the semantic data model extensible. A future representation method can use the same:

```text
foosball:MovementRepresentationDataObject
```

class without changing the higher-level skill ontology.

---

## 16. Dataset-Level Ontology Objects

The skill catalog itself is represented as:

```text
foosball:SkillCatalog
```

with a dataset instance:

```text
foosball:foosball_skill_catalog
```

Additional structural classes are used to organize the catalog.

### 16.1 Catalog Metadata

```text
foosball:CatalogMetadata
```

contains information such as:

```text
foosball:schema_name
foosball:schema_version
```

### 16.2 Ontology Alignment

```text
foosball:OntologyAlignment
```

documents the external concepts used by the current semantic model.

The current implementation references:

```text
cora:Robot
cora:RoboticSystem
cora:RoboticEnvironment

sumo:Human
sumo:Process
sumo:ElectricDevice
```

### 16.3 Dataset Hierarchy

```text
foosball:DatasetHierarchy
```

connects the semantic catalog with:

```text
foosball:dataset
foosball:session
```

It represents the dataset/session context in which the skills were recorded.

### 16.4 Data Summary

```text
foosball:DataSummary
```

provides aggregate information including:

```text
foosball:skills_total_in_source_metadata
foosball:skills_included
foosball:attempted_runs_total
foosball:valid_runs_included
foosball:invalid_runs_excluded
```

These values summarize the content represented in the skill catalog rather than replacing the run-level metadata.

---

## 17. Complete Class Mapping

| Foosball class | External alignment | Meaning |
|---|---|---|
| `foosball:FoosballTableEnvironment` | `cora:RoboticEnvironment` | Experimental foosball environment |
| `foosball:FoosballRoboticSystem` | `cora:RoboticSystem` | Integrated robotic foosball system |
| `foosball:FoosballRobot` | `cora:Robot` | Robot component of the setup |
| `foosball:VisionSystem` | `sumo:ElectricDevice` | Camera-based sensing system |
| `foosball:HumanExpert` | `sumo:Human` | Human demonstrator |
| `foosball:HumanDemonstrationRun` | `sumo:Process` | One recorded human skill execution |
| `foosball:FoosballSkill` | — | Generic foosball skill |
| `foosball:ShotSkill` | — | Shooting skill |
| `foosball:ControlSkill` | — | Ball-control skill |
| `foosball:PassSkill` | — | Passing skill |
| `foosball:FoosballBallZone` | — | Semantic ball-position zone |
| `foosball:BallPositionSpecification` | — | Start/end ball-zone description |
| `foosball:SkillDescription` | — | Descriptive skill information |
| `foosball:SkillRunStatistics` | — | Aggregated recording statistics |
| `foosball:ProcessedFilesSet` | — | Set of available processing objects |
| `foosball:RawDataObject` | — | Original recorded data |
| `foosball:TrajectoryDataObject` | — | Reconstructed state trajectory |
| `foosball:FilteredTrajectoryDataObject` | — | Filtered trajectory |
| `foosball:SegmentedTrajectoryDataObject` | — | Skill-relevant trajectory segment |
| `foosball:MovementRepresentationDataObject` | — | Parameterized movement representation |
| `foosball:SkillCatalog` | — | Dataset-wide semantic skill catalog |
| `foosball:CatalogMetadata` | — | Skill-catalog metadata |
| `foosball:OntologyAlignment` | — | Documentation of external ontology mappings |
| `foosball:DatasetHierarchy` | — | Dataset/session hierarchy |
| `foosball:DataSummary` | — | Aggregate catalog statistics |

A dash indicates that the class was introduced as a dataset-specific concept and no direct external ontology class is currently asserted.

---

## 18. Principal Object Relationships

| Property | Subject | Object | Meaning |
|---|---|---|---|
| `cora:equippedWith` | `FoosballTableEnvironment` | `FoosballRoboticSystem` | Robotic system installed in the environment |
| `foosball:has_robot` | `FoosballRoboticSystem` | `FoosballRobot` | Robot belonging to the system |
| `foosball:has_supporting_device` | `FoosballRoboticSystem` | `VisionSystem` | Supporting sensing device |
| `foosball:has_recorded_run` | `FoosballSkill` | `HumanDemonstrationRun` | Recorded realization of a skill |
| `foosball:demonstrates_skill` | `HumanDemonstrationRun` | `FoosballSkill` | Skill represented by a run |
| `sumo:agent` | `HumanDemonstrationRun` | `HumanExpert` | Human who performed the run |
| `foosball:ball_position` | `FoosballSkill` | `BallPositionSpecification` | Ball configuration associated with a skill |
| `foosball:start_zone` | `BallPositionSpecification` | `FoosballBallZone` | Initial ball zone |
| `foosball:end_zone` | `BallPositionSpecification` | `FoosballBallZone` | Final ball zone |
| `foosball:processed_files_available` | `HumanDemonstrationRun` | `ProcessedFilesSet` | Available data products of a run |

---

## 19. Example Semantic Representation

A simplified example for one shot skill is:

```json
{
  "@id": "foosball:session-01_2026-08-24_skill_005",
  "@type": [
    "foosball:FoosballSkill",
    "foosball:ShotSkill"
  ],
  "foosball:skill_id": "skill_005",
  "foosball:skill_type": "shot",
  "foosball:skill_name": "Push Shot, Long",
  "foosball:bar_used": [
    "B3"
  ],
  "foosball:ball_position": {
    "@type": "foosball:BallPositionSpecification",
    "foosball:start_zone": {
      "@id": "foosball:f2_B3_ls",
      "@type": "foosball:FoosballBallZone",
      "foosball:zone_label": "f2_B3_ls"
    },
    "foosball:end_zone": null,
    "foosball:end_zone_available": false
  },
  "foosball:has_recorded_run": [
    {
      "@id": "foosball:se-01_run_HH-MM-SS",
      "@type": [
        "foosball:HumanDemonstrationRun",
        "sumo:Process"
      ],
      "foosball:demonstrates_skill": {
        "@id": "foosball:session-01_2026-08-24_skill_005"
      },
      "sumo:agent": [
        {
          "@id": "foosball:E001",
          "@type": [
            "foosball:HumanExpert",
            "sumo:Human"
          ]
        }
      ],
      "foosball:is_robot_motion": false
    }
  ]
}
```

This example illustrates the central distinction between:

```text
abstract skill
        ↓
concrete human demonstration
        ↓
recorded and derived data objects
```

---

## 20. Scope and Limitations

The vocabulary was developed specifically for semantic documentation and reuse of the Foosball Skill Sequencing Dataset.

It is intentionally limited to concepts required by the dataset.

In particular:

- rods are currently represented as values of `foosball:bar_used`, not as independent ontology entities;
- human experts are associated with concrete demonstration runs through `sumo:agent`;
- only valid demonstration runs are included as recorded demonstrations in the skill catalog;
- invalid acquisitions remain part of the dataset provenance but are not modeled as expert demonstration instances;
- ball zones are represented as compact domain entities rather than decomposed into separate figure, rod, orientation, and contact-location classes;
- movement representations are modeled generically as `MovementRepresentationDataObject`;
- DMP-specific semantics remain in the representation metadata rather than in a dedicated DMP ontology class.

The model should therefore be interpreted as an **application ontology / ontology-aligned domain vocabulary for this dataset**, rather than as an attempt to construct a comprehensive ontology of the game of foosball.

---

## 21. Relation to the Dataset Metadata

The ontology does not replace the dataset's technical metadata.

Instead, the documentation layers have complementary purposes:

```text
project_identification.yaml
    → project-level identification and research-data information

dictionary.yaml
    → semantics of tabular fields, units and datatypes

*.meta.json
    → provenance of individual RAW and derived data objects

skill_catalog.json
    → ontology-aligned semantic description of skills,
      demonstrations, actors and available data objects
```

The skill catalog is rebuilt from the skill logging files, RAW metadata and the processing levels already available in the dataset. This makes the semantic representation follow the current state of the dataset rather than being maintained independently.

---

## 22. Summary

The developed ontology layer connects three semantic levels:

```text
GENERAL CONCEPTS
CORA / SUMO
        ↓
DOMAIN CONCEPTS
foosball:
        ↓
DATASET INSTANCES
sessions, skills, runs, experts and data objects
```

Its central semantic model is:

```text
HumanExpert
    │
    │ sumo:agent
    ▼
HumanDemonstrationRun
    │
    │ demonstrates_skill
    ▼
FoosballSkill
    ├── ShotSkill
    ├── ControlSkill
    └── PassSkill
```

combined with:

```text
HumanDemonstrationRun
    │
    └── ProcessedFilesSet
        ├── RawDataObject
        ├── TrajectoryDataObject
        ├── FilteredTrajectoryDataObject
        ├── SegmentedTrajectoryDataObject
        └── MovementRepresentationDataObject
```

and the physical-system context:

```text
FoosballTableEnvironment
        │
        └── FoosballRoboticSystem
            ├── FoosballRobot
            └── VisionSystem
```

This structure provides a machine-readable semantic connection between the demonstrated behavior, the human demonstrator, the physical recording environment and all data products derived from the original recording.
