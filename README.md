# MIMIC-MCP

MIMIC-MCP is a read-only research MCP server that lets agents query local MIMIC-IV data within a predefined benchmark case. It has no unrestricted mode, does not download data, and does not expose a general SQL tool. See the [official MIMIC database documentation](https://mimic.mit.edu/) for dataset structure, table definitions, and access policies.

## Available tools

**Note**: Missing datasets or tables hide dependent tools. To ensure the full list of tools is available you will need to have all required datasets prepared on disk before starting the server.

| Tool | Dataset | Returns |
| --- | --- | --- |
| `retrieve_entire_hospital_stay` | MIMIC-IV | Combined transfers, ICU stays, procedures, and medications within the case window, not through discharge. |
| `retrieve_patient_admission_preliminary_diagnosis` | MIMIC-IV | Explicitly reports that current-admission ICD diagnoses are withheld because their availability cannot be verified. |
| `get_patient_transfer_history` | MIMIC-IV | Care-unit transfers and their times. |
| `get_patient_procedures_history` | MIMIC-IV | Timestamped ICU procedures completed and recorded by the cutoff; excludes retrospective ICD procedure codes. |
| `get_patient_prescribed_medication_history` | MIMIC-IV | Prescriptions with a linked provider order entered by the cutoff. Order time is a proxy for availability, not proof of administration. |
| `get_patient_medication_administration_history` | MIMIC-IV | Administrations charted in the window and documented in eMAR by the cutoff. |
| `get_patient_vitals` | MIMIC-IV | Vital signs charted in the ICU. |
| `get_patient_icu_stay_summary` | MIMIC-IV | ICU stays associated with the admission. |
| `get_patient_icu_events` | MIMIC-IV | Filtered chart events for a specified ICU stay. |
| `get_patient_abnormal_lab_results` | MIMIC-IV | Flagged lab results; missing results do not imply normal values. |
| `get_patient_radiology_reports` | MIMIC-IV-Note | Original radiology reports and addenda, not images. |
| `get_patient_admission_context` | MIMIC-IV | Admission type and location, recorded sex, and de-identified age at admission. |
| `get_patient_admission_history` | MIMIC-IV | Completed prior admissions, coded diagnoses, and historical prescriptions within the allowed lookback. |
| `get_patient_service_history` | MIMIC-IV | Admitting service and subsequent service changes. |
| `get_patient_lab_results` | MIMIC-IV | Available lab results, including unflagged results. |
| `get_patient_microbiology_results` | MIMIC-IV | Microbiology results recorded by the cutoff. |
| `get_patient_icu_assessments` | MIMIC-IV | Selected neurologic, rhythm, and respiratory assessments and settings. |
| `get_patient_urine_output` | MIMIC-IV | Recorded urine output measurements, not a complete fluid balance. |
| `get_patient_ed_triage` | MIMIC-IV-ED | Chief complaint, initial vitals, pain, and acuity from the linked ED stay. |
| `get_patient_ed_vitals` | MIMIC-IV-ED | Timestamped vitals, rhythm, and pain from the linked ED stay. |

### Patient and time boundaries

- **The client fixes the case.** In multi-case use, configure a trusted Streamable HTTP client to attach the predefined `x-benchmark-case-id` and a unique `x-benchmark-run-id` to each request. The agent should be able to call tools, not edit the headers, choose another endpoint, or reach the server directly. The headers select a case; they are not authentication credentials.
- **The server enforces the case.** Every tool requires the patient ID (`subject_id`) and hospital admission ID (`hadm_id`) from that case. The server rejects missing case/run headers in multi-case use, attempts to rebind a run to another case, IDs outside the case, and disallowed resources. The combined stay tool requires the `admission`, `transfers`, `procedures`, and `medications` resources.
- **The server enforces time bounds.** Omitted bounds default to the case's evidence window. Requests can narrow the window but cannot extend it. When availability is recorded separately, the server checks that timestamp as well as the event time. Optional prior-admission history uses a separate fixed lookback for the same patient. ED tools require a unique linked encounter and withhold ED evidence if the link is missing or ambiguous.

## Requirements

Use Python 3.12 or newer and an MCP client that supports Streamable HTTP with predefined request headers for multi-case use. The machine running the server needs access to the local CSV or CSV.GZ exports.

1. Create a [PhysioNet account](https://physionet.org/register/). Complete the required human-subjects research training ([CITI instructions](https://physionet.org/about/citi-course/)), submit a [credentialing application](https://physionet.org/settings/credentialing/), and wait for approval. See the [official MIMIC access guide](https://mimic.mit.edu/docs/gettingstarted/) for details.
2. Sign in, open each dataset you need below, and go to its **Files** section. Request access and sign that dataset's Data Use Agreement (DUA).
3. Once access is granted, download the files from **Files**. For bulk downloads, use the download command shown on the PhysioNet dataset page. Preserve the directory layout:
   - [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/#files-panel): download `hosp/` and `icu/` for the full core catalog. You can supply just one directory if you only need its tools.
   - [MIMIC-IV-Note 2.2](https://physionet.org/content/mimic-iv-note/2.2/#files-panel) (optional): download `note/radiology.csv.gz` for radiology. Discharge notes are not needed.
   - [MIMIC-IV-ED 2.2](https://physionet.org/content/mimic-iv-ed/2.2/#files-panel) (optional): download `ed/edstays.csv.gz`, `ed/triage.csv.gz`, and `ed/vitalsign.csv.gz` for the case-scoped ED tools.

Keep downloads and tool results under the DUA. A local server does not mean the MCP client or its model handles data locally. Use only clients and models permitted to receive MIMIC data.

## Start the server

Start the local server with a case-scope JSONL file (or a directory containing case JSONL files) and an absolute path to the local data:

```bash
mimic-mcp --cases /data/cases.jsonl --local-data-path /data/mimic-iv/3.1
```

Point the client's Streamable HTTP connection at `http://127.0.0.1:8081/mcp`. Set `x-benchmark-case-id` to the case's `case_id` and `x-benchmark-run-id` to a unique value for the attempt. Keep both values fixed for that attempt. The server binds to loopback by default.

Each case specifies `case_id`, `cohort_version`, `subject_id`, `hadm_id`, `admittime`, `cutoff_hours` (6, 12, or 24), and `cutoff_time` (admission time plus those hours). Use timezone-naive MIMIC timestamps and do not include diagnosis labels. If your cases specify `allowed_resources` explicitly, include `procedures` and `medications` to enable the corresponding tools.

For one fixed case, replace `--cases /data/cases.jsonl` with `--case-scope /data/scope.json`. The server fixes the case at startup, so headers are not required. A client that launches the process directly can use `--transport stdio` with this option.

Set dataset paths on the server process, not in individual tool calls. Omit any optional dataset you don't have. If tools are missing, check the startup warnings, supply or prepare the missing data, and restart.

| Startup argument | Environment variable alternative | Directory to pass |
| --- | --- | --- |
| `--local-data-path` | `MIMIC_LOCAL_DATA_PATH` | Directory containing `hosp/` and/or `icu/`, or a directory containing a `3.1/` subdirectory with those exports. |
| `--local-note-path` | `MIMIC_LOCAL_NOTE_PATH` | MIMIC-IV-Note `note/` directory, such as `/data/mimic-iv-note/2.2/note`. |
| `--local-ed-path` | `MIMIC_LOCAL_ED_PATH` | `ed/` itself, its parent, or a directory containing `2.2/ed/`. |

Command-line paths override environment variables. To read a dotenv file, pass `--env-file /path/to/config.env` explicitly.

Core MIMIC-IV can run directly from the CSV exports. If you supply Note or ED data, prepare the corresponding database before starting the server. Use the same paths for preparation and startup:

```bash
mimic-mcp-prepare-note --local-note-path /data/mimic-iv-note/2.2/note
mimic-mcp-prepare-ed --local-ed-path /data/mimic-iv-ed/2.2
```

Preparation writes a DuckDB file alongside `note/` or `ed/`. Keep the source exports in place: the server checks their metadata and does not prepare datasets at startup.
