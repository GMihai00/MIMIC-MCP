# MIMIC-MCP

MIMIC-MCP is a read-only research MCP server that lets agents query local MIMIC-IV data within a predefined benchmark case. It has no unrestricted mode, does not download data, and does not expose a general SQL tool. See the [official MIMIC database documentation](https://mimic.mit.edu/) for dataset structure, table definitions, and access policies.

## Available tools

**Note**: Missing datasets or tables hide dependent tools. To ensure the full list of tools is available you will need to have all required datasets prepared on disk before starting the server.

| Tool                                                 | Dataset       | Returns                                                                                                                                |
| ---------------------------------------------------- | ------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `retrieve_entire_hospital_stay`                    | MIMIC-IV      | Combined transfers, ICU stays, procedures, and medications within the case window, not through discharge.                              |
| `retrieve_patient_admission_preliminary_diagnosis` | MIMIC-IV      | Explicitly reports that current-admission ICD diagnoses are withheld because their availability cannot be verified.                    |
| `get_patient_transfer_history`                     | MIMIC-IV      | Care-unit transfers and their times.                                                                                                   |
| `get_patient_procedures_history`                   | MIMIC-IV      | Timestamped ICU procedures completed and recorded by the cutoff; excludes retrospective ICD procedure codes.                           |
| `get_patient_prescribed_medication_history`        | MIMIC-IV      | Prescriptions with a linked provider order entered by the cutoff. Order time is a proxy for availability, not proof of administration. |
| `get_patient_medication_administration_history`    | MIMIC-IV      | Administrations charted in the window and documented in eMAR by the cutoff.                                                            |
| `get_patient_vitals`                               | MIMIC-IV      | Vital signs charted in the ICU.                                                                                                        |
| `get_patient_icu_stay_summary`                     | MIMIC-IV      | ICU stays associated with the admission.                                                                                               |
| `get_patient_icu_events`                           | MIMIC-IV      | Filtered chart events for a specified ICU stay.                                                                                        |
| `get_patient_abnormal_lab_results`                 | MIMIC-IV      | Flagged lab results; missing results do not imply normal values.                                                                       |
| `get_patient_radiology_reports`                    | MIMIC-IV-Note | Original radiology reports and addenda, not images.                                                                                    |
| `get_patient_admission_context`                    | MIMIC-IV      | Admission type and location, recorded sex, and de-identified age at admission.                                                         |
| `get_patient_admission_history`                    | MIMIC-IV      | Completed prior admissions, coded diagnoses, and historical prescriptions before the current encounter.                                |
| `get_patient_service_history`                      | MIMIC-IV      | Admitting service and subsequent service changes.                                                                                      |
| `get_patient_lab_results`                          | MIMIC-IV      | Available lab results, including unflagged results.                                                                                    |
| `get_patient_microbiology_results`                 | MIMIC-IV      | Microbiology results recorded by the cutoff.                                                                                           |
| `get_patient_icu_assessments`                      | MIMIC-IV      | Selected neurologic, rhythm, and respiratory assessments and settings.                                                                 |
| `get_patient_urine_output`                         | MIMIC-IV      | Recorded urine output measurements, not a complete fluid balance.                                                                      |
| `get_patient_ed_triage`                            | MIMIC-IV-ED   | Chief complaint, initial vitals, pain, and acuity from the linked ED stay.                                                             |
| `get_patient_ed_vitals`                            | MIMIC-IV-ED   | Timestamped vitals, rhythm, and pain from the linked ED stay.                                                                          |

## Requirements

Use Python 3.12 or newer and an MCP client that supports Streamable HTTP with an Authorization header. The server reads the local CSV or CSV.GZ exports.

1. Create a [PhysioNet account](https://physionet.org/register/). Complete the required human-subjects research training ([CITI instructions](https://physionet.org/about/citi-course/)), submit a [credentialing application](https://physionet.org/settings/credentialing/), and wait for approval. See the [official MIMIC access guide](https://mimic.mit.edu/docs/gettingstarted/) for details.
2. Sign in, open each dataset you need below, and go to its **Files** section. Request access and sign that dataset's Data Use Agreement (DUA).
3. Once access is granted, download the files from **Files**. For bulk downloads, use the download command shown on the PhysioNet dataset page. Preserve the directory layout:
   - [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/#files-panel): download `hosp/` and `icu/` for the full core catalog. You can supply just one directory if you only need its tools.
   - [MIMIC-IV-Note 2.2](https://physionet.org/content/mimic-iv-note/2.2/#files-panel) (optional): download `note/radiology.csv.gz` for radiology. Discharge notes are not needed.
   - [MIMIC-IV-ED 2.2](https://physionet.org/content/mimic-iv-ed/2.2/#files-panel) (optional): download `ed/edstays.csv.gz`, `ed/triage.csv.gz`, and `ed/vitalsign.csv.gz` for the case-scoped ED tools.

Keep downloads and tool results under the DUA. A local server does not mean the MCP client or its model handles data locally. Use only clients and models permitted to receive MIMIC data.

## Data preparation

To prepare all three datasets, run the commands below. The first imports the core MIMIC-IV `hosp/` and `icu/` exports into `mimiciv.duckdb` in the dataset root. Core preparation is optional: the server can also query the core CSV or CSV.GZ exports directly. Note and ED must be prepared before use; skip their commands if you did not download those datasets.

```bash
mimic-mcp-prepare --local-data-path /data/mimic-iv/3.1
mimic-mcp-prepare-note --local-note-path /data/mimic-iv-note/2.2/note
mimic-mcp-prepare-ed --local-ed-path /data/mimic-iv-ed/2.2
```

Note and ED preparation writes a DuckDB file alongside `note/` or `ed/`. Keep the source exports in place: the server checks their metadata and does not prepare datasets at startup. Use the same paths for preparation and startup.

| Startup argument      | Environment variable alternative | Directory to pass                                                                                                     |
| --------------------- | -------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `--local-data-path` | `MIMIC_LOCAL_DATA_PATH`        | Directory containing `hosp/` and/or `icu/`, or a directory containing a `3.1/` subdirectory with those exports. |
| `--local-note-path` | `MIMIC_LOCAL_NOTE_PATH`        | MIMIC-IV-Note `note/` directory, such as `/data/mimic-iv-note/2.2/note`.                                          |
| `--local-ed-path`   | `MIMIC_LOCAL_ED_PATH`          | `ed/` itself, its parent, or a directory containing `2.2/ed/`.                                                    |

## Start the server

Pass the local MIMIC-IV data path and, optionally, a time cutoff and an [access policy](#access-control):

```bash
mimic-mcp --local-data-path /data/mimic-iv/3.1 --cutoff-hours 6 --access-policy /path/to/access.json
```

| Server option          | Default                 | Effect                                                                                                                               |
| ---------------------- | ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `--cutoff-hours`     | none (no cutoff)        | Finite, nonnegative hours such as `6` or `2.5` after admission. Applies to clinical queries with or without `--access-policy`. |
| `--access-policy`    | none (open access)      | [Access-policy JSON](#access-policy-config) that restricts which patient/admission each client may query.                             |
| `--trace-file`       | none                    | Append JSONL traces with separate `subject_id`, `hadm_id`, and `cutoff_hours` fields (`null` when no cutoff is set).         |
| `--host`, `--port` | `127.0.0.1`, `8081` | Streamable HTTP bind address.                                                                                                        |

### Time cutoff

Set `--cutoff-hours` once at server startup. Clinical retrieval uses the requested patient's admission in `hosp/admissions` to bound current-encounter evidence from encounter start (the earlier of ED registration and admission) through `admittime + cutoff_hours`. For example, `--cutoff-hours 2.5` includes data available up to 10:30 for an 08:00 admission. Callers can narrow the window with `start_time` and `end_time` but cannot extend it.

Omitting `--cutoff-hours` removes the server's upper time limit. Prior-admission history still ends before the current encounter, and ED tools still require a unique linked encounter. These queries need admission data even without a cutoff.

Add the paths for any optional datasets you prepared. Command-line paths override environment variables. To read a dotenv file, pass `--env-file /path/to/config.env` explicitly. If tools are missing, check the startup warnings, supply or prepare the missing data, and restart.

Connect your Streamable HTTP client to `http://127.0.0.1:8081/mcp`. The server handles requests independently without keeping an MCP session open between calls. It binds to loopback by default. Use TLS if serving beyond loopback.

### Run the sample client

For local testing without authentication, set `MIMIC_LOCAL_DATA_PATH` in the workspace root `.env` file. Optionally set `MIMIC_LOCAL_NOTE_PATH` and `MIMIC_LOCAL_ED_PATH` there too. Select **MIMIC MCP: Start server (no authentication)** in VS Code and press **F5**. The launch configuration loads `.env` without prompting for paths. Leave the server running on `127.0.0.1:8081`.

Start the server with `hosp/transfers` available. In VS Code, select **MIMIC MCP: Run sample client** and press **F5**. Enter a `subject_id` and `hadm_id` from your dataset. Leave the JWT prompt blank for open access, or enter the token without the `Bearer` prefix.

From a terminal, run [the sample](samples/client.py) with your IDs in place of `1` and `10`. For authenticated access, supply the JWT through `MIMIC_BEARER_TOKEN`.

```bash
.venv/bin/python samples/client.py 1 10
```

The client prints the admission's transfer history as JSON. Use `--url` to override the default endpoint.

## Access control

Access control is optional. It checks only whether the caller may query the requested `subject_id` and `hadm_id`. It never reads clinical data or evaluates clinical timestamps. Without `--access-policy`, the server logs a warning and lets any client query any admission without a token. Use this only on a trusted loopback setup.

To enforce access control, pass `--access-policy /path/to/access.json`. Configure the trusted client to send `Authorization: Bearer <JWT>` on every tool request. Keep the token out of agent prompts and tool arguments.

The server verifies the signature, issuer, audience, and expiry. Both the token and a policy grant that trusts its issuer must permit the tool call's patient and admission. Grants can use `"*"` for either ID. A token must name one concrete patient and admission. An MCP session ID alone does not grant access.

### Access-policy config

The access-policy JSON contains only the audience and grants below. Unknown fields are rejected, so older configs with `cutoff_hours` or `history_lookback_days` fail at startup.

| Field                        | Type                           | Meaning                                                                            |
| ---------------------------- | ------------------------------ | ---------------------------------------------------------------------------------- |
| `audience`                 | non-empty string               | Required JWT `aud` value.                                                        |
| `grants`                   | non-empty array                | Each entry allows its trusted issuers to authorize one patient/admission pattern.  |
| `grants[].subject_id`      | positive integer or `"*"`    | Patient the grant covers.                                                          |
| `grants[].hadm_id`         | positive integer or `"*"`    | Admission the grant covers.                                                        |
| `grants[].trusted_issuers` | non-empty array of issuer URLs | OIDC issuers whose tokens this grant accepts. HTTPS, or `http` on loopback only. |

Grants for the same pair are combined. For example, using synthetic IDs:

```json
{
  "audience": "mimic-mcp",
  "grants": [
    {"subject_id": 1, "hadm_id": 10, "trusted_issuers": ["https://auth.example.org/realms/research"]},
    {"subject_id": 2, "hadm_id": "*", "trusted_issuers": ["https://auth.example.org/realms/research"]}
  ]
}
```

Each trusted issuer is an OpenID Connect issuer URL. The server never receives signing keys. Instead, it uses standard OIDC discovery: it fetches `<issuer>/.well-known/openid-configuration`, checks that the metadata `issuer` matches, and downloads the public keys from `jwks_uri`. Keys are cached for five minutes and refreshed when a token uses an unknown `kid`, so the issuer can rotate keys without restarting the server.

The issuer's identity is established with HTTPS, using the host operating system's CA trust store. To trust a private issuer, install its CA certificate at the system level, for example with `update-ca-certificates` on Debian or Ubuntu. Plain `http` issuers are accepted only on loopback. Restart the server after changing grants.

The issuer signs an asymmetric token (RS, PS, ES, or EdDSA) with a `kid` header. Required claims are `iss` (issuer URL), `sub` (client identity), `aud` (configured audience), `exp` (token expiration as Unix seconds), `subject_id` and `hadm_id` (positive integers). Clinical timestamps and cutoff claims are ignored. Use short-lived tokens.

For example, `{"subject_id":"*","hadm_id":"*","trusted_issuers":["https://auth.example.org/realms/research"]}` allows that issuer to authorize any admission. Use this only for issuers you trust with the entire dataset.

### Local testing with a development issuer

Save this example as `access.json`. Replace `1` and `10` with a subject/admission pair in your local dataset, and use the same values in the client grant below.

```json
{
  "audience": "mimic-mcp",
  "grants": [
    {
      "subject_id": 1,
      "hadm_id": 10,
      "trusted_issuers": ["http://127.0.0.1:8765"]
    }
  ]
}
```

> **Development only.** This sample issuer is for local testing only. It uses a temporary key and has no client authentication. For production, put third-party trusted OIDC issuers in `trusted_issuers`, such as your organization's identity provider, and have the runner obtain tokens from them.

Start the MCP server:

```bash
mimic-mcp \
  --local-data-path /data/mimic-iv/3.1 \
  --local-note-path /data/mimic-iv-note/2.2/note \
  --local-ed-path /data/mimic-iv-ed/2.2 \
  --access-policy /path/to/access.json \
  --cutoff-hours 6
```

In your runner, create the development issuer once. It serves OIDC discovery and JWKS on a background thread, so the MCP server can verify its tokens. It stays available for the runner's lifetime. After that, create MCP clients whenever you need them. Each client's transport gets a callback that mints a short-lived token for that client's grant before each request.

```python
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport


class DevIssuer:
    """Loopback OIDC issuer for development. Do not use in production."""

    def __init__(self, url="http://127.0.0.1:8765", audience="mimic-mcp"):
        self.url, self.audience = url, audience
        self._key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self._kid = uuid4().hex
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self._key.public_key()))
        jwk.update({"kid": self._kid, "use": "sig", "alg": "RS256"})
        documents = {
            "/.well-known/openid-configuration": {"issuer": url, "jwks_uri": f"{url}/jwks"},
            "/jwks": {"keys": [jwk]},
        }

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path not in documents:
                    self.send_error(404)
                    return
                body = json.dumps(documents[self.path]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        host, port = url.removeprefix("http://").split(":")
        self._server = ThreadingHTTPServer((host, int(port)), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def token(self, subject_id, hadm_id, lifetime_seconds=300):
        claims = {
            "iss": self.url, "sub": "local-runner", "aud": self.audience,
            "exp": int(time.time()) + lifetime_seconds,
            "subject_id": subject_id, "hadm_id": hadm_id,
        }
        return jwt.encode(claims, self._key, algorithm="RS256", headers={"kid": self._kid})

    def close(self):
        self._server.shutdown()
        self._server.server_close()


class TokenAuth(httpx.Auth):
    """Adds a fresh bearer token from `fetch_token` to every MCP HTTP request."""

    def __init__(self, fetch_token):
        self.fetch_token = fetch_token

    def auth_flow(self, request):
        request.headers["Authorization"] = f"Bearer {self.fetch_token()}"
        yield request


# Once, at runner startup:
issuer = DevIssuer()

# Whenever an agent needs access to one admission:
grant = {"subject_id": 1, "hadm_id": 10}
transport = StreamableHttpTransport(
    "http://127.0.0.1:8081/mcp",
    auth=TokenAuth(lambda: issuer.token(**grant)),
)
async with Client(transport) as client:
    result = await client.call_tool(
        "get_patient_transfer_history", {"subject_id": 1, "hadm_id": 10},
    )
```

Run the `async with` block from the runner's async code, and call `issuer.close()` when the runner shuts down. The agent only gets the connected client, never the token or signing key. The server still rejects any call outside the grant, even though this issuer will sign any grant the runner requests.

## Build and test the package

MIMIC MCP is distributed as a Python wheel (`.whl`), not a NuGet package. From the repository root, use Python 3.12 or newer to build the wheel and install it in a fresh virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip wheel --no-deps --wheel-dir dist .
python -m pip install dist/mimic_mcp-1.0.0-py3-none-any.whl
```

Use the filename printed by `pip wheel` if the package version differs from the example.

Check the installed dependencies, verify the CLI starts, and run the test suite against the installed package:

```bash
python -m pip check
mimic-mcp --help
python -m unittest discover -s tests -v
```

The tests use synthetic data and do not require a MIMIC download. The HTTP integration tests need permission to bind to local loopback ports. A successful run ends with `OK`.

## Get to know more

For more client usage sample, visit the [GitHub repository](https://github.com/GMihai00/MIMIC-MCP). You can find more usage `samples` as well as instructions on how to contribute to the repo.

## Contributing

Contributions are welcome, from bug fixes to new model providers. Fork the
repository, make your change with tests, and open a pull request against
`master`; it is merged once the CI checks pass and a maintainer approves it.

To add a provider, subclass `rta_harness.Agent` and implement `chat()`. The
base class already supplies MCP tool registration, delegation to other
agents, token-usage tracking, and OpenTelemetry instrumentation, so a new
provider only has to translate between the harness and its model API.
`CopilotMCPAgent` and `OllamaMCPAgent` are reference implementations, and
agents from different providers can be mixed in the same fleet.