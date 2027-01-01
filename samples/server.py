"""Run a loopback-only MCP demo with one-hour JWTs for one patient's admissions."""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

from mimic_mcp.benchmark.data import HOSP
from mimic_mcp.database.local_data import LocalQueryClient
from mimic_mcp.environment import load_environment, resolve_dataset
from mimic_mcp.server import main as run_server


ISSUER = "http://127.0.0.1:8765"
AUDIENCE = "mimic-mcp"


def issuer_handler(public_key, kid):
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(public_key))
    jwk.update(kid=kid, use="sig", alg="RS256")
    documents = {
        "/.well-known/openid-configuration": {"issuer": ISSUER, "jwks_uri": f"{ISSUER}/jwks"},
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

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject_id", type=int)
    args = parser.parse_args()
    if args.subject_id <= 0:
        parser.error("subject_id must be positive")

    env_file = Path(__file__).resolve().parents[1] / ".env"
    if env_file.is_file():
        load_environment([env_file])
    source = LocalQueryClient(resolve_dataset(args, "local_data_path"))
    admissions = source.query(
        f"SELECT DISTINCT hadm_id FROM `{HOSP}.admissions` WHERE subject_id = @subject_id ORDER BY hadm_id",
        job_config={"subject_id": args.subject_id},
    ).to_dataframe()
    if admissions.empty:
        parser.error("No admissions found for this subject")

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    kid = uuid4().hex
    handler = issuer_handler(key.public_key(), kid)
    with ThreadingHTTPServer(("127.0.0.1", 8765), handler) as issuer, TemporaryDirectory(
        prefix="mimic-demo-",
    ) as directory:
        policy = Path(directory) / "access.json"
        policy.write_text(json.dumps({
            "audience": AUDIENCE,
            "grants": [{"subject_id": args.subject_id, "hadm_id": "*", "trusted_issuers": [ISSUER]}],
        }), encoding="utf-8")
        expires = int(time.time()) + 3600
        tokens = {
            str(hadm_id): jwt.encode({
                "iss": ISSUER, "sub": "local-demo", "aud": AUDIENCE, "exp": expires,
                "subject_id": args.subject_id, "hadm_id": int(hadm_id),
            }, key, algorithm="RS256", headers={"kid": kid})
            for hadm_id in admissions["hadm_id"]
        }
        token_file = Path(directory) / "tokens.json"
        token_file.touch(mode=0o600)
        token_file.write_text(json.dumps(tokens, indent=2), encoding="utf-8")
        print(f"One-hour JWTs by admission ID: {token_file}", flush=True)

        threading.Thread(target=issuer.serve_forever, daemon=True).start()
        try:
            run_server(["--host", "127.0.0.1", "--port", "8081", "--access-policy", str(policy)])
        finally:
            issuer.shutdown()


if __name__ == "__main__":
    main()
