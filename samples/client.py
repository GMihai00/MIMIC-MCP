"""Call the transfer history tool on a running MIMIC MCP server."""

import argparse
import asyncio
import json
import os

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject_id", type=int)
    parser.add_argument("hadm_id", type=int)
    parser.add_argument("--url", default="http://127.0.0.1:8081/mcp")
    args = parser.parse_args()

    token = os.getenv("MIMIC_BEARER_TOKEN", "").strip()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    transport = StreamableHttpTransport(args.url, headers=headers)
    async with Client(transport) as client:
        result = await client.call_tool(
            "get_patient_transfer_history",
            {"subject_id": args.subject_id, "hadm_id": args.hadm_id},
        )
        print(json.dumps(result.data, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
