"""Minimal client for the BAFU open-data GraphQL API (https://data.bafu.admin.ch/api).

Standard library only. The API returns at most 10 000 rows per query, so long series
must be fetched in time windows (see fetch_series in download_bafu.py).
"""
import json
import time
import urllib.error
import urllib.request

ENDPOINT = "https://data.bafu.admin.ch/api"


def gql(query, variables=None, retries=4):
    """POST a GraphQL query and return the `data` object. Raises on GraphQL errors."""
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    for k in range(retries):
        req = urllib.request.Request(ENDPOINT, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                payload = json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 403:  # edge rate limit (500 requests / 5 min): wait and retry
                time.sleep(30 * (k + 1))
                continue
            raise
        if "errors" in payload:
            raise RuntimeError(payload["errors"])
        return payload["data"]
    raise RuntimeError("BAFU API: repeated HTTP 403 (rate limit?)")


STATIONS = """query($nos:[String!]) { water { observations {
  stations(where:{no:{_in:$nos}}, limit:100) { no name riverName elevation coverageFrom coverageTo status } } } }"""
