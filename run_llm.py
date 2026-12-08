"""Re-parse the public notices with the caller's own Volcengine Ark API key."""
import argparse
import csv
import json
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

from shared.notice_parser import MODEL, parse, prompt_for

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def request_body(notice, scenes, model, max_output_tokens):
    # prompt_for selects only id, text and public candidates, never gold labels.
    return {"model": model, "stream": False,
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": prompt_for(notice, scenes)}]}],
            "max_output_tokens": max_output_tokens}


def call(body, base_url, key):
    request = urllib.request.Request(
        base_url.rstrip("/") + "/responses",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        method="POST")
    try:
        with urllib.request.urlopen(request, timeout=150) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Ark returned HTTP {exc.code}; check your account and model access.") from None
    except (urllib.error.URLError, TimeoutError, ValueError):
        raise RuntimeError("Ark request failed. No automatic retry was made.") from None


def interpret(text, notice):
    """Apply the original schema check and conservative fallback, without gold labels."""
    try:
        value = parse(text)
        if not isinstance(value, dict):
            raise ValueError("Expected an object")
        plausible = value["plausible"]
        valid = (value["id"] == notice["id"]
                 and value["point"] in notice["candidates"]
                 and isinstance(plausible, list) and bool(plausible)
                 and all(s in notice["candidates"] for s in plausible)
                 and value["point"] in plausible
                 and 0 <= float(value["confidence"]) <= 1)
        if not valid:
            raise ValueError("Invalid interpretation")
        value["plausible"] = list(dict.fromkeys(plausible))
        value["schema_valid"] = True
        evidence = value.get("evidence", "")
        value["evidence_verbatim"] = (isinstance(evidence, str) and bool(evidence)
                                      and evidence in notice["text"])
        return value
    except (KeyError, TypeError, ValueError):
        return {"id": notice["id"], "point": notice["candidates"][0],
                "plausible": notice["candidates"], "confidence": 0,
                "schema_valid": False, "evidence_verbatim": False,
                "fallback": "full_public_candidate_set"}


def write_status(path, cache, scene_ids):
    fields = ["notice_id", "information_set", "valid", "fallback_to_full",
              "chosen", "evidence_verbatim"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for nid, value in cache.items():
            valid = value["schema_valid"]
            chosen = value["plausible"] if valid else scene_ids
            chosen = sorted(set(chosen), key=scene_ids.index)
            writer.writerow({"notice_id": nid, "information_set": "llm_set",
                             "valid": valid, "fallback_to_full": not valid,
                             "chosen": "|".join(chosen),
                             "evidence_verbatim": value["evidence_verbatim"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("ARK_MODEL", MODEL))
    parser.add_argument("--base-url", default=os.getenv(
        "ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3"))
    parser.add_argument("--max-output-tokens", type=int, default=2500)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/llm")
    parser.add_argument("--limit", type=int, default=12, help="Maximum requests; no retries")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without API calls")
    args = parser.parse_args()
    if args.max_output_tokens <= 0 or not 1 <= args.limit <= 12:
        parser.error("Use positive output tokens and a request limit from 1 to 12.")
    url = urllib.parse.urlsplit(args.base_url)
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
        parser.error("The API base URL must be HTTPS and contain no credentials or query string.")
    notices = read(ROOT / "runs/R2/independent_text/notices.json")[:args.limit]
    scenes = read(ROOT / "shared/scenes.json")
    bodies = {n["id"]: request_body(n, scenes, args.model, args.max_output_tokens) for n in notices}
    if args.dry_run:
        print(f"Prepared {len(bodies)} requests for {args.model}. No requests sent or files written.")
        return
    key = os.getenv("ARK_API_KEY", "").strip()
    if not key:
        parser.error("Set ARK_API_KEY to your own API key. No author key is provided.")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Choose an empty --output directory to keep different runs separate.")
    output.mkdir(parents=True, exist_ok=True)
    # These are the sent model inputs and outputs. Authorization headers are never saved.
    save(output / "requests.json", bodies)
    responses, cache = {}, {}
    for index, notice in enumerate(notices, 1):
        payload = call(bodies[notice["id"]], args.base_url, key)
        responses[notice["id"]] = payload
        save(output / "responses.json", responses)
        if payload.get("status") in ("failed", "cancelled"):
            raise RuntimeError("Ark did not complete the request. No automatic retry was made.")
        text = "".join(c.get("text", "") for item in payload.get("output", [])
                       if item.get("type") == "message" for c in item.get("content", [])
                       if c.get("type") == "output_text")
        cache[notice["id"]] = interpret(text, notice)
        save(output / "semantic_cache.json", cache)
        write_status(output / "parser_status.csv", cache, [s["id"] for s in scenes])
        print(f"{index}/{len(notices)} {notice['id']}: schema_valid={cache[notice['id']]['schema_valid']}")
    print(f"Saved interpretations to {output}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
