"""Re-parse public notices using a caller-selected model and compatible API."""
import argparse
import csv
import json
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

from shared.notice_parser import parse, prompt_for

ROOT = Path(__file__).resolve().parent
API_PATHS = {"chat": "/chat/completions", "responses": "/responses"}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def request_body(notice, scenes, model, max_output_tokens, api_format="chat",
                 chat_token_field="max_tokens"):
    # prompt_for selects only id, text and public candidates, never gold labels.
    prompt = prompt_for(notice, scenes)
    if api_format == "chat":
        if chat_token_field not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("Unknown chat token field")
        return {"model": model, "stream": False,
                "messages": [{"role": "user", "content": prompt}],
                chat_token_field: max_output_tokens}
    if api_format == "responses":
        return {"model": model, "stream": False,
                "input": [{"role": "user", "content": [
                    {"type": "input_text", "text": prompt}]}],
                "max_output_tokens": max_output_tokens}
    raise ValueError("Unknown API format")


def response_text(payload, api_format):
    if not isinstance(payload, dict) or payload.get("error"):
        raise RuntimeError("The model service returned an error or an invalid response.")
    if api_format == "chat":
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("Expected Chat Completions choices; check --api-format.")
        message = choices[0].get("message", {})
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(c.get("text", "") for c in content
                           if c.get("type") == "text")
        return ""  # Empty output or a refusal uses the existing schema fallback.
    if api_format == "responses":
        if payload.get("status") in ("failed", "cancelled", "queued", "in_progress"):
            raise RuntimeError("The model service did not complete the request.")
        if not isinstance(payload.get("output"), list):
            raise RuntimeError("Expected Responses output; check --api-format.")
        return "".join(c.get("text", "") for item in payload["output"]
                       if item.get("type") == "message" for c in item.get("content", [])
                       if c.get("type") == "output_text")
    raise ValueError("Unknown API format")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Never forward the caller's authorization header to a redirected host.
        return None


def call(body, base_url, key, api_format="chat"):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(
        base_url.rstrip("/") + API_PATHS[api_format],
        data=json.dumps(body).encode("utf-8"),
        headers=headers, method="POST")
    try:
        opener = urllib.request.build_opener(NoRedirect())
        with opener.open(request, timeout=150) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Model API returned HTTP {exc.code}; check the endpoint, key and model access.") from None
    except (urllib.error.URLError, TimeoutError, ValueError):
        raise RuntimeError("Model API request failed. No automatic retry was made.") from None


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
    parser.add_argument("--model", default=os.getenv("LLM_MODEL"),
                        help="Model ID served by your endpoint, or LLM_MODEL")
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL"),
                        help="API base URL including its version, or LLM_BASE_URL")
    parser.add_argument("--api-format", choices=tuple(API_PATHS), default="chat",
                        help="Request/response format (default: chat)")
    parser.add_argument("--chat-token-field", choices=("max_tokens", "max_completion_tokens"),
                        default="max_tokens", help="Token-limit field for Chat Completions")
    parser.add_argument("--max-output-tokens", type=int, default=2500)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/llm")
    parser.add_argument("--limit", type=int, default=12, help="Maximum requests; no retries")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without API calls")
    args = parser.parse_args()
    if not args.model or not args.model.strip():
        parser.error("Specify --model or LLM_MODEL; there is no default model.")
    if not args.base_url or not args.base_url.strip():
        parser.error("Specify --base-url or LLM_BASE_URL; there is no default provider.")
    args.model = args.model.strip()
    args.base_url = args.base_url.strip().rstrip("/")
    if args.max_output_tokens <= 0 or not 1 <= args.limit <= 12:
        parser.error("Use positive output tokens and a request limit from 1 to 12.")
    url = urllib.parse.urlsplit(args.base_url)
    local = url.hostname in LOCAL_HOSTS
    if (not url.hostname or url.username or url.password or url.query or url.fragment
            or not (url.scheme == "https" or (url.scheme == "http" and local))):
        parser.error("Use HTTPS (or localhost HTTP), without URL credentials or a query string.")
    if any(url.path.endswith(path) for path in API_PATHS.values()):
        parser.error("Provide the API base URL without /chat/completions or /responses.")
    notices = read(ROOT / "runs/R2/independent_text/notices.json")[:args.limit]
    scenes = read(ROOT / "shared/scenes.json")
    bodies = {n["id"]: request_body(n, scenes, args.model, args.max_output_tokens,
                                   args.api_format, args.chat_token_field) for n in notices}
    if args.dry_run:
        print(f"Prepared {len(bodies)} {args.api_format} requests for {args.model}. "
              "No requests sent or files written.")
        return
    key = os.getenv("LLM_API_KEY", "").strip()
    if not key and not local:
        parser.error("Set LLM_API_KEY to your own API key. No author key is provided.")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Choose an empty --output directory to keep different runs separate.")
    output.mkdir(parents=True, exist_ok=True)
    # These are the sent model inputs and outputs. Authorization headers are never saved.
    save(output / "config.json", {"model": args.model, "base_url": args.base_url,
                                  "api_format": args.api_format,
                                  "max_output_tokens": args.max_output_tokens,
                                  "chat_token_field": args.chat_token_field if args.api_format == "chat" else None,
                                  "request_limit": args.limit})
    save(output / "requests.json", bodies)
    responses, cache = {}, {}
    for index, notice in enumerate(notices, 1):
        payload = call(bodies[notice["id"]], args.base_url, key, args.api_format)
        responses[notice["id"]] = payload
        save(output / "responses.json", responses)
        text = response_text(payload, args.api_format)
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
