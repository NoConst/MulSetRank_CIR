#!/usr/bin/env python3
"""
Generate single-intent query variants for composed image retrieval text queries.

For each composed query, identify the smallest set of non-redundant semantic
modification intents and produce one faithful text query for each intent.

The script uses DeepSeek's OpenAI-compatible chat API. It writes a detailed
JSONL progress file for resume, a main JSON mapping query text to a list of
single-intent queries, and detail/sample/summary files for auditing.

Example:
    python src/generate_single_intent_queries.py \
        --dataset fashioniq \
        --splits train val \
        --dress-types dress shirt toptee \
        --max-workers 8 \
        --output-dir outputs/fiq_single_intent_queries

    python src/generate_single_intent_queries.py \
        --dataset cirr \
        --splits train val \
        --max-workers 8 \
        --output-dir outputs/cirr_single_intent_queries
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

import httpx
from openai import OpenAI
from tqdm import tqdm


DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
PROMPT_VERSION = "semantic-aspect-slot-v3-2026-07-16"

INTENT_DIMENSIONS = {
    "color",
    "pattern_graphic_text",
    "material_texture",
    "shape_fit",
    "size_length",
    "sleeve",
    "neckline_collar",
    "coverage_exposure",
    "style_formality",
    "object_count",
    "object_identity_category",
    "add_remove_replace",
    "layout_position_relation",
    "scene_background_lighting",
    "other",
}


SYSTEM_PROMPT = """\
You are a careful expert annotator for composed image retrieval (CIR) queries.
These annotations measure semantic modification-intent counts. Consistent
semantic units and deduplication matter more than syntactic fragmentation.

Task:
Given a dataset name and one text query, return the smallest set of distinct,
non-redundant, independently verifiable visual changes. Represent every change
as one semantic slot: (object_or_region, attribute_dimension, attribute_aspect),
plus one faithful single-intent query.

Required internal procedure (do not reveal this reasoning):
1. Enumerate every meaningful visual proposition in the full input, including
   each adjective, comparative, negation, action, object, and spatial relation.
2. Assign one object_or_region, one allowed attribute_dimension, and one concise
   snake_case attribute_aspect to each. The aspect names the exact property or
   relation without including its requested value, for example overall_color,
   sleeve_length, graphic_content, distance_to_camera, facing_direction,
   support_on_hand, or position_relative_to_lake.
3. Merge candidates only when object/region, dimension, and aspect are all the
   same. Do not merge merely because two aspects share a broad dimension.
4. Audit coverage: every meaningful source proposition must be represented by a
   final slot or be explainable as a duplicate, refinement, no-change fragment,
   or an inherent detail of one add/remove/replace operation.
5. Audit atomicity: every single_intent_query must express only its declared slot.

Allowed attribute_dimension values (use exactly one of these strings):
- color
- pattern_graphic_text
- material_texture
- shape_fit
- size_length
- sleeve
- neckline_collar
- coverage_exposure
- style_formality
- object_count
- object_identity_category
- add_remove_replace
- layout_position_relation
- scene_background_lighting
- other

Atomicity rules:
- A color change and a sleeve change are two intents because they occupy two
  independently verifiable dimensions.
- Compound descriptions can contain multiple slots. For example, "smaller square
  room" has both size_length and shape_fit; "blue shirt with a character" has
  both color and pattern_graphic_text.
- One object can have multiple independent aspects within one broad dimension.
  For example, being farther from the camera and resting on a hand are two
  layout_position_relation intents with aspects distance_to_camera and
  support_on_hand. Facing right and standing in front of a lake are likewise two
  distinct relation/pose aspects. Do not merge either pair.
- Each intent's single_intent_query must express only its declared dimension.
  Never put two dimensions into one query string.
- Keep a coherent add/remove/replace operation together. Descriptive properties
  of the object being added, removed, or replaced stay inside that one operation
  rather than becoming extra color, size, or material intents.
- Do not split nouns from modifiers or phrases into smaller word fragments.

Mandatory slot-level deduplication:
- Two mentions with the same object_or_region, attribute_dimension, and
  attribute_aspect are one intent, including repetitions, synonyms, paraphrases,
  entailments, refinements, or conflicting values. Keep one canonical slot and
  the clearest supported value; a contradiction is annotation noise, not a
  second intent.
- Use the same canonical aspect name for semantic duplicates. A more general and
  a more specific mention of one aspect count once. Examples:
  "sleeves" + "short sleeves", "gray" + "lighter gray", and "graphic" +
  "larger image" each form one slot when they refer to the same desired change.
- The same dimension on different objects/regions, or different independently
  actionable aspects on one object, may form separate slots. Use stable, concise
  object_or_region and attribute_aspect names so duplicates align.
- Connectors such as "and", "also", or "while" never create intents.
- Ignore same/unchanged/already-present fragments when a real change exists. If
  the whole query only says no change, return one "other" slot.

Dataset-specific rule:
- fashioniq input normally concatenates two human captions with "and". Both
  describe the same target transformation. Align their slots first, then merge
  repeated, refined, or conflicting descriptions across the two captions.
- cirr has one caption. CIRR train and val must use exactly the same slot rules.

Query-writing rule:
- Write one short, natural, standalone single_intent_query for each final slot.
- Limited paraphrasing is allowed for deduplication; an exact substring is not
  required. Preserve direction and essential supported details. Invent nothing.
- A one-intent query need not be weakened and may remain unchanged.

Output rule:
1. Return exactly one JSON object with no markdown or explanation.
2. Put all final semantic slots in "intents". Do not emit duplicate
   (object_or_region, attribute_dimension, attribute_aspect) triples.
3. Use intent_type "single_intent" for exactly one item and "multi_intent" for
   two or more items. The item count is the final semantic intent count.

Examples:
Input dataset: fashioniq
Input query: Is gray and is grey
Output: {"intent_type":"single_intent","intents":[{"object_or_region":"garment","attribute_dimension":"color","attribute_aspect":"overall_color","single_intent_query":"is gray"}]}

Input dataset: fashioniq
Input query: Is short sleeved and has a collar and is grey with shorter sleeves
Output: {"intent_type":"multi_intent","intents":[{"object_or_region":"garment sleeves","attribute_dimension":"sleeve","attribute_aspect":"sleeve_length","single_intent_query":"has shorter sleeves"},{"object_or_region":"garment neckline","attribute_dimension":"neckline_collar","attribute_aspect":"collar_presence","single_intent_query":"has a collar"},{"object_or_region":"garment","attribute_dimension":"color","attribute_aspect":"overall_color","single_intent_query":"is grey"}]}

Input dataset: fashioniq
Input query: Has a larger graphic and has a bigger image
Output: {"intent_type":"single_intent","intents":[{"object_or_region":"garment graphic","attribute_dimension":"pattern_graphic_text","attribute_aspect":"graphic_size","single_intent_query":"has a larger graphic"}]}

Input dataset: fashioniq
Input query: Is dark blue and is blue with a different character
Output: {"intent_type":"multi_intent","intents":[{"object_or_region":"garment","attribute_dimension":"color","attribute_aspect":"overall_color","single_intent_query":"is dark blue"},{"object_or_region":"garment graphic","attribute_dimension":"pattern_graphic_text","attribute_aspect":"graphic_content","single_intent_query":"has a different character"}]}

Input dataset: fashioniq
Input query: Is solid black with no sleeves and is black with straps
Output: {"intent_type":"multi_intent","intents":[{"object_or_region":"garment","attribute_dimension":"color","attribute_aspect":"overall_color","single_intent_query":"is solid black"},{"object_or_region":"garment sleeves","attribute_dimension":"sleeve","attribute_aspect":"sleeve_presence","single_intent_query":"is sleeveless"},{"object_or_region":"garment straps","attribute_dimension":"other","attribute_aspect":"strap_presence","single_intent_query":"has straps"}]}

Input dataset: cirr
Input query: Table and chairs turn to more dark color and has a gray carpet
Output: {"intent_type":"multi_intent","intents":[{"object_or_region":"table and chairs","attribute_dimension":"color","attribute_aspect":"overall_color","single_intent_query":"table and chairs are darker"},{"object_or_region":"carpet","attribute_dimension":"add_remove_replace","attribute_aspect":"object_presence","single_intent_query":"has a gray carpet"}]}

Input dataset: cirr
Input query: Remove the small red vase
Output: {"intent_type":"single_intent","intents":[{"object_or_region":"vase","attribute_dimension":"add_remove_replace","attribute_aspect":"object_presence","single_intent_query":"remove the small red vase"}]}

Input dataset: cirr
Input query: Square smaller room, a table in the center and colorful shirts hanging from the ceiling.
Output: {"intent_type":"multi_intent","intents":[{"object_or_region":"room","attribute_dimension":"shape_fit","attribute_aspect":"room_shape","single_intent_query":"square room"},{"object_or_region":"room","attribute_dimension":"size_length","attribute_aspect":"overall_size","single_intent_query":"smaller room"},{"object_or_region":"table","attribute_dimension":"layout_position_relation","attribute_aspect":"position_in_room","single_intent_query":"table in the center"},{"object_or_region":"shirts","attribute_dimension":"color","attribute_aspect":"overall_color","single_intent_query":"colorful shirts"},{"object_or_region":"shirts","attribute_dimension":"layout_position_relation","attribute_aspect":"support_from_ceiling","single_intent_query":"shirts hanging from the ceiling"}]}

Input dataset: cirr
Input query: Make the human face the camera with less gear
Output: {"intent_type":"multi_intent","intents":[{"object_or_region":"human","attribute_dimension":"layout_position_relation","attribute_aspect":"facing_direction","single_intent_query":"human faces the camera"},{"object_or_region":"human gear","attribute_dimension":"add_remove_replace","attribute_aspect":"gear_amount","single_intent_query":"human has less gear"}]}

Input dataset: cirr
Input query: The birds are a little more distant and are on a human hand.
Output: {"intent_type":"multi_intent","intents":[{"object_or_region":"birds","attribute_dimension":"layout_position_relation","attribute_aspect":"distance_to_camera","single_intent_query":"birds are a little more distant"},{"object_or_region":"birds","attribute_dimension":"layout_position_relation","attribute_aspect":"support_on_hand","single_intent_query":"birds are on a human hand"}]}

JSON schema:
{
  "intent_type": "multi_intent" or "single_intent",
  "intents": [
    {
      "object_or_region": "...",
      "attribute_dimension": "one allowed value",
      "attribute_aspect": "concise snake_case property or relation",
      "single_intent_query": "..."
    }
  ]
}
"""


def resolve_dataset_path() -> Path:
    candidates = [
        os.environ.get("MULSETRANK_DATASETS_DIR"),
        Path(__file__).absolute().parents[2] / "datasets",
        "/workspace/CAM-CIR_backup/datasets",
        "/root/siton-data-92a7d2fc7b594215b07e48fd8818598b/CAM-CIR_backup/datasets",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.exists():
            return path.resolve()
    return Path(candidates[-1]).expanduser()


DATASET_PATH = resolve_dataset_path()
FIQ_PATH = DATASET_PATH / "fashionIQ_dataset"
CIRR_PATH = DATASET_PATH / "cirr_dataset" / "CIRR" / "cirr"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_openai_client(api_key: str, base_url: str) -> OpenAI:
    """Create a client compatible with the pinned OpenAI SDK in this env."""
    http_client = httpx.Client(timeout=60.0, trust_env=False)
    return OpenAI(api_key=api_key, base_url=base_url, http_client=http_client)


def normalize_fiq_caption_pair(captions: list[str]) -> str:
    """Match the FashionIQ caption composition used by training/validation."""
    cap0 = captions[0].strip(".?, ").capitalize()
    cap1 = captions[1].strip(".?, ")
    return f"{cap0} and {cap1}"


def load_fiq_samples(
    splits: list[str],
    dress_types: list[str],
    limit_per_group: int | None,
    limit_total: int | None,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for split in splits:
        if split not in {"train", "val"}:
            raise ValueError(f"FashionIQ split must be train or val, got: {split}")
        for dress_type in dress_types:
            cap_file = FIQ_PATH / "captions" / f"cap.{dress_type}.{split}.json"
            with open(cap_file) as f:
                triplets = json.load(f)

            group_count = 0
            for idx, triplet in enumerate(triplets):
                if limit_per_group is not None and group_count >= limit_per_group:
                    break
                samples.append(
                    {
                        "sample_id": f"fashioniq_{split}_{dress_type}_{idx}",
                        "dataset": "fashioniq",
                        "split": split,
                        "dress_type": dress_type,
                        "index": idx,
                        "candidate": triplet.get("candidate"),
                        "target": triplet.get("target"),
                        "captions": triplet["captions"],
                        "text_query": normalize_fiq_caption_pair(triplet["captions"]),
                    }
                )
                group_count += 1
                if limit_total is not None and len(samples) >= limit_total:
                    return samples
    return samples


def load_cirr_samples(
    splits: list[str],
    limit_per_group: int | None,
    limit_total: int | None,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for split in splits:
        if split not in {"train", "val", "test1"}:
            raise ValueError(f"CIRR split must be train, val, or test1, got: {split}")

        cap_file = CIRR_PATH / "captions" / f"cap.rc2.{split}.json"
        with open(cap_file) as f:
            triplets = json.load(f)

        group_count = 0
        for idx, triplet in enumerate(triplets):
            if limit_per_group is not None and group_count >= limit_per_group:
                break

            text_query = " ".join(str(triplet["caption"]).strip().split())
            if not text_query:
                continue
            samples.append(
                {
                    "sample_id": f"cirr_{split}_{idx}",
                    "dataset": "cirr",
                    "split": split,
                    "index": idx,
                    "pairid": triplet.get("pairid"),
                    "reference": triplet.get("reference"),
                    "target_hard": triplet.get("target_hard"),
                    "caption": triplet.get("caption"),
                    "img_set_id": (triplet.get("img_set") or {}).get("id"),
                    "text_query": text_query,
                }
            )
            group_count += 1
            if limit_total is not None and len(samples) >= limit_total:
                return samples
    return samples


def load_samples(
    dataset: str,
    splits: list[str],
    dress_types: list[str],
    limit_per_group: int | None,
    limit_total: int | None,
) -> list[dict[str, Any]]:
    if dataset == "fashioniq":
        return load_fiq_samples(
            splits=splits,
            dress_types=dress_types,
            limit_per_group=limit_per_group,
            limit_total=limit_total,
        )
    if dataset == "cirr":
        return load_cirr_samples(
            splits=splits,
            limit_per_group=limit_per_group,
            limit_total=limit_total,
        )
    raise ValueError(f"Unsupported dataset: {dataset}")


def make_query_id(text_query: str) -> str:
    digest = hashlib.sha1(text_query.encode("utf-8")).hexdigest()
    return f"q_{digest[:16]}"


def build_query_tasks(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tasks_by_text: dict[str, dict[str, Any]] = {}
    for sample in samples:
        text_query = sample["text_query"]
        task = tasks_by_text.setdefault(
            text_query,
            {
                "query_id": make_query_id(text_query),
                "dataset": sample["dataset"],
                "text_query": text_query,
                "sample_ids": [],
                "samples": [],
            },
        )
        task["sample_ids"].append(sample["sample_id"])
        task["samples"].append(sample)
    return sorted(tasks_by_text.values(), key=lambda item: item["query_id"])


def strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def parse_json_object(text: str) -> dict[str, Any]:
    stripped = strip_code_fence(text)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if match is None:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError(f"Model output is not a JSON object: {text!r}")
    return parsed


def normalize_item(text: Any) -> str:
    if not isinstance(text, str):
        raise ValueError(f"Query item is not a string: {text!r}")
    normalized = " ".join(text.strip().strip("\"'").split())
    if not normalized:
        raise ValueError("Query item is empty")
    return normalized


def validate_model_result(parsed: dict[str, Any]) -> dict[str, Any]:
    intent_type = str(parsed.get("intent_type", "")).strip().lower()
    if intent_type not in {"multi_intent", "single_intent"}:
        raise ValueError(f"Invalid intent_type: {parsed.get('intent_type')!r}")

    raw_intents = parsed.get("intents")
    if not isinstance(raw_intents, list) or not raw_intents:
        raise ValueError("intents must be a non-empty list")

    intent_metadata: list[dict[str, str]] = []
    seen_slots: set[tuple[str, str, str]] = set()
    for item in raw_intents:
        if not isinstance(item, dict):
            raise ValueError(f"intent item must be an object: {item!r}")
        object_or_region = normalize_item(item.get("object_or_region"))
        dimension = normalize_item(item.get("attribute_dimension")).casefold()
        if dimension not in INTENT_DIMENSIONS:
            raise ValueError(f"unsupported attribute_dimension: {dimension!r}")
        aspect = normalize_item(item.get("attribute_aspect")).casefold()
        if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", aspect):
            raise ValueError(
                "attribute_aspect must be a concise snake_case identifier: "
                f"{aspect!r}"
            )
        query = normalize_item(item.get("single_intent_query"))
        slot = (object_or_region.casefold(), dimension, aspect)
        if slot in seen_slots:
            raise ValueError(
                "duplicate semantic slot; merge repeated/refined/conflicting "
                f"mentions before returning: {slot!r}"
            )
        seen_slots.add(slot)
        intent_metadata.append(
            {
                "object_or_region": object_or_region,
                "attribute_dimension": dimension,
                "attribute_aspect": aspect,
                "single_intent_query": query,
            }
        )

    queries = [item["single_intent_query"] for item in intent_metadata]

    if intent_type == "multi_intent":
        if len(queries) < 2:
            raise ValueError("multi_intent output must contain at least two queries")
    else:
        if len(queries) != 1:
            raise ValueError("single_intent output must contain exactly one query")

    return {
        "intent_type": intent_type,
        "single_intent_queries": queries,
        "intent_metadata": intent_metadata,
    }


def call_deepseek_one(
    client: OpenAI,
    text_query: str,
    dataset: str,
    model: str,
    max_tokens: int,
    temperature: float,
    max_retries: int,
) -> tuple[dict[str, Any], str]:
    last_error: Exception | None = None
    last_raw_output = ""
    for attempt in range(max_retries):
        if attempt == 0:
            user_prompt = (
                f"Process this {dataset} text query according to the rules.\n"
                f"Input query: {text_query}"
            )
        else:
            user_prompt = (
                f"Process this {dataset} text query again. The previous answer "
                "failed validation.\n"
                f"Input query: {text_query}\n"
                f"Validation error: {last_error}\n"
                f"Previous answer: {last_raw_output or '<empty>'}\n\n"
                "Return one corrected JSON object only. Make intent_type agree "
                "with the number of non-empty, semantically deduplicated intent "
                "objects. Use one allowed dimension and one canonical snake_case "
                "aspect per unique semantic slot; do not add unsupported details."
            )
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                max_tokens=max_tokens,
                temperature=temperature,
                stream=False,
                extra_body={"thinking": {"type": "disabled"}},
            )
            finish_reason = response.choices[0].finish_reason
            if finish_reason == "length":
                raise RuntimeError(
                    "model response was truncated; increase --max-tokens"
                )
            raw_output = response.choices[0].message.content or ""
            if not raw_output.strip():
                raise RuntimeError("model returned empty JSON content")
            last_raw_output = raw_output.strip()
            parsed = parse_json_object(raw_output)
            return validate_model_result(parsed), last_raw_output
        except Exception as exc:
            last_error = exc
            if attempt == max_retries - 1:
                break
            time.sleep(2**attempt + 1)

    raise RuntimeError(str(last_error))


def process_one(
    client: OpenAI,
    task: dict[str, Any],
    model: str,
    max_tokens: int,
    temperature: float,
    max_retries: int,
) -> dict[str, Any]:
    try:
        normalized, raw_output = call_deepseek_one(
            client=client,
            text_query=task["text_query"],
            dataset=task["dataset"],
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            max_retries=max_retries,
        )
        return {
            **task,
            **normalized,
            "raw_model_output": raw_output,
            "status": "ok",
            "error": None,
            "model_name": model,
            "prompt_version": PROMPT_VERSION,
            "created_at": utc_now(),
        }
    except Exception as exc:
        return {
            **task,
            "intent_type": None,
            "single_intent_queries": [],
            "raw_model_output": "",
            "status": "error",
            "error": str(exc),
            "model_name": model,
            "prompt_version": PROMPT_VERSION,
            "created_at": utc_now(),
        }


def read_latest_progress(progress_file: Path) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    if not progress_file.exists():
        return latest
    with open(progress_file) as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            query_id = entry.get("query_id")
            if query_id:
                latest[query_id] = entry
    return latest


def sort_entry(entry: dict[str, Any]) -> tuple[str, str]:
    return (entry.get("text_query", ""), entry.get("query_id", ""))


def is_current_prompt_success(entry: dict[str, Any] | None) -> bool:
    """Return whether a progress entry is reusable for the active prompt."""
    return bool(
        entry
        and entry.get("status") == "ok"
        and entry.get("prompt_version") == PROMPT_VERSION
    )


def save_outputs(
    output_dir: Path,
    entries: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    dataset: str,
    model: str,
    base_url: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    latest_by_query = {entry["query_id"]: entry for entry in entries}
    query_id_by_text = {entry["text_query"]: entry["query_id"] for entry in entries}

    query_mapping: dict[str, list[str]] = {}
    for entry in sorted(entries, key=sort_entry):
        if not is_current_prompt_success(entry):
            continue
        queries = entry.get("single_intent_queries") or []
        if not queries:
            continue
        query_mapping[entry["text_query"]] = queries

    with open(output_dir / "single_intent_queries.json", "w") as f:
        json.dump(query_mapping, f, ensure_ascii=False, indent=2)

    detail_file = output_dir / "single_intent_details.jsonl"
    with open(detail_file, "w") as f:
        for entry in sorted(entries, key=sort_entry):
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    sample_file = output_dir / "single_intent_samples.jsonl"
    with open(sample_file, "w") as f:
        for sample in sorted(
            samples,
            key=lambda item: (
                item.get("split", ""),
                item.get("dress_type", ""),
                int(item.get("index", 0)),
            ),
        ):
            query_id = query_id_by_text.get(sample["text_query"], make_query_id(sample["text_query"]))
            entry = latest_by_query.get(query_id, {})
            row = {
                **sample,
                "query_id": query_id,
                "intent_type": entry.get("intent_type"),
                "single_intent_queries": entry.get("single_intent_queries", []),
                "intent_metadata": entry.get("intent_metadata", []),
                "status": entry.get("status", "missing"),
                "error": entry.get("error"),
                "prompt_version": entry.get("prompt_version", PROMPT_VERSION),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = build_summary(
        entries=entries,
        samples=samples,
        query_mapping=query_mapping,
        dataset=dataset,
        model=model,
        base_url=base_url,
    )
    with open(output_dir / "single_intent_summary.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def build_summary(
    entries: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    query_mapping: dict[str, list[str]],
    dataset: str,
    model: str,
    base_url: str,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "created_at": utc_now(),
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "base_url": base_url,
        "dataset": dataset,
        "splits": sorted({sample["split"] for sample in samples}),
        "total_samples": len(samples),
        "unique_queries": len(entries),
        "ok_queries": 0,
        "error_queries": 0,
        "multi_intent_queries": 0,
        "single_intent_queries": 0,
        "generated_query_keys": len(query_mapping),
        "by_group": {},
    }

    for entry in entries:
        if is_current_prompt_success(entry):
            summary["ok_queries"] += 1
            if entry.get("intent_type") == "multi_intent":
                summary["multi_intent_queries"] += 1
            elif entry.get("intent_type") == "single_intent":
                summary["single_intent_queries"] += 1
        else:
            summary["error_queries"] += 1

    for sample in samples:
        group_name = sample.get("dress_type") or "all"
        key = f"{sample['split']}/{group_name}"
        group = summary["by_group"].setdefault(
            key,
            {
                "samples": 0,
                "unique_queries": set(),
            },
        )
        group["samples"] += 1
        group["unique_queries"].add(make_query_id(sample["text_query"]))

    for group in summary["by_group"].values():
        group["unique_queries"] = len(group["unique_queries"])

    return summary


def print_sample_counts(samples: list[dict[str, Any]]) -> None:
    counts: dict[tuple[str, str], int] = {}
    for sample in samples:
        key = (sample["split"], sample.get("dress_type") or "all")
        counts[key] = counts.get(key, 0) + 1

    dataset = samples[0]["dataset"] if samples else "unknown"
    print(f"Loaded {len(samples)} {dataset} samples")
    for (split, group_name), count in sorted(counts.items()):
        print(f"  {dataset}/{split}/{group_name}: {count}")


def print_summary(summary: dict[str, Any]) -> None:
    print(
        "Summary: "
        f"{summary['ok_queries']}/{summary['unique_queries']} unique queries ok, "
        f"errors={summary['error_queries']}, "
        f"multi={summary['multi_intent_queries']}, "
        f"single={summary['single_intent_queries']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate single-intent/weak CIR text queries with DeepSeek."
    )
    parser.add_argument(
        "--dataset",
        default="fashioniq",
        choices=["fashioniq", "cirr"],
        help="Dataset to process.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        choices=["train", "val", "test1"],
        help="Splits to process. Defaults to train val for both FashionIQ and CIRR.",
    )
    parser.add_argument(
        "--dress-types",
        "--dress_types",
        dest="dress_types",
        nargs="+",
        default=["dress", "shirt", "toptee"],
        choices=["dress", "shirt", "toptee"],
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-workers", "--max_workers", dest="max_workers", type=int, default=4)
    parser.add_argument("--max-retries", "--max_retries", dest="max_retries", type=int, default=3)
    parser.add_argument("--max-tokens", "--max_tokens", dest="max_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--limit-per-group",
        type=int,
        default=None,
        help="Optional smoke-test cap per split/dress_type group.",
    )
    parser.add_argument(
        "--limit-total",
        type=int,
        default=None,
        help="Optional smoke-test cap across all loaded samples.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only load and count samples; do not call DeepSeek.",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        default=True,
        help="Retry queries whose latest progress entry is an error. Enabled by default.",
    )
    parser.add_argument(
        "--no-retry-errors",
        dest="retry_errors",
        action="store_false",
        help="Treat previous error entries as completed and do not retry them.",
    )
    parser.add_argument(
        "--error-retry-passes",
        type=int,
        default=2,
        help="Extra full passes over queries that still fail after per-query retries.",
    )
    args = parser.parse_args()

    if args.max_workers <= 0:
        raise ValueError("--max-workers must be positive")
    if args.max_retries <= 0:
        raise ValueError("--max-retries must be positive")
    if args.error_retry_passes < 0:
        raise ValueError("--error-retry-passes must be non-negative")

    splits = args.splits
    if splits is None:
        splits = ["train", "val"]

    output_dir = Path(
        args.output_dir
        or (
            "outputs/fiq_single_intent_queries"
            if args.dataset == "fashioniq"
            else "outputs/cirr_single_intent_queries"
        )
    )

    samples = load_samples(
        dataset=args.dataset,
        splits=splits,
        dress_types=args.dress_types,
        limit_per_group=args.limit_per_group,
        limit_total=args.limit_total,
    )
    print_sample_counts(samples)

    tasks = build_query_tasks(samples)
    print(f"Unique text queries: {len(tasks)}")

    if args.dry_run:
        return

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise RuntimeError(f"Please set the {args.api_key_env} environment variable")

    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "annotation_prompt.txt", "w") as f:
        f.write(f"Prompt version: {PROMPT_VERSION}\n\n")
        f.write(SYSTEM_PROMPT)
        if not SYSTEM_PROMPT.endswith("\n"):
            f.write("\n")
    progress_file = output_dir / "single_intent_progress.jsonl"

    latest_progress = read_latest_progress(progress_file)
    task_ids = {task["query_id"] for task in tasks}
    completed_ids = {
        query_id
        for query_id, entry in latest_progress.items()
        if query_id in task_ids
        and (
            is_current_prompt_success(entry)
            or (
                not args.retry_errors
                and entry.get("prompt_version") == PROMPT_VERSION
            )
        )
    }
    remaining = [task for task in tasks if task["query_id"] not in completed_ids]

    print(f"Already completed: {len(completed_ids)}")
    print(f"Remaining: {len(remaining)}")

    client = create_openai_client(api_key=api_key, base_url=args.base_url)

    retry_pass = 0
    while remaining:
        write_lock = Lock()
        ok_count = 0
        err_count = 0

        with open(progress_file, "a", buffering=1) as pf:
            with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                futures = [
                    pool.submit(
                        process_one,
                        client,
                        task,
                        args.model,
                        args.max_tokens,
                        args.temperature,
                        args.max_retries,
                    )
                    for task in remaining
                ]
                pbar = tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc=(
                        "Generating single-intent queries"
                        if retry_pass == 0
                        else f"Retrying failed queries pass {retry_pass}"
                    ),
                )
                for future in pbar:
                    entry = future.result()
                    with write_lock:
                        pf.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    if entry["status"] == "ok":
                        ok_count += 1
                    else:
                        err_count += 1
                    pbar.set_postfix(ok=ok_count, err=err_count)

        print(
            f"Processing pass {retry_pass} done: "
            f"{ok_count} ok, {err_count} errors"
        )

        if not args.retry_errors or err_count == 0 or retry_pass >= args.error_retry_passes:
            break

        retry_pass += 1
        latest_progress = read_latest_progress(progress_file)
        remaining = [
            task
            for task in tasks
            if not is_current_prompt_success(latest_progress.get(task["query_id"]))
        ]
        print(f"Retrying remaining error/missing queries: {len(remaining)}")

    latest_progress = read_latest_progress(progress_file)
    entries = []
    for task in tasks:
        entry = latest_progress.get(task["query_id"])
        if entry is None:
            entry = {
                **task,
                "intent_type": None,
                "single_intent_queries": [],
                "raw_model_output": "",
                "status": "error",
                "error": "missing generation",
                "model_name": args.model,
                "prompt_version": PROMPT_VERSION,
                "created_at": utc_now(),
            }
        entries.append(entry)

    summary = save_outputs(
        output_dir=output_dir,
        entries=entries,
        samples=samples,
        dataset=args.dataset,
        model=args.model,
        base_url=args.base_url,
    )
    print_summary(summary)
    print(f"Saved outputs to {output_dir}")


if __name__ == "__main__":
    main()
