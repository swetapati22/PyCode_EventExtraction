#!/usr/bin/env python3  # shebang so the script can be run directly on Unix-like systems
"""
Consolidate per-event guideline JSONs into a single JSON per variant folder.

Two ways to use:
1) Dataset scope (walk all variants under a dataset):
   python post_processing/consolidate_guidelines.py -d ace05-en

2) Single-variant scope (only one folder):
   python post_processing/consolidate_guidelines.py -v Dataset/annotation_guidelines/ace05-en/guidelinePS-INT

Writes "all_event_annotations_<variant>.json" into each processed variant folder.
Handles both shapes produced by your scripts:
- Base (P/PN/PS): { "<EventType>": {"description": ...}, "attributes": {...} }
- INT (PN-INT/PS-INT): { "<EventType>": {"description": ..., "attributes": {...}} }
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Any

SCRIPT_DIR = Path(__file__).resolve().parent  # absolute folder of this script
ANN_ROOT = SCRIPT_DIR.parent / "Dataset" / "annotation_guidelines"  # root where variant folders live
SCHEMA_PATH_DEFAULT = SCRIPT_DIR.parent / "pre_processing" / "full_schema.json"  # default schema path

# Default variant names you use (auto-detection also supported)
KNOWN_VARIANTS = {
    "guidelineP",        # base: positives only
    "guidelinePN",       # base: positives + random negatives
    "guidelinePS",       # base: positives + sibling negatives
    "guidelinePN-INT",   # INT: refined from PN
    "guidelinePS-INT",   # INT: refined from PS
}

def _normalize_payload(event_type: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a single per-event JSON into {description, attributes} for the consolidated file."""
    # Prefer already-nested (INT) layout if present under the event name
    if isinstance(data.get(event_type), dict) and "attributes" in data[event_type]:
        desc = data[event_type].get("description", "")  # extract description from nested INT layout
        attrs = data[event_type].get("attributes", {}) or {}  # extract attributes dict; default empty
        return {"description": desc, "attributes": attrs}  # return normalized (nested) format

    # Otherwise treat as base layout where attributes are top-level next to <EventType>
    desc = ""  # default description if missing
    attrs = data.get("attributes", {}) or {}  # base layout keeps attributes at top-level key
    if isinstance(data.get(event_type), dict):  # ensure event block exists in base layout
        desc = data[event_type].get("description", "")  # pull description from base block
    return {"description": desc, "attributes": attrs}  # return normalized object

# ------------------------------
# Schema alignment helpers (optional)
# ------------------------------
def _load_full_schema(schema_path: Path) -> Dict[str, list]:
    """Load full_schema.json (event label -> list of canonical argument names)."""
    with open(schema_path, "r", encoding="utf-8") as f:  # open the schema file with UTF-8 encoding
        return json.load(f)  # parse and return as a Python dict

def _norm_key(s: str) -> str:
    """Normalization for matching keys: lowercase and remove non-alphanumerics."""
    return "".join(ch for ch in s.lower() if ch.isalnum())  # normalize like "Org"/"ORG" → "org", "place-name" → "placename"

def _align_attrs_to_schema(event_type: str, payload: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Re-key payload['attributes'] so that keys match the dataset's canonical names
    from full_schema.json for this event_type. Matching is case/format insensitive.
    """
    if event_type not in schema:
        return payload  # bail out if this event is not defined in schema

    attrs = dict(payload.get("attributes") or {})  # copy attributes (or empty) to avoid mutating input
    if not attrs:
        return payload  # nothing to align if there are no attributes

    # Build canonical map from normalized -> canonical arg name (from schema)
    schema_roles = list(schema.get(event_type) or [])  # list of canonical argument names per event
    canon_map = { _norm_key(r): r for r in schema_roles }  # map normalized name to canonical name

    # Always keep 'mention' as 'mention' if present (preserve value)
    out_attrs: Dict[str, Any] = {}  # new attributes dict we are building
    if "mention" in attrs:
        out_attrs["mention"] = attrs["mention"]  # carry mention unchanged to the front

    # For every attr key in guidelines, map to canonical if possible
    for k, v in attrs.items():
        if k == "mention":
            continue  # we've already handled mention
        nk = _norm_key(k)  # normalize guideline key
        if nk in canon_map:
            canon = canon_map[nk]  # find canonical key from schema via normalized match
            out_attrs[canon] = v  # store under canonical key
        else:
            # keep unmatched under its original key (non-blocking)
            out_attrs.setdefault(k, v)  # preserve unknown/unmapped keys as-is

    payload["attributes"] = out_attrs  # replace attributes with aligned version
    return payload  # return the updated payload

# ------------------------------
# Core consolidation
# ------------------------------
def _consolidate_variant_dir(variant_dir: Path, outfile: str | None = None,
                             align_to_schema: bool = True,
                             schema: Dict[str, Any] | None = None) -> int:
    """Read all per-event *.json files in a variant folder, normalize them, and write one merged JSON."""
    if not variant_dir.exists() or not variant_dir.is_dir():
        print(f"[WARN] Variant directory not found: {variant_dir}")  # warn if the folder is missing
        return 0  # nothing to do

    variant_name = variant_dir.name  # folder name becomes the <variant> token
    # Use the unified filename everywhere
    auto_outfile = f"all_event_annotations_{variant_name}.json"  # default output filename pattern
    outfile_name = outfile or auto_outfile  # allow caller to override output name
    out_path = variant_dir / outfile_name  # full path of consolidated JSON to write

    consolidated: Dict[str, Any] = {}  # accumulator mapping EventType → normalized payload

    # Exclude the consolidated file itself
    files = sorted([p for p in variant_dir.glob("*.json") if p.name != outfile_name])  # take only per-event JSONs
    if not files:
        print(f"[INFO] No per-event JSONs in {variant_dir} — skipping.")  # informational log when empty
        return 0  # no files consolidated

    for fp in files:
        try:
            event_type = fp.stem  # filename (without suffix) used as event key
            with open(fp, "r", encoding="utf-8") as f:  # open the per-event guideline JSON
                data = json.load(f)  # parse JSON
            payload = _normalize_payload(event_type, data)  # coerce into unified {description, attributes}
            if align_to_schema and schema is not None:  # optionally re-key attributes to match canonical schema
                payload = _align_attrs_to_schema(event_type, payload, schema)
            consolidated[event_type] = payload  # stash normalized (and possibly aligned) payload
        except Exception as e:
            print(f"[WARN] Failed to read/normalize {fp}: {e}")  # keep going even if one file fails

    with open(out_path, "w", encoding="utf-8") as f:  # open destination for the consolidated JSON
        json.dump(consolidated, f, indent=2, ensure_ascii=False)  # pretty-print merged dictionary

    print(f"[OK] Wrote {len(consolidated)} events → {out_path}")  # summary for this variant
    return len(consolidated)  # return number of events consolidated

def _consolidate_dataset(dataset_name: str, outfile: str | None = None,
                         align_to_schema: bool = True,
                         schema: Dict[str, Any] | None = None) -> int:
    """
    Walk all variant folders for a dataset and consolidate each one that contains JSONs.
    """
    dataset_dir = ANN_ROOT / dataset_name  # path like Dataset/annotation_guidelines/<dataset>
    if not dataset_dir.exists():
        print(f"[ERROR] Dataset annotation folder not found: {dataset_dir}")  # dataset directory missing
        return 0  # nothing done

    subdirs = []  # list to collect variant subdirectories to process
    for d in sorted([p for p in dataset_dir.iterdir() if p.is_dir()]):  # enumerate subfolders
        if d.name in KNOWN_VARIANTS:
            subdirs.append(d)  # include known variants up-front
        else:
            if any(p.suffix == ".json" for p in d.glob("*.json")):  # include any folder that contains JSONs
                subdirs.append(d)  # treat as a variant folder even if not in KNOWN_VARIANTS

    if not subdirs:
        print(f"[INFO] No variant folders with JSONs under {dataset_dir}")  # nothing to consolidate
        return 0  # early exit

    done = 0  # counter for how many variant folders we successfully consolidated
    for vd in subdirs:
        per_variant_outfile = outfile or f"all_event_annotations_{vd.name}.json"  # build output name per variant
        count = _consolidate_variant_dir(
            vd,
            outfile=per_variant_outfile,  # pass down the computed filename
            align_to_schema=align_to_schema,  # pass through alignment preference
            schema=schema,  # pass loaded schema if any
        )
        if count > 0:
            done += 1  # increment when at least one event was written for that variant
    print(f"[SUMMARY] Consolidated {done} variant folder(s) under {dataset_dir}")  # dataset-level summary
    return done  # return how many variant folders were consolidated

def main():
    """Parse CLI args and run either dataset-wide or single-variant consolidation."""
    ap = argparse.ArgumentParser(description="Consolidate per-event guideline JSONs into a single JSON per variant.")
    scope = ap.add_mutually_exclusive_group(required=True)  # enforce exactly one of -d or -v
    scope.add_argument("-d", "--dataset_name", help="Dataset name under Dataset/annotation_guidelines/")  # dataset-scope flag
    scope.add_argument("-v", "--variant_dir", help="Path to a single variant folder (e.g., Dataset/annotation_guidelines/ace05-en/guidelinePS-INT)")  # variant-only flag
    ap.add_argument("-o", "--outfile", default=None, help="Optional fixed output filename (otherwise auto-named per variant).")  # allow custom outfile name
    # Align ON by default; allow opt-out
    align_group = ap.add_mutually_exclusive_group()  # make --align_to_schema and --no_align_to_schema mutually exclusive
    align_group.add_argument("--align_to_schema", dest="align_to_schema", action="store_true",
                             help="Align guideline attribute keys to canonical names in pre_processing/full_schema.json (default: True).")  # enable alignment
    align_group.add_argument("--no_align_to_schema", dest="align_to_schema", action="store_false",
                             help="Disable schema alignment (use guideline keys as-is).")  # disable alignment
    ap.set_defaults(align_to_schema=True)  # default behavior: alignment enabled
    ap.add_argument("--schema_path", default=str(SCHEMA_PATH_DEFAULT),
                    help="Optional path to full_schema.json (default: pre_processing/full_schema.json).")  # override path to schema
    args = ap.parse_args()  # parse all CLI arguments

    schema = None  # placeholder for loaded schema
    if args.align_to_schema:
        schema = _load_full_schema(Path(args.schema_path))  # load schema only if alignment is enabled

    if args.variant_dir:
        _consolidate_variant_dir(
            Path(args.variant_dir),  # convert to Path and run on the given variant folder
            outfile=args.outfile,  # pass any outfile override
            align_to_schema=args.align_to_schema,  # pass alignment flag
            schema=schema,  # pass loaded schema (or None)
        )
    else:
        _consolidate_dataset(
            args.dataset_name,  # dataset scope: consolidate every variant subfolder
            outfile=args.outfile,  # pass any outfile override
            align_to_schema=args.align_to_schema,  # pass alignment flag
            schema=schema,  # pass loaded schema (or None)
        )

if __name__ == "__main__":
    main()