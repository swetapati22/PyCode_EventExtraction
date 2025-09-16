# ---------------------------------------------------------------------------
# generate_prompts/create_prompts.py
# ---------------------------------------------------------------------------
# Purpose:
#   Build *prompt files* used to synthesize annotation guidelines for each
#   event type. Supports three variants:
#     - P  : positives only
#     - PN : positives + randomly sampled negative event examples
#     - PS : positives + "sibling" negatives (share the same parent class)
#   You can run one variant or ALL (P, then PN, then PS).
#
# Inputs (produced by Step 1 pre_processing/create_guideline_gen_dataset.py):
#   guideline_generation/Dataset/pre_req_data/<dataset>/<EventType>.json
#   guideline_generation/pre_processing/full_schema.json
#
# Outputs:
#   guideline_generation/Dataset/prompts/<dataset>/<mode>/prompt_<EventType>.txt
#
# Notes:
#   - Uses prompt templates imported from prompts.py (PROMPT_P, PROMPT_PN, PROMPT_PS,
#     positive_footer, negative_footer, etc.)
#   - Top-N positive examples per event type are included; for negatives we take
#     one example per sampled negative event type.
# ---------------------------------------------------------------------------

from tqdm import tqdm                      
import argparse                            
import json                                
import re                                  
import os                                  
import random                              
from pathlib import Path                   
from collections import OrderedDict        
from prompts import *                      # import prompt templates and footers (PROMPT_P, PROMPT_PN, PROMPT_PS, etc.)

SCRIPT_DIR = Path(__file__).resolve().parent  # absolute path to this script's directory

# ---------------------------
# CLI: define arguments
# ---------------------------
parser = argparse.ArgumentParser()
parser.add_argument(
    "-n", "--top_n", type=int, default=5,
    help="Top-N positive examples per event"             # how many positive demos to include per event type
)
parser.add_argument(
    "-d", "--dataset_name", help="Dataset Name", default="richere-en"  # dataset folder name (under Dataset/pre_req_data/)
)
# Historical single-mode parser kept commented for reference:
# parser.add_argument(
#     "-m", "--mode", choices=["P", "PN", "PS"], default="P",
#     help="Prompt mode: P (positives), PN (positives + random negatives), PS (positives + random sibling negatives)"
# )

# Expanded mode choices to also allow "ALL" (runs P, then PN, then PS)
parser.add_argument(
    "-m", "--mode", choices=["P", "PN", "PS", "ALL"], default="P",
    help="Prompt mode: P (positives), PN (positives + random negatives), PS (positives + siblings), or ALL"
)
parser.add_argument(
    "--neg_top_n", type=int, default=5,
    help="Number of negative event types to sample (PN/PS only). One example (first) is taken per sampled event type."
)
parser.add_argument(
    "--seed", type=int, default=42,
    help="Random seed for reproducible negative sampling (PN/PS)"
)

# If PROMPT_PS isn't defined in prompts.py, gracefully fall back to PROMPT_PN
#   - Some setups might not provide a dedicated PS template; use PN as a fallback.
PROMPT_PS_TEMPLATE = "PROMPT_PS" in globals() and PROMPT_PS or PROMPT_PN


def _parent_of(event_type: str) -> str:
    """
    Extract the parent/super class from an event label like `Die(LifeEvent)`.
    Returns 'LifeEvent' in that case. If no parentheses found, returns ''.
    """
    # Defensive parse: expect a trailing ')' and an opening '('
    if "(" in event_type and event_type.endswith(")"):
        # slice between '(' and the final ')'
        return event_type[event_type.find("(") + 1 : -1]
    return ""  # empty when the shape isn't `Child(Parent)`


def _format_role_spans(role2spans: OrderedDict) -> str:
    """
    Print role -> list of spans using single quotes, even for singletons.
    Example output line:
      For argument 'place' extracted spans ['Boston', 'NYC']
    """
    lines = []
    for role, spans in role2spans.items():
        # render as Python-like list literal with single-quoted strings
        spans_str = "[" + ", ".join(f"'{s}'" for s in spans) + "]"
        lines.append(f"For argument '{role}' extracted spans {spans_str}")
    return "\n".join(lines)


def _group_arguments(arguments):
    """
    From a list of {role, text}, group texts by role preserving insertion order.
    - arguments: list of objects with keys 'role' and 'text'
    - Returns: OrderedDict(role -> [span, ...])
    """
    role2spans = OrderedDict()
    for a in arguments or []:
        role = a.get("role")
        span = a.get("text")
        if role is None or span is None:
            continue  # skip malformed items
        role2spans.setdefault(role, [])
        # Some datasets store 'text' as a list; normalize to list of strings.
        if isinstance(span, list):
            role2spans[role].extend([s for s in span if s is not None])
        else:
            role2spans[role].append(span)
    return role2spans


def create_prompt_P(event_type, roles, positive_examples):
    """
    Build the 'P' variant prompt (positives only) for a single event type.
    - event_type: "Die(LifeEvent)" style label
    - roles: list of argument role names including 'mention'
    - positive_examples: list of example dicts (each with text, trigger, arguments)
    """
    # Build schema block describing the event and its arguments
    schema_information_desc = (
        "Event Schema:\n"
        f"{event_type.replace('(', ' which is a child event type of super class ').replace(')', '')}\n"
        "Arguments:\n"
    )
    # Enumerate arguments except 'mention' (which is always the trigger)
    arg_counter = 1
    for key in roles:
        if key == "mention":
            continue
        schema_information_desc += f"Argument {arg_counter} -> {key}\n"
        arg_counter += 1

    # Build the demonstration examples (positives)
    demos = positive_footer
    for idx, ex in enumerate(positive_examples, start=1):
        text = (ex.get("text") or "").strip()                       # raw sentence/document text
        trig = ((ex.get("trigger") or {}).get("text") or "").strip()# trigger span text
        arguments = ex.get("arguments", [])                         # list of {role, text}

        # Example header + fields
        demos += f"Example {idx}\n"
        demos += f"#### Event Type ####\n{event_type}\n"
        demos += f"### Input Text ###\n{text}\n"
        demos += f"### Event Trigger ###\n{trig}\n"
        demos += "### Event Arguments ###\n"

        # Group and render role→spans
        role2spans = _group_arguments(arguments)
        demos += _format_role_spans(role2spans) + "\n\n"

    # Combine the template header with schema and examples
    prompt = PROMPT_P.replace(
        "[###Event_Type###]",
        event_type.replace("(", " which is a child event type of super class ").replace(")", "")
    )
    prompt += schema_information_desc.strip() + "\n\n" + demos.strip()
    return prompt


def create_prompt_PN_or_PS(event_type, roles, positive_examples, negative_examples, is_ps=False):
    """
    Build the 'PN' or 'PS' variant prompt (positives + negatives).
    - is_ps=False → PN (random negatives)
    - is_ps=True  → PS (sibling negatives)
    """
    # Choose the correct template (PS has its own, otherwise reuse PN)
    template = PROMPT_PS_TEMPLATE if is_ps else PROMPT_PN

    # Build schema block (same as in P)
    schema_information_desc = (
        "Event Schema:\n"
        f"{event_type.replace('(', ' which is a child event type of super class ').replace(')', '')}\n"
        "Arguments:\n"
    )
    arg_counter = 1
    for key in roles:
        if key == "mention":
            continue
        schema_information_desc += f"Argument {arg_counter} -> {key}\n"
        arg_counter += 1

    # Positive examples block
    demos = positive_footer
    for idx, ex in enumerate(positive_examples, start=1):
        text = (ex.get("text") or "").strip()
        trig = ((ex.get("trigger") or {}).get("text") or "").strip()
        arguments = ex.get("arguments", [])
        demos += f"Example {idx}\n"
        demos += f"#### Event Type ####\n{event_type}\n"
        demos += f"### Input Text ###\n{text}\n"
        demos += f"### Event Trigger ###\n{trig}\n"
        demos += "### Event Arguments ###\n"

        role2spans = _group_arguments(arguments)
        demos += _format_role_spans(role2spans) + "\n\n"

    # Negative examples block (each neg example includes a *_event_type key)
    demos += negative_footer
    base_idx = len(positive_examples) + 1
    for j, ex in enumerate(negative_examples, start=base_idx):
        neg_et = ex.get("_event_type", "UnknownEventType")         # annotate which event type this negative comes from
        text = (ex.get("text") or "").strip()
        trig = ((ex.get("trigger") or {}).get("text") or "").strip()
        arguments = ex.get("arguments", [])
        demos += f"Example {j}\n"
        demos += f"#### Event Type ####\n{neg_et}\n"
        demos += f"### Input Text ###\n{text}\n"
        demos += f"### Event Trigger ###\n{trig}\n"
        demos += "### Event Arguments ###\n"

        role2spans = _group_arguments(arguments)
        demos += _format_role_spans(role2spans) + "\n\n"

    # Combine header template with schema + demos (pos + neg)
    prompt = template.replace(
        "[###Event_Type###]",
        event_type.replace("(", " which is a child event type of super class ").replace(")", "")
    )
    prompt += schema_information_desc.strip() + "\n\n" + demos.strip()
    return prompt


def _pick_negatives_any(event_files_map: dict, exclude_event_type: str, k: int):
    """
    PN: randomly sample k other event types, take the 1st example from each.
    - event_files_map: {EventType -> Path}
    - exclude_event_type: the current target event type (do not sample itself)
    - k: number of negative event types to sample
    Returns: list of example dicts; each has an added '_event_type' field.
    """
    pool = [et for et in event_files_map.keys() if et != exclude_event_type]
    if not pool:
        return []
    sample = random.sample(pool, min(k, len(pool)))  # choose k unique event types

    negatives = []
    for et in sample:
        try:
            with open(event_files_map[et], "r", encoding="utf-8") as f:
                arr = json.load(f)
            if not arr:
                continue
            ex = arr[0].copy()      # take first example of that event type
            ex["_event_type"] = et  # annotate its true type for clarity in the prompt
            negatives.append(ex)
        except Exception:
            # If anything goes wrong reading/parsing that file, skip it silently.
            continue
    return negatives


def _pick_negatives_siblings(event_files_map: dict, current_event_type: str, k: int):
    """
    PS: randomly sample k siblings (same parent), take the 1st example from each.
    - current_event_type: target event (we look for events with the same parent)
    """
    parent = _parent_of(current_event_type)  # e.g., parent of Die(LifeEvent) is LifeEvent
    siblings = [
        et for et in event_files_map.keys()
        if et != current_event_type and _parent_of(et) == parent
    ]
    if not siblings:
        return []
    sample = random.sample(siblings, min(k, len(siblings)))  # choose among siblings

    negatives = []
    for et in sample:
        try:
            with open(event_files_map[et], "r", encoding="utf-8") as f:
                arr = json.load(f)
            if not arr:
                continue
            ex = arr[0].copy()      # take first example as representative
            ex["_event_type"] = et  # annotate with its event type
            negatives.append(ex)
        except Exception:
            continue
    return negatives

# 2) factor the per-mode build into a helper
def _build_prompts_for_mode(mode, event_types, full_schema, event_files, top_n, neg_top_n, dataset_name):
    """
    Build prompts for a *single* mode (P / PN / PS) across all provided event types.
    - mode: "P", "PN", or "PS"
    - event_types: iterable of event labels to build prompts for
    - full_schema: dict of EventType -> [roles...]
    - event_files: dict of EventType -> Path to pre_req examples JSON
    - top_n / neg_top_n: sampling controls (positives / negatives)
    - dataset_name: used for constructing output directory
    """
    # Where to write: guideline_generation/Dataset/prompts/<dataset>/<mode>/
    out_dir = SCRIPT_DIR.parent / "Dataset" / "prompts" / dataset_name / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    # Iterate each event type and create its prompt
    for event_type in event_types:
        roles = full_schema.get(event_type, [])  # list of roles (including 'mention')

        # Load positive pool for this event_type from pre_req_data
        with open(event_files[event_type], "r", encoding="utf-8") as f:
            examples_all = json.load(f)
        positives = examples_all[:min(top_n, len(examples_all))]  # cap by available

        # Choose builder by mode
        if mode == "P":
            prompt_text = create_prompt_P(event_type, roles, positives)

        elif mode == "PN":
            negatives = _pick_negatives_any(event_files, exclude_event_type=event_type, k=neg_top_n)
            prompt_text = create_prompt_PN_or_PS(event_type, roles, positives, negatives, is_ps=False)

        elif mode == "PS":
            negatives = _pick_negatives_siblings(event_files, current_event_type=event_type, k=neg_top_n)
            prompt_text = create_prompt_PN_or_PS(event_type, roles, positives, negatives, is_ps=True)

        else:
            # Defensive: mode should already be validated by argparse choices
            raise ValueError(f"Unknown mode: {mode}")

        # Write one prompt file per event type
        out_path = out_dir / f"prompt_{event_type}.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(prompt_text)
        print(f"[INFO] wrote: {out_path}")


if __name__ == "__main__":
    # Parse CLI arguments
    args = parser.parse_args()
    dataset_name = args.dataset_name
    top_n = args.top_n
    mode = args.mode
    neg_top_n = args.neg_top_n

    # Set RNG seed so PN/PS negative sampling is reproducible across runs
    random.seed(args.seed)

    # Compute commonly used paths relative to repo layout
    PREPROC_DIR = SCRIPT_DIR.parent / "pre_processing"                     # where full_schema.json lives
    PRE_REQ_DIR = SCRIPT_DIR.parent / "Dataset" / "pre_req_data" / dataset_name  # per-event examples from Step 1
    SCHEMA_PATH = PREPROC_DIR / "full_schema.json"                         # schema: EventType -> [roles]

    # Load schema (event -> list of roles)
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        full_schema = json.load(f)

    # Collect available event files from pre_req_data (skip meta/ontology)
    # p.stem is the filename without extension; we skip 'ontology' and 'meta_data' dumps
    event_files = {
        p.stem: p
        for p in PRE_REQ_DIR.glob("*.json")
        if p.stem not in {"ontology", "meta_data"}
    }

    # Only generate prompts for event types present in both schema and pre_req_data
    event_types = sorted(set(full_schema.keys()) & set(event_files.keys()))

    if mode == "ALL":
        # Run P, PN, PS sequentially.
        # Re-seed between PN and PS so their negative samples differ but stay deterministic.
        print("\n[INFO] Generating mode: P")
        _build_prompts_for_mode("P", event_types, full_schema, event_files, top_n, neg_top_n, dataset_name)

        print("\n[INFO] Generating mode: PN")
        random.seed(args.seed + 1)  # shift seed to vary negatives
        _build_prompts_for_mode("PN", event_types, full_schema, event_files, top_n, neg_top_n, dataset_name)

        print("\n[INFO] Generating mode: PS")
        random.seed(args.seed + 2)  # shift seed again for different negatives
        _build_prompts_for_mode("PS", event_types, full_schema, event_files, top_n, neg_top_n, dataset_name)

    else:
        # Single-mode generation (P or PN or PS)
        print(f"\n[INFO] Generating mode: {mode}")
        _build_prompts_for_mode(mode, event_types, full_schema, event_files, top_n, neg_top_n, dataset_name)