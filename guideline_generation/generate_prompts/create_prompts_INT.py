# generate_prompts/create_prompts_INT.py

from tqdm import tqdm
import argparse
import json
import os
from pathlib import Path
from prompts import PROMPT_INT  # uses existing PROMPT_INT template

SCRIPT_DIR = Path(__file__).resolve().parent

# Mode -> (input variant folder under annotation_guidelines, output folder name under prompts)
MODE_TO_VARIANT = {  
    # Mapping CLI modes to (source guidelines folder, destination prompts folder)
    "PNINT": ("guidelinePN", "PN-INT"),  # Use PN guidelines as input → write INT prompts under PN-INT
    "PSINT": ("guidelinePS", "PS-INT"),  # Use PS guidelines as input → write INT prompts under PS-INT
}

def _to_legacy_payload(event_type: str, raw: dict) -> dict:  # Normalize various JSON shapes into the legacy INT payload
    """
    Produce the legacy INT payload shape expected by your old prompt files:

        {
          "<EventType>": { "description": [...] },
          "attributes": { ... }
        }

    Accepts either PN/PS shape:
      - Legacy:
          { "<EventType>": {"description":[...]}, "attributes": {...} }
      - Nested:
          { "<EventType>": {"description":[...], "attributes": {...}} }
    """
    # Prefer the named event; fall back to the first object if needed
    inner = raw.get(event_type) or next(iter(raw.values()), {})  # If event_type key missing, take the first dict entry

    # Description can be in "description" (list) or "Event Definition" (list/str)
    desc = inner.get("description")  # Try canonical 'description'
    if desc is None:  # If not present, try alternate key used by some generations
        desc = inner.get("Event Definition", [])
    if isinstance(desc, str):  # Normalize to list for consistency downstream
        desc = [desc]

    # Attributes can be at top-level (legacy) or nested under the event
    attrs = raw.get("attributes")  # Legacy location for attributes
    if attrs is None:  # If not found, look under the event-specific dict
        attrs = inner.get("attributes", {})

    # Ensure 'mention' exists (canonical text), then keep everything else in order
    out_attrs = {"mention": "The text span that triggers the event."}  # Always seed 'mention' with canonical description
    for k, v in (attrs or {}).items():  # Copy all provided attributes except a duplicated 'mention'
        if str(k).lower() == "mention":  # Avoid overriding the canonical 'mention'
            continue
        out_attrs[k] = v  # Preserve remaining attributes as-is

    return {
        event_type: {"description": desc},  # Event-level description list
        "attributes": out_attrs             # Unified attributes map (with guaranteed 'mention')
    }

def _create_advanced_prompt(event_type: str, legacy_payload: dict) -> str:  # Fill the INT prompt template with event + payload
    """
    Fill PROMPT_INT with:
      - [###Event_Type###]         -> e.g., ArrestJail(JusticeEvent)
      - [###Detailed_Guidelines###]-> legacy JSON payload (pretty-printed)
    """
    block = json.dumps(legacy_payload, indent=4, ensure_ascii=False)  # Pretty JSON block embedded into the prompt
    return (
        PROMPT_INT
        .replace("[###Event_Type###]", event_type)               # Substitute the placeholder with the event type
        .replace("[###Detailed_Guidelines###]", block)           # Substitute the placeholder with the JSON payload
    )

def _build_for_variant(dataset_name: str, input_variant: str, output_variant: str) -> int:  # Convert guideline JSONs → INT prompts
    """
    Reads:   Dataset/annotation_guidelines/<dataset>/<input_variant>/*.json
    Writes:  Dataset/prompts/<dataset>/<output_variant>/adv_<EventType>.txt
    Returns number of prompts written.
    """
    input_dir = SCRIPT_DIR.parent / "Dataset" / "annotation_guidelines" / dataset_name / input_variant  # Source folder of guideline JSONs
    if not input_dir.exists():  # Guard: if the source folder is missing, warn and skip
        print(f"[WARN] Input dir missing: {input_dir} (skipping {output_variant})")
        return 0

    output_dir = SCRIPT_DIR.parent / "Dataset" / "prompts" / dataset_name / output_variant  # Destination folder for INT prompts
    output_dir.mkdir(parents=True, exist_ok=True)  # Ensure destination directories exist

    json_files = sorted([f for f in os.listdir(input_dir) if f.endswith(".json")])  # List guideline JSON files (one per event)
    if not json_files:  # Guard: nothing to process
        print(f"[WARN] No JSON files in {input_dir} (skipping {output_variant})")
        return 0

    written = 0  # Counter for how many prompts are generated
    for json_file in tqdm(json_files, desc=f"Building {output_variant} prompts"):  # Iterate files with progress bar
        event_type = json_file[:-5]  # drop ".json"  # Derive event type from file name
        with open(input_dir / json_file, "r", encoding="utf-8") as infile:  # Open the guideline JSON
            raw = json.load(infile)  # Parse JSON to dict

        legacy_payload = _to_legacy_payload(event_type, raw)  # Normalize to legacy payload structure
        adv_prompt = _create_advanced_prompt(event_type, legacy_payload)  # Fill the INT prompt template

        out_path = output_dir / f"adv_{event_type}.txt"  # Output file path (per-event)
        with open(out_path, "w", encoding="utf-8") as outfile:  # Write the final prompt text
            outfile.write(adv_prompt)

        written += 1  # Increment successful writes

    print(f"[INFO] Wrote {written} prompts to {output_dir}")  
    return written  # Return count for caller

def main():
    parser = argparse.ArgumentParser() 
    parser.add_argument("-d", "--dataset_name", required=True, help="e.g., ace05-en")
    parser.add_argument(  # Which INT mode(s) to produce
        "-m", "--mode",
        choices=["PNINT", "PSINT", "ALL"],
        required=True,
        help="PNINT uses guidelinePN → PN-INT; PSINT uses guidelinePS → PS-INT; ALL runs both."
    )
    args = parser.parse_args()

    total = 0  # Track total prompts written across selected modes
    if args.mode == "ALL":  # If ALL, process both PNINT and PSINT
        for mode, (src, dst) in MODE_TO_VARIANT.items():  # Iterate mapping entries
            print(f"[{mode}] reading from annotation_guidelines/{args.dataset_name}/{src} → prompts/{args.dataset_name}/{dst}")  # Info banner
            total += _build_for_variant(args.dataset_name, src, dst)  # Build and accumulate counts
    else:  # Single mode selected
        src, dst = MODE_TO_VARIANT[args.mode]  # Resolve (source, destination) folders for the chosen mode
        print(f"[{args.mode}] reading from annotation_guidelines/{args.dataset_name}/{src} → prompts/{args.dataset_name}/{dst}")  # Info banner
        total += _build_for_variant(args.dataset_name, src, dst)  # Build and accumulate counts

    if total == 0:  # If nothing was generated, provide guidance
        print("[WARN] No INT prompts generated. Verify PN/PS guideline JSONs exist and paths are correct.")

if __name__ == "__main__":  
    main()
