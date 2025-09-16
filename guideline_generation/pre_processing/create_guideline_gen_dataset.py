from tqdm import tqdm
import argparse
from pathlib import Path
import sys
import json
import os
import re

SCRIPT_DIR = Path(__file__).resolve().parent

from utils import *

# -------------- CLI ARGUMENTS --------------
# Build the CLI interface so you can pass dataset root and dataset name
parser = argparse.ArgumentParser()
parser.add_argument("-i", "--dataset_directory", help="Dataset Directory", default="./../../TextEE/processed_data")
parser.add_argument("-d", "--dataset_name", help="Dataset Name", default="richere-en")

# -------------- HELPERS --------------
def extract_parents(event_name):
    # Given a normalized label like 'Die(LifeEvent)', extract 'LifeEvent'
    # This assumes the input has parentheses; callers should validate if needed.
    parent_name = event_name[event_name.index("(")+1: event_name.index(")")]
    return parent_name

# Provide defaultdict and tqdm locally (even though already imported above)
from collections import defaultdict
import json
from tqdm import tqdm

def create_event_meta_data(dataset, dataset_name, mapper_path=SCRIPT_DIR / "mapper.json",max_examples_per_label=5):
    # Load the dataset-specific ontology map (e.g., maps 'Life:Die' -> 'Die(LifeEvent)')
    mapper   = json.load(open(mapper_path))               # your ontology map
    # meta accumulates per-normalized-event stats:
    #  - examples: list of raw event objects from the dataset (we'll enrich later)
    #  - parent_name: the parent class (e.g. 'LifeEvent')
    #  - arg_list: set of unique argument roles observed across examples
    meta     = defaultdict(lambda:                         # per-event label
                 {"examples": [], "parent_name": None, "arg_list": set()})
    # ontology collects parent -> set(child event labels) so we can see hierarchy
    ontology = defaultdict(set)                            # parent ➜ {child …}

    # Iterate over every sentence/instance in the dataset
    for sent in tqdm(dataset, total=len(dataset)):
        # For each annotated event mention in the sentence
        for ev in sent["event_mentions"]:
            # Raw dataset label, e.g. 'Life:Die'
            et           = ev["event_type"]                # e.g.  Life:Die
            # --- Debug BLOCK ---
            # Validate that mapper provides a normalized shape 'Child(Parent)'
            # If not, warn and skip this event to avoid ValueError later.
            mapped = mapper[dataset_name].get(et, et)
            if "(" not in mapped or ")" not in mapped:
                print(f"[WARN] {dataset_name}: unmapped/ill-formed event_type; raw='{et}' mapped='{mapped}'. Skipping.")
                continue
            # --- END Debug ---
            # Extract the parent class (e.g., 'LifeEvent') from normalized label
            parent_et    = extract_parents(mapper[dataset_name].get(et, et))
            # Normalize the event label to PyCode convention, e.g., 'Die(LifeEvent)'
            event_label  = clean_event_name(et, dataset_name)  # e.g. Die(LifeEvent)

            # Record parent and link child in ontology
            meta[event_label]["parent_name"] = parent_et
            ontology[parent_et].add(event_label)

            # Collect the raw event example (we’ll enrich later with text/doc_id)
            meta[event_label]["examples"].append(ev)

            # Aggregate all observed argument role names for this event type
            for arg in ev["arguments"]:
                meta[event_label]["arg_list"].add(arg["role"])

    # Convert sets into sorted lists so the structure is JSON-serializable and stable
    for v in meta.values():
        v["arg_list"] = sorted(v["arg_list"])
    # Also make ontology parents map to sorted child lists
    ontology = {k: sorted(list(v)) for k, v in ontology.items()}

    # Debug prints kept commented for optional manual inspection:
    # for et in meta:
    #     print(f"et:{et}, count{len(meta[et]['examples'])}")
    # print("---X---")
    # print(ontology)
    # print("---X---")
    # Return plain dicts (not defaultdict) for easier downstream JSON dumping
    return dict(meta), ontology


# Max number of positive examples to keep per event type
MAX_SAMPLES = 10
def get_best_fit(event_dataset, event_type, meta_data):
    # Given all examples for a particular event type, greedily select up to
    # MAX_SAMPLES that collectively cover as many distinct argument roles as possible.
    # print(">>>", meta_data[event_type]["examples"], type(meta_data[event_type]["examples"]))
    full_argument_list = meta_data[event_type]["arg_list"]

    def extract_field_types(results):
        # Helper for older format (not used now) that would collect all keys in 'results'
        field_types = set()
        for result in results:
            field_types.update(result.keys())
        return field_types

    # Sort available examples by number of arguments descending (richer first)
    # sorted_data = sorted(event_dataset, key = lambda x: len(x["examples"]), reverse = True)
    # sorted_data = sorted(meta_data[event_type], key=lambda x: len(x["examples"]), reverse=True)
    sorted_data = sorted(meta_data[event_type]["examples"], key=lambda x: len(x.get("arguments", [])), reverse=True)

    # Define target role names (lowercased, hyphens->underscores), excluding 'mention'
    # all_fields = set(full_argument_list) - set(["mention"])
    all_fields = {r.lower().replace("-", "_") for r in full_argument_list if r != "mention"}
    # Track which roles we’ve already covered by chosen examples
    covered_fields = set()
    # Final list of chosen examples
    selected_examples = []

    # Greedy selection: keep picking the example that adds the most uncovered roles
    while covered_fields != all_fields and len(selected_examples) < MAX_SAMPLES:
        # print(covered_fields)
        # print(all_fields)
        # print('-'*100)
        best_example = None
        best_new_fields = set()

        # Check each candidate example
        for example in sorted_data:
            if example in selected_examples:
                continue  # Skip examples already added
            # results = example["event_mentions"][event_type]["results"]
            # Normalize its roles
            fields = {a["role"].lower().replace("-", "_") for a in example.get("arguments", [])}
            # print(results)
            # xx
            # fields = extract_field_types(results)- set(["mention"])
            # print(fields)
            # xx
            # What new roles would this example contribute?
            new_fields = fields - covered_fields
            if new_fields and len(new_fields) > len(best_new_fields):
                best_example = example
                best_new_fields = new_fields

        # If we found a useful example, add it and update covered roles
        if best_example:
            selected_examples.append(best_example)
            covered_fields.update(best_new_fields)
    
    # If we still have capacity (< MAX_SAMPLES), pad with the next richest examples
    if len(selected_examples) < MAX_SAMPLES:
        remaining_examples = [ex for ex in sorted_data if ex not in selected_examples]
        remaining_slots = MAX_SAMPLES - len(selected_examples)
        selected_examples.extend(remaining_examples[:remaining_slots])

    # formatted_examples = tabulate(selected_examples, headers="keys")
    # print(f"Finished event type {event_type} with {len(selected_examples)} samples. Arguments were: {full_argument_list}. Total {len(selected_examples)} number of samples")
    # print(f"All positive examples look like: {selected_examples}")
    # Return the chosen list (raw event dicts)
    return selected_examples#formatted_examples


# -------------- MAIN SCRIPT --------------
if __name__ == "__main__":
    # Parse CLI args
    args = parser.parse_args()
    dataset_name = args.dataset_name

    # Load the full schema (not used directly in this file, but handy for debugging)
    # all_schemas = json.load(open("full_schema.json"))
    # mapper = json.load(open("mapper.json"))
    all_schemas = json.load(open(SCRIPT_DIR / "full_schema.json", "r"))
    # Load the dataset-to-normalized-labels mapping (mapper.json)
    mapper = json.load(open(SCRIPT_DIR / "mapper.json", "r"))

    # Pull only the map for this dataset (e.g., 'ace05-en' -> {...})
    mapper_dict = mapper[dataset_name]
    # Compute the normalized class names for each raw event label key
    # e.g., 'Life:Die' -> 'Die(LifeEvent)'
    all_ets = [clean_event_name(k, dataset_name) for k in list(mapper_dict.keys())]
    # print(all_schemas[all_ets[0]])

    # Load the *train* split as the source of examples
    dataset = [json.loads(x) for x in open(f"{args.dataset_directory}/{dataset_name}/split1/train.json")]
    # Build id -> context mapping so we can enrich raw examples with their text/doc/wnd
    id2ctx = {}
    for sent in dataset:
        # Context we want to attach to each event mention later
        ctx = {
            "text": sent.get("text", ""),
            "doc_id": sent.get("doc_id"),
            "wnd_id": sent.get("wnd_id"),
        }
        # For every event mention that has a unique 'id', bind it to its sentence context
        for ev in sent.get("event_mentions", []):
            if ev.get("id"):
                id2ctx[ev["id"]] = ctx

    # Aggregate per-event metadata + ontology from the raw dataset
    meta_data, ontology = create_event_meta_data(dataset, dataset_name)
    # get_best_fit(dataset, all_ets[0], meta_data)
    # print(meta_data)

    # Enrich each stored example with text/doc_id/wnd_id and a normalized event label
    for et_key, et_data in meta_data.items():
        new_examples = []
        for ex in et_data["examples"]:
            # Fetch the sentence context by the example's event id (if present)
            ctx = id2ctx.get(ex.get("id"), {})
            # Build an ordered dict so keys appear in a stable, readable order in JSON
            ordered = {
                "id": ex.get("id"),
                "text": ctx.get("text", ""),
                "doc_id": ctx.get("doc_id"),
                "wnd_id": ctx.get("wnd_id"),
                "pycode_event_type": et_key
            }
            # Add the rest of the original event fields (trigger, arguments, etc.)
            for k, v in ex.items():
                if k not in ordered:
                    ordered[k] = v
            new_examples.append(ordered)
        # Replace raw examples with enriched/ordered ones
        et_data["examples"] = new_examples


    # Directory base to hold everything produced by guideline generation pipeline
    DATASET_ROOT = SCRIPT_DIR.parent / "Dataset"
    # Where we store the per-event selected examples + metadata for this dataset
    pre_req_data = DATASET_ROOT / "pre_req_data" / dataset_name
    pre_req_data.mkdir(parents=True, exist_ok=True)

    # Subfolder to store meta_data.json and ontology.json (for debugging/inspection)
    pre_req_data_meta = pre_req_data / "meta_data"
    pre_req_data_meta.mkdir(parents=True, exist_ok=True)

    # Save meta_data.json (per-event stats and enriched examples)
    meta_path = pre_req_data_meta /  "meta_data.json"
    with open(meta_path, "w") as f:
        json.dump(meta_data, f, indent=2)
    print(f"[INFO] meta_data saved to: {meta_path}")

    # Save ontology.json (parent -> children normalized event label mapping)
    ontology_path = pre_req_data_meta / "ontology.json"
    with open(ontology_path, "w") as f:
        json.dump(ontology, f, indent=2)
    print(f"[INFO] ontology saved to: {ontology_path}")

    # For each normalized event label, compute the top-K examples that best cover roles
    # Build id -> context map once
    for et in all_ets:
        try:
            # Select up to MAX_SAMPLES examples for this event type
            best = get_best_fit(dataset, et, meta_data)
        except KeyError:
            # If there were no examples observed for this label, skip gracefully
            print(f"[WARN] No examples found for event type: {et}; skipping.")
            continue

        best_with_ctx = []
        for ex in best:
            # shallow copy in case we want to tweak ordering without mutating original
            ex2 = dict(ex)
            ctx = id2ctx.get(ex2.get("id"), {})

            # Make the JSON easy to read: ID/text/doc/wnd first, then the rest
            # Build an ordered dict so keys appear in the order you want
            ordered = {
                "id": ex2.get("id"),
                "text": ctx.get("text", ""),
                "doc_id": ctx.get("doc_id"),
                "wnd_id": ctx.get("wnd_id"),
                "pycode_event_type": et
            }
            # Add any remaining keys (e.g., 'trigger', 'arguments', etc.)
            # Add the rest of the keys, excluding ones we already added
            for k, v in ex2.items():
                if k not in ordered:
                    ordered[k] = v

            best_with_ctx.append(ordered)

        # Write one JSON file per event label into pre_req_data/<dataset>/
        best_path = pre_req_data / f"{et}.json"
        with open(best_path, "w", encoding="utf-8") as f:
            json.dump(best_with_ctx, f, indent=2, ensure_ascii=False)
        print(f"[INFO] best examples saved to: {best_path}")
