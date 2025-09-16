import numpy as np
from collections import defaultdict
# Import PrettyTable for tabular CLI output
from prettytable import PrettyTable
from tqdm import tqdm
# Import all event/entity definitions from the local package (relative import)
# NOTE: This assumes the file is part of a package and sibling module exists.
from .all_ee_definitions import *

# # Alternative import path when running the file individually (not as a package)
# from all_ee_definitions import *

# # Potential supporting modules (currently unused/commented out)
# from ace_event_guidelines import *
# from ace_degree_temp import get_pred_template
# JSON handling utilities
import json
# dataclasses.fields helps introspect dataclass fields
from dataclasses import fields
# OS utilities, regex, diffing, randomness, and reflection helpers
import os, re
import difflib
import random
import inspect

def compute_f1(pred_num, gold_num, match_num):
    """
    Compute micro-averaged precision, recall, and F1 given counts.
    pred_num: number of predicted items
    gold_num: number of gold/true items
    match_num: number of correctly matched items (true positives)
    """
    precision = match_num / pred_num if pred_num > 0 else 0  # Avoid div-by-zero
    recall = match_num / gold_num if gold_num > 0 else 0     # Avoid div-by-zero
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0  # Harmonic mean
    return {"precision": precision, "recall": recall, "f1": f1}  # Return a small metrics dict

def extract_objects(class_event):
    """
    Convert an event object into a dict of role->spans while excluding meta fields.
    Removes 'mention' and Python internals like __dict__.
    """
    # Build a dict from the object's attributes, ignoring 'mention' and dunder attributes
    ob = {key: val for key, val in class_event.__dict__.items() if (key!="mention" and (not(key.startswith("__") and key.endswith("__"))))}
    return ob  # Return role->list[str] style mapping (e.g., agent, victim, place)

# Older version retained for reference; function was refactored below.
# def log_hallucinations_and_mismatches(pred_events, input_text):
#     ...

def log_hallucinations_and_mismatches(pred_events, input_text):
    """
    Detect potential hallucinations by checking whether predicted trigger/argument spans
    actually occur in the provided input_text.
    Returns a dict with two lists: trg_hallucination and arg_hallucination.
    """
    # Initialize containers for hallucination logs
    hallucination_dict = {"trg_hallucination": [], "arg_hallucination": []}
    try:
        # Iterate through predicted event objects (may contain None entries)
        for pred_event in pred_events:
            if pred_event:
                # If the trigger mention string is not a substring of the input, flag it
                if pred_event.mention not in input_text:
                    hallucination_dict["trg_hallucination"].append({"trigger_span": pred_event.mention, "event_type": pred_event.__class__.__name__, "text": input_text})
                # Extract role->spans (excluding 'mention')
                pred_objects = extract_objects(pred_event)
                # Iterate over roles and their span lists
                for arg_role, arg_span in pred_objects.items():
                    # Only check list-like roles (some roles may not be lists)
                    if(arg_role!="mention" and isinstance(arg_span, list)):
                        for span in arg_span:
                            # If the argument span is not found in the input, flag it
                            if span not in input_text:
                                hallucination_dict["arg_hallucination"].append({"arg_span": span, "arg_role": arg_role, "event_type": pred_event.__class__.__name__, "text": input_text})
    except:
        # Be robust to malformed objects or missing attributes
        pass
    return hallucination_dict  # Return accumulated hallucination records

def our_pretty_table(trigger_id_f1_scores=None, trigger_cls_f1_scores=None, arg_id_f1_scores=None, arg_cls_f1_scores=None, task_type="E2E"):
    """
    Build a PrettyTable summarizing precision/recall/F1 for ED, EAE, or E2E tasks.
    task_type controls which columns are included.
    """
    table = PrettyTable()  # Initialize the table
    # Choose columns based on task type
    if task_type == "E2E":
        table.field_names = ["Metric", "Trigger Identification", "Trigger Classification", "Argument Identification", "Argument Classification"]
    elif task_type == "ED":
        table.field_names = ["Metric", "Trigger Identification", "Trigger Classification"]
    elif task_type == "EAE":
        table.field_names = ["Metric", "Argument Identification", "Argument Classification"]
    else:
        # Strong input validation
        raise ValueError("Invalid task_type. Choose from 'E2E', 'ED', or 'EAE'.")
    # Populate rows for E2E
    if task_type == "E2E":
        table.add_row([
            "Micro - Precision", 
            f"{trigger_id_f1_scores['precision']*100:.2f}", 
            f"{trigger_cls_f1_scores['precision']*100:.2f}", 
            f"{arg_id_f1_scores['precision']*100:.2f}", 
            f"{arg_cls_f1_scores['precision']*100:.2f}"
        ])
        table.add_row([
            "Micro - Recall", 
            f"{trigger_id_f1_scores['recall']*100:.2f}", 
            f"{trigger_cls_f1_scores['recall']*100:.2f}", 
            f"{arg_id_f1_scores['recall']*100:.2f}", 
            f"{arg_cls_f1_scores['recall']*100:.2f}"
        ])
        table.add_row([
            "Micro - F1-Score", 
            f"{trigger_id_f1_scores['f1']*100:.2f}", 
            f"{trigger_cls_f1_scores['f1']*100:.2f}", 
            f"{arg_id_f1_scores['f1']*100:.2f}", 
            f"{arg_cls_f1_scores['f1']*100:.2f}"
        ])
    # Populate rows for ED-only (trigger identification & classification)
    elif task_type == "ED":
        table.add_row([
            "Micro - Precision", 
            f"{trigger_id_f1_scores['precision']*100:.2f}", 
            f"{trigger_cls_f1_scores['precision']*100:.2f}"
        ])
        table.add_row([
            "Micro - Recall", 
            f"{trigger_id_f1_scores['recall']*100:.2f}", 
            f"{trigger_cls_f1_scores['recall']*100:.2f}"
        ])
        table.add_row([
            "Micro - F1-Score", 
            f"{trigger_id_f1_scores['f1']*100:.2f}", 
            f"{trigger_cls_f1_scores['f1']*100:.2f}"
        ])
    # Populate rows for EAE-only (argument identification & classification)
    elif task_type == "EAE":
        table.add_row([
            "Micro - Precision", 
            f"{arg_id_f1_scores['precision']*100:.2f}", 
            f"{arg_cls_f1_scores['precision']*100:.2f}"
        ])
        table.add_row([
            "Micro - Recall", 
            f"{arg_id_f1_scores['recall']*100:.2f}", 
            f"{arg_cls_f1_scores['recall']*100:.2f}"
        ])
        table.add_row([
            "Micro - F1-Score", 
            f"{arg_id_f1_scores['f1']*100:.2f}", 
            f"{arg_cls_f1_scores['f1']*100:.2f}"
        ])
    return table  # Return the constructed table object

def extract_missing_args(exception_msg):
    """
    Parse a TypeError message to extract names of missing required positional arguments.
    Handles both single and multiple argument forms from Python error strings.
    """
    # Match multi-arg missing pattern: "missing N required positional arguments: 'a', 'b', ..."
    multiple_missing = re.findall(r"missing (\d+) required positional arguments: (.+)", exception_msg)
    if multiple_missing:
        _, args = multiple_missing[0]  # Ignore N, capture arguments list string
        return [arg.strip("'") for arg in args.split(", ")]  # Normalize quotes -> list of names
    # Match single missing arg pattern
    single_missing = re.findall(r"missing 1 required positional argument: '(\w+)'", exception_msg)
    if single_missing:
        return [single_missing[0]]  # Return singleton list for consistency
    return []  # No missing args detected

def extract_hallucinated_args(exception_msg):
    """
    Parse a TypeError message to extract 'unexpected keyword argument' names (hallucinated roles).
    """
    hallucinated_arguments = re.findall(r"got an unexpected keyword argument '(\w+)'", exception_msg)
    return hallucinated_arguments  # Return list of unexpected kwarg names

def extract_undefined_name(exception_msg):
    """
    Parse a NameError message to extract the undefined symbol (often hallucinated class/type).
    """
    undefined_name = re.findall(r"name '(\w+)' is not defined", exception_msg)
    return undefined_name[0] if undefined_name else None  # Return first match or None

#[Sweta] Added later
# Historical version of nested-event check retained for reference.
# def is_nested_event(event):
#     ...

def is_nested_event(event):
    """
    Heuristic to detect whether an event contains nested event-like structures.
    Returns True if any attribute contains an object with a __dict__ (suggesting nested dataclasses/objects).
    """
    # If event is a list, recursively check all elements
    if isinstance(event, list):
        for e in event:
            if is_nested_event(e):
                return True
        return False  # No nested objects found in the list

    # If event lacks attributes, cannot be nested
    if not hasattr(event, "__dict__"):
        return False

    # Inspect attributes for list fields that contain object-like entries
    for key, value in vars(event).items():
        if isinstance(value, list):
            for v in value:
                if isinstance(v, object) and hasattr(v, "__dict__"):
                    return True  # Found a nested object/dataclass
    return False  # Default: not nested

def safe_eval(eval_str: str, input_str: str = None):
    """
    Safely evaluate a string representing a list of event objects.
    - Filters out bare classes (e.g., [Arrest] instead of [Arrest(...)])
    - Skips invalid 'mention' types and list mentions
    - Catches TypeError/NameError to record mismatched args or undefined classes
    Returns a dict with 'results' (event objects) and 'mismatched_args' diagnostics.
    """
    eval_str = eval_str.strip()  # Normalize whitespace
    # Initialize return containers
    result, missing_args, hallucinated_args, hallucinated_classes, nested_events = [], [], [], [], []
    try:
        temp_result = eval(eval_str)  # Evaluate the Python literal/expression
        # Iterate to clean and filter evaluated entries
        for tr in temp_result:  # Handle cases like [Arrest] vs [Arrest(...)]
            if isinstance(tr, type):
                continue  # Skip bare classes/types without instantiation
            # Optionally skip nested structures (commented out in original)
            # if is_nested_event(tr):
            #     nested_events.append(tr)
            #     continue
            # 'mention' should be a string or None; skip otherwise
            if hasattr(tr, "mention") and not isinstance(tr.mention, (str, type(None))):
                print(f"Skipping invalid mention type: {type(tr.mention)} in {tr}")
                continue  # Discard events with non-hashable/non-string mentions
            # If 'mention' is a list, discard (invalid by this schema)
            if hasattr(tr, "mention") and isinstance(tr.mention, list):
                continue  # Discard this event
            result.append(tr)  # Keep valid event instance
    except TypeError as e:
        # Type errors typically encode missing/extra kwargs during construction
        exception_msg = str(e)  # Capture raw message
        missing_args = extract_missing_args(exception_msg)            # Parse missing required args
        hallucinated_args = extract_hallucinated_args(exception_msg)  # Parse unexpected kwargs
    except NameError as e:
        # Name errors typically mean undefined classes/identifiers in eval_str
        exception_msg = str(e)
        print(exception_msg, input_str)  # Debug print with original prediction
        undefined_name = extract_undefined_name(exception_msg)  # Try to parse undefined token
        if undefined_name:
            hallucinated_classes.append(undefined_name)  # Collect class/type name
        else:
            hallucinated_classes.append(exception_msg)   # Fallback to entire message
    except Exception as e:
        # Swallow any other exceptions to keep pipeline robust
        pass  # Optionally log: print(e, ">>>", eval_str, "<<<")
    # Ensure no built-in primitive types sneak into results
    result = result if all(type(item).__module__ != 'builtins' for item in result) else []
    return {
        "results": result,  # List of cleaned event objects
        "mismatched_args": {
            "missing_args": missing_args,            # Missing required positional arguments
            "hallucinated_args": hallucinated_args,  # Unexpected kwargs (role names)
            "hallucinated_classes": hallucinated_classes,  # Undefined classes/types
            # "nested_events": nested_events  # Optional: nested events, currently unused
        }
    }

def micro_ed_scores(json_data):
    """
    Compute micro-averaged Event Detection (ED) metrics over a dataset.
    ED considers trigger identification and trigger classification.
    """
    # Counters for identification (ID) metrics
    trigger_id_pred_num, trigger_id_gold_num, trigger_id_match_num = 0, 0, 0
    # Counter for classification (CLS) correct matches
    trigger_cls_match_num = 0  # pred_num and gold_num are same for ID & CLS, so reused above
    # Collect hallucination diagnostics for later analysis
    hallucination_list = []
    # Iterate over items with a progress bar
    for j in tqdm(json_data, total = len(json_data), desc = "Evaluating Micro ED scores"):
        label = j["Label"]  # Ground-truth event expression(s) as string
        hals = []           # Per-item hallucination container
        # Extract model prediction text (strip any prefix before 'assistant')
        prediction = j["Prediction"].split("assistant")[-1].strip()
        # Extract input text from a templated prompt format
        input_text = j["Input"].split("\n\n#")[3].replace(" This is the text to analyze\ntext = ", "").strip()
        # Safely evaluate gold and predicted labels into event objects
        gold_eval = safe_eval(label, "gold")
        pred_eval = safe_eval(prediction, j["Prediction"])
        # Unpack results and mismatches
        gold_eval, label_arg_mismatch = gold_eval["results"], gold_eval["mismatched_args"]
        # Ensure gold labels are always valid (no mismatched args/classes)
        assert sum(len(x) for x in label_arg_mismatch.values()) <= 0
        pred_eval, pred_arg_mismatch = pred_eval["results"], pred_eval["mismatched_args"]
        # If predicted construction errors exist, log them
        if (sum(len(x) for x in pred_arg_mismatch.values())>=1):
            hals.append({"pred": prediction, "hallucinations": pred_arg_mismatch})
        # Log hallucinated spans not present in the input
        hal_dict_pred, hal_dict_gold = log_hallucinations_and_mismatches(pred_eval, input_text), []
        # If any hallucination was found, record
        if sum([len(val) for key, val in hal_dict_pred.items()])>0:
            hals.append(hal_dict_pred)
        # Update total predicted/gold counts for ID metrics
        trigger_id_pred_num += len(pred_eval) if pred_eval else 0
        trigger_id_gold_num += len(gold_eval) if gold_eval else 0
        # Build sets for identification and classification comparison
        pred_trigger_id_data = set([x.mention for x in pred_eval])  # Mentions only
        gold_trigger_id_data = set([x.mention for x in gold_eval])
        pred_trigger_cls_data = [(x.mention, x.__class__.__name__) for x in pred_eval]  # (mention, type)
        gold_trigger_cls_data = [(x.mention, x.__class__.__name__) for x in gold_eval]
        # Count matches (intersection for micro aggregation)
        trigger_id_match_num += len(set(pred_trigger_id_data) & set(gold_trigger_id_data))
        trigger_cls_match_num += len(set(pred_trigger_cls_data)  & set(gold_trigger_cls_data))
        # Update running precision/recall/F1 (optional mid-loop use)
        trigger_id_f1_scores = compute_f1(trigger_id_pred_num, trigger_id_gold_num, trigger_id_match_num)
    # Final micro scores for the full dataset
    trigger_id_f1_scores = compute_f1(trigger_id_pred_num, trigger_id_gold_num, trigger_id_match_num)
    trigger_cls_f1_scores = compute_f1(trigger_id_pred_num, trigger_id_gold_num, trigger_cls_match_num)
    # Pretty print the table to stdout
    table = our_pretty_table(trigger_id_f1_scores, trigger_cls_f1_scores, task_type = "ED")
    print(table)
    # Return a structured metrics dict
    return {
        "trigger_id_precision": trigger_id_f1_scores["precision"],
        "trigger_id_recall": trigger_id_f1_scores["recall"],
        "trigger_id_f1": trigger_id_f1_scores["f1"],
        "trigger_cls_precision": trigger_cls_f1_scores["precision"],
        "trigger_cls_recall": trigger_cls_f1_scores["recall"],
        "trigger_cls_f1": trigger_cls_f1_scores["f1"],
        "hallucinations": hallucination_list
    }
        
def micro_eae_scores(json_data):
    """
    Compute micro-averaged Event Argument Extraction (EAE) metrics.
    EAE considers argument identification and argument classification conditioned on triggers.
    """
    # Counters for argument identification
    arg_id_pred_num, arg_id_gold_num, arg_id_match_num = 0, 0, 0
    # Counter for argument classification matches
    arg_cls_match_num = 0
    # Collect hallucinations for debugging
    hallucination_list = []
    # Iterate through the dataset with a progress bar
    for j in tqdm(json_data, total = len(json_data), desc = f"Evaluating Micro EAE scores"):
        label = j["Label"]  # Ground-truth events (string)
        hals = []           # Per-item hallucinations
        prediction = j["Prediction"].split("assistant")[-1].strip()  # Extract model content
        input_text = j["Input"].split("\n\n#")[3].replace(" This is the text to analyze\ntext = ", "").strip()  # Extract text
        # Evaluate gold/pred strings into objects
        gold_eval = safe_eval(label, "gold")
        pred_eval = safe_eval(prediction, j["Prediction"])
        # Unpack results and mismatches
        gold_eval, label_arg_mismatch = gold_eval["results"], gold_eval["mismatched_args"]
        assert sum(len(x) for x in label_arg_mismatch.values()) <= 0  # Gold should be valid
        pred_eval, pred_arg_mismatch = pred_eval["results"], pred_eval["mismatched_args"]
        # Log any construction mismatches for predictions
        if (sum(len(x) for x in pred_arg_mismatch.values())>=1):
            hals.append({"pred": prediction, "hallucinations": pred_arg_mismatch})
        # Check for spans not present in input
        hal_dict_pred, hal_dict_gold = log_hallucinations_and_mismatches(pred_eval, input_text), []
        # Record hallucinations if any
        if sum([len(val) for key, val in hal_dict_pred.items()])>0:
            hals.append(hal_dict_pred)
        # Construct trigger-typed tuples for later aggregation
        pred_trigger_cls_data = [(x.mention, x.__class__.__name__) for x in pred_eval]
        gold_trigger_cls_data = [(x.mention, x.__class__.__name__) for x in gold_eval]
        # Extract role->spans (excluding 'mention') for args
        pred_objects = [extract_objects(x) for x in pred_eval]
        gold_objects = [extract_objects(x) for x in gold_eval]
        # Build flat lists of (mention, type, span) and (mention, type, span, role)
        pred_arg_id_data, gold_arg_id_data = [], []
        pred_arg_cls_data, gold_arg_cls_data = [], []
        # Zip guarantees alignment between trigger tuples and objects
        for pred_object, pred_trg_cls_data in zip(pred_objects, pred_trigger_cls_data):
            for pred_role, pred_spans in pred_object.items():
                for pred_span in pred_spans:
                    pred_arg_id_data.append(pred_trg_cls_data + (pred_span,))              # For ID
                    pred_arg_cls_data.append(pred_trg_cls_data + (pred_span, pred_role))   # For CLS
        # Do the same for gold objects
        for gold_object, gold_trg_cls_data in zip(gold_objects, gold_trigger_cls_data):
            for gold_role, gold_spans in gold_object.items():
                for gold_span in gold_spans:
                    gold_arg_id_data.append(gold_trg_cls_data + (gold_span,))              # For ID
                    gold_arg_cls_data.append(gold_trg_cls_data + (gold_span, gold_role))   # For CLS
        # Micro aggregation: update totals and intersections
        arg_id_pred_num += len(pred_arg_id_data)
        arg_id_gold_num += len(gold_arg_id_data)
        arg_id_match_num += len(set(pred_arg_id_data) & set(gold_arg_id_data))
        arg_cls_match_num += len(set(pred_arg_cls_data) & set(gold_arg_cls_data))
        # If any hallucinations for this item, stash them
        if(len(hals)>0):
            hallucination_list.append(hals) 
    # Compute final micro metrics across the dataset
    arg_id_f1_scores = compute_f1(arg_id_pred_num, arg_id_gold_num, arg_id_match_num)
    arg_cls_f1_scores = compute_f1(arg_id_pred_num, arg_id_gold_num, arg_cls_match_num)
    # Pretty print results table
    table = our_pretty_table(arg_id_f1_scores = arg_id_f1_scores, arg_cls_f1_scores = arg_cls_f1_scores, task_type = "EAE")
    print(table)
    # Return structured metrics
    return {
        "arg_id_precision": arg_id_f1_scores["precision"],
        "arg_id_recall": arg_id_f1_scores["recall"],
        "arg_id_f1": arg_id_f1_scores["f1"],
        "arg_cls_precision": arg_cls_f1_scores["precision"],
        "arg_cls_recall": arg_cls_f1_scores["recall"],
        "arg_cls_f1": arg_cls_f1_scores["f1"],
        "hallucinations": hallucination_list
    }

##### --------------------------------------------- Evaluation Script and Examples for MicroE2E scores ##### ---------------------------------------------## 
# Examples (when pred_events<gold_events)
"""
gold_labels = [
    Die(\n    mention=\"killed\",\n    victim=[\"people\"], \n    agent=[\"bomber\"], \n    place=[\"town\"],\n    instrument=[],\n    person=[]\n),
    Die(\n    mention=\"suicide\",\n   victim=[\"himself\"], \n   agent=[\"bomber\"], \n    place=[\"town\"],\n    instrument=[],\n    person=[]\n)
]
pred_labels = [
    Die(\n    mention=\"killed\",\n    victim=[\"people\"], \n    agent=[\"bomber\"], \n    place=[\"Haifa\"],\n    instrument=[],\n    person=[]\n)
]
"""

# Examples (when pred_events>gold_events)
"""
gold_labels = [
    Die(\n    mention=\"killed\",\n    victim=[\"people\"], \n    agent=[\"bomber\"], \n    place=[\"town\"],\n    instrument=[],\n    person=[]\n),
]
pred_labels = [
    Die(\n    mention=\"killed\",\n    victim=[\"people\"], \n    agent=[\"bomber\"], \n    place=[\"Haifa\"],\n    instrument=[],\n    person=[]\n),
    Die(\n    mention=\"suicide\",\n   victim=[\"himself\"], \n   agent=[\"bomber\"], \n    place=[\"town\"],\n    instrument=[],\n    person=[]\n)
]
"""

# Examples (when pred_events=gold_events)
"""
gold_labels = [
    Die(\n    mention=\"killed\",\n    victim=[\"people\"], \n    agent=[\"bomber\"], \n    place=[\"town\"],\n    instrument=[],\n    person=[]\n),
]
pred_labels = [
    Die(\n    mention=\"suicide\",\n   victim=[\"himself\"], \n   agent=[\"bomber\"], \n    place=[\"town\"],\n    instrument=[],\n    person=[]\n)
]
"""
def micro_e2e_scores(json_data):
    """
    Compute micro-averaged end-to-end (E2E) metrics across triggers and arguments:
    - Trigger Identification & Classification
    - Argument Identification & Classification
    Also logs hallucinations and mismatches.
    """
    # Initialize counters for triggers (ID & CLS)
    trigger_id_pred_num, trigger_id_gold_num, trigger_id_match_num = 0, 0, 0
    trigger_cls_match_num = 0  # Reuses pred/gold totals above
    # Initialize counters for arguments (ID & CLS)
    arg_id_pred_num, arg_id_gold_num, arg_id_match_num = 0, 0, 0
    arg_cls_match_num = 0
    # Aggregate hallucination logs
    hallucination_list = []
    # Iterate dataset with progress bar
    for j in tqdm(json_data, total = len(json_data), desc = "Evaluating Micro E2E scores"):
        # Debug print (can be noisy): shows the full input dict
        # print(j["Input"])
        label = j["Label"]  # Gold label string
        hals = []           # Per-item hallucination bucket
        # Extract model output after 'assistant' tag
        prediction = j["Prediction"].split("assistant")[-1].strip()
        # Visual delimiter for debugging
        # print("-"*100)
        # print(j["Prediction"], "<><><>", prediction)
        # Extract input text from templated prompt (fragile if template changes)
        print(j["Input"])
        print("******"*50)
        input_text = j["Input"].split("\n\n#")[3].replace(" This is the text to analyze\ntext = ", "").strip()
        # Evaluate gold/pred strings to objects
        # (input_str arg is only used for context in error prints)
        gold_eval = safe_eval(label, "gold")
        pred_eval = safe_eval(prediction, j["Prediction"])
        # Unpack and validate gold
        gold_eval, label_arg_mismatch = gold_eval["results"], gold_eval["mismatched_args"]
        # Ensure gold does not have construction errors
        # print(label_arg_mismatch, ">>>>\nGE", label, "<<<<<\nPE", prediction)
        # print("_"*100)
        assert sum(len(x) for x in label_arg_mismatch.values()) <= 0
        # Unpack predicted and capture construction mismatches
        pred_eval, pred_arg_mismatch = pred_eval["results"], pred_eval["mismatched_args"]
        # If construction mismatches present, record them
        if (sum(len(x) for x in pred_arg_mismatch.values())>=1):
            hals.append({"pred": prediction, "hallucinations": pred_arg_mismatch})
        # Compare spans to raw input to flag hallucinations
        hal_dict_pred, hal_dict_gold = log_hallucinations_and_mismatches(pred_eval, input_text), []
        # assert sum(len(x) for x in hal_dict_gold.values()) <= 0  # Disabled; tokenization may differ
        if sum([len(val) for key, val in hal_dict_pred.items()])>0:
            hals.append(hal_dict_pred)
        # Micro aggregation: total predicted/gold triggers for ID metrics
        trigger_id_pred_num += len(pred_eval) if pred_eval else 0
        trigger_id_gold_num += len(gold_eval) if gold_eval else 0
        # Build data for matching
        pred_trigger_id_data = set([x.mention for x in pred_eval])  # Mentions
        gold_trigger_id_data = set([x.mention for x in gold_eval])
        #
        #----------------------------------------------------------- VERIFY IF THIS IS CORRECT -----------------------------------------------------------#
        # Alternative approach (commented): count unique mentions instead of event list length
        # trigger_id_pred_num += len(pred_trigger_id_data) if pred_eval else 0
        # trigger_id_gold_num += len(gold_trigger_id_data) if gold_eval else 0
        #----------------------------------------------------------- VERIFY IF THIS IS CORRECT -----------------------------------------------------------#
        pred_trigger_cls_data = [(x.mention, x.__class__.__name__) for x in pred_eval]  # (mention, event_type)
        gold_trigger_cls_data = [(x.mention, x.__class__.__name__) for x in gold_eval]
        #
        # Update trigger match counts
        trigger_id_match_num += len(set(pred_trigger_id_data) & set(gold_trigger_id_data))
        trigger_cls_match_num += len(set(pred_trigger_cls_data)  & len(set(gold_trigger_cls_data)) if isinstance(gold_trigger_cls_data, set) else set(gold_trigger_cls_data))
        #
        ## Extract argument objects (role->spans) for each event
        pred_objects = [extract_objects(x) for x in pred_eval]
        gold_objects = [extract_objects(x) for x in gold_eval]
        # Sanity checks: same lengths as corresponding trigger tuples
        assert len(pred_objects) == len(pred_trigger_cls_data)
        assert len(gold_objects) == len(gold_trigger_cls_data)
        # Prepare flat lists for ID/CLS comparisons
        pred_arg_id_data, gold_arg_id_data = [], []
        pred_arg_cls_data, gold_arg_cls_data = [], []
        # Flatten predicted arguments
        for pred_object, pred_trg_cls_data in zip(pred_objects, pred_trigger_cls_data):
            for pred_role, pred_spans in pred_object.items():
                for pred_span in pred_spans:
                    pred_arg_id_data.append(pred_trg_cls_data + (pred_span,))             # (mention, type, span)
                    pred_arg_cls_data.append(pred_trg_cls_data + (pred_span, pred_role))  # (mention, type, span, role)
        ##
        # Flatten gold arguments
        for gold_object, gold_trg_cls_data in zip(gold_objects, gold_trigger_cls_data):
            for gold_role, gold_spans in gold_object.items():
                for gold_span in gold_spans:
                    gold_arg_id_data.append(gold_trg_cls_data + (gold_span,))             # (mention, type, span)
                    gold_arg_cls_data.append(gold_trg_cls_data + (gold_span, gold_role))  # (mention, type, span, role)
        ## Arguments
        # Update micro aggregates for arguments
        arg_id_pred_num += len(pred_arg_id_data)
        arg_id_gold_num += len(gold_arg_id_data)
        arg_id_match_num += len(set(pred_arg_id_data) & set(gold_arg_id_data))
        arg_cls_match_num += len(set(pred_arg_cls_data) & set(gold_arg_cls_data))
        # Accumulate hallucinations for this item if present
        if(len(hals)>0):
            hallucination_list.append(hals) 
    # Compute final micro metrics across dataset
    trigger_id_f1_scores = compute_f1(trigger_id_pred_num, trigger_id_gold_num, trigger_id_match_num)
    trigger_cls_f1_scores = compute_f1(trigger_id_pred_num, trigger_id_gold_num, trigger_cls_match_num)
    arg_id_f1_scores = compute_f1(arg_id_pred_num, arg_id_gold_num, arg_id_match_num)
    arg_cls_f1_scores = compute_f1(arg_id_pred_num, arg_id_gold_num, arg_cls_match_num)
    # Pretty print a comprehensive E2E table
    table = our_pretty_table(trigger_id_f1_scores, trigger_cls_f1_scores, arg_id_f1_scores, arg_cls_f1_scores, task_type = "E2E")
    print(table)
    # Return all metrics plus hallucination logs
    return {
        "trigger_id_precision": trigger_id_f1_scores["precision"],
        "trigger_id_recall": trigger_id_f1_scores["recall"],
        "trigger_id_f1": trigger_id_f1_scores["f1"],
        "trigger_cls_precision": trigger_cls_f1_scores["precision"],
        "trigger_cls_recall": trigger_cls_f1_scores["recall"],
        "trigger_cls_f1": trigger_cls_f1_scores["f1"],
        "arg_id_precision": arg_id_f1_scores["precision"],
        "arg_id_recall": arg_id_f1_scores["recall"],
        "arg_id_f1": arg_id_f1_scores["f1"],
        "arg_cls_precision": arg_cls_f1_scores["precision"],
        "arg_cls_recall": arg_cls_f1_scores["recall"],
        "arg_cls_f1": arg_cls_f1_scores["f1"],
        "hallucinations": hallucination_list
    }

##### --------------------------------------------- Evaluation Script and Examples for MicroE2E scores ##### ---------------------------------------------## 

# right now just task wise; ToDo For dataset wise???
# todo, can we somehow, remove the depenedency on original_json_data
def evaluator(json_data, original_json_data):
    """
    Route examples to the correct scorer (ED/EAE/E2E) based on task_type in the
    original_json_data, run the scorer, and average a final score over
    trigger_cls_f1 (for ED) and arg_cls_f1 (for others).
    """
    datasets_splits = {}   # Map task_type -> list of items for that task
    task_wise_scores, dataset_wise_scores = {}, {}  # Accumulate results
    # Partition json_data by task_type inferred from the parallel original_json_data
    for jsn_data, orig_jsn_data in zip(json_data, original_json_data):
        # print(orig_jsn_data)
        dataset_type = orig_jsn_data["task_type"].lower()  # Normalize key (expects 'e2e', 'ed', 'eae')
        # dataset_name = orig_jsn_data[0]["dataset"]  # Not used currently
        if datasets_splits.get(dataset_type) is None:
            datasets_splits[dataset_type] = []  # Initialize list for new task type
        datasets_splits[dataset_type].append(jsn_data)  # Group items by task
    # For each task split, call the appropriate scorer
    for dataset_split in datasets_splits:
        function_name = f'micro_{dataset_split}_scores'  # Construct function name
        function = globals().get(function_name)          # Lookup in global namespace
        # print(datasets_splits[dataset_split])
        print(f"Calling function {function} for the task type: {dataset_split}")
        # print(datasets_splits[dataset_split][0])
        result = function(datasets_splits[dataset_split])  # Execute scorer
        if(task_wise_scores.get(dataset_split) is None):
            task_wise_scores[dataset_split] = []  # Initialize scores list for task
        task_wise_scores[dataset_split].append(result)     # Append run result
    # Aggregate final score across tasks:
    # - ED contributes trigger_cls_f1
    # - E2E/EAE contribute arg_cls_f1
    arg_cls_scores, trg_cls_scores = [], []
    # print(task_wise_scores)
    for task_wise_key in task_wise_scores:
        if(task_wise_key=="ed"):
            trg_cls_scores.extend([x["trigger_cls_f1"] for x in task_wise_scores[task_wise_key]])
        else:
            arg_cls_scores.extend([x["arg_cls_f1"] for x in task_wise_scores[task_wise_key]])
    # print(trg_cls_scores)
    # print(arg_cls_scores)
    final_score = sum(trg_cls_scores+arg_cls_scores)/len(trg_cls_scores+arg_cls_scores)  # Mean of F1s
    # print(final_score)
    return final_score  # Return a unified scalar score

if __name__ == "__main__":
    """
    Example entry point:
    - Loads prediction results and original metadata
    - Runs E2E metrics
    - Calls evaluator to compute a final combined score
    """
    #For Full Run: load model evaluation JSON (paths are environment-specific)
    jsn = json.load(open("/scratch/spati/tmp/LLaMA/checkpoints/inst_event_llama_rq4_30_rank_128_alpha_64_lr_1e-05/event_llama_rq4_30_eval_results_epoch_1.json"))
    print("All datasets e2e")
    # full = micro_e2e_scores(jsn)  # Optional: compute E2E immediately

    # Load the original (gold/meta) JSON used for routing by task_type
    orig_jsn = json.load(open("/scratch/spati/tmp/NLP_Research_Work/TextEE/data/RQ4/rq4_X_Y_split/maven/dev.json"))#["conversations"]

    #For Individual Run: directly compute E2E metrics on all items
    full = micro_e2e_scores(jsn)

    # Print counts for debugging/consistency checks
    print(len(jsn), len(orig_jsn))
    # # Example of splitting the dataset by task_type (commented out pipelines)
    # e2e_data = [y for x, y in zip(orig_jsn, jsn) if x[0]["task_type"]=="e2e"]
    # ed_data = [y for x, y in zip(orig_jsn, jsn) if x[0]["task_type"]=="ed"]
    # eae_data = [y for x, y in zip(orig_jsn, jsn) if x[0]["task_type"]=="eae"]
    # print("EAE Scores")
    # _ = micro_eae_scores(eae_data)
    # print()
    # print("ED Scores")
    # _ = micro_ed_scores(ed_data)
    # print()
    # print("E2E Scores")
    # _ = micro_e2e_scores(e2e_data)
    # print()

    # Compute a final scalar score across available tasks
    evaluator(jsn, orig_jsn)
