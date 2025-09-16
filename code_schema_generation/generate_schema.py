# code_schema_generation/generate_schema.py
import argparse          
import os                
import sys               
from glob import glob
from tqdm import tqdm    
import json

# This dictionary controls how event type strings are split into parent and child parts for each dataset.
# Key = dataset name (folder name), Value = delimiter used to split event type strings found in data.
# For example, ACE05 uses ":" so "Conflict:Attack" would split into ["Conflict", "Attack"].
# "None" means do not split using a delimiter; keep the raw name
schema_splitters = {
    "ace05-en": ":",
    "speed": "None",
    "genia2013": "None",
    "maven": "None",
    "rams": ".",
    "fewevent": ".",
    "casie": ":",
    "geneva": "None",
    "mlee": "None",
    "genia2011": "None",
    "m2e2": ":",
    "phee": "None",
    "richere-en": ":",
    "muc4": "None",
    "mee": "_",
    "wikievents": "None"
}


# Creating an ArgumentParser to handle CLI arguments for this script.
parser = argparse.ArgumentParser(description="A simple script to demonstrate argument parsing.")
# Define the "--dataset_folder" (or "-f") argument:
# - type=str: expects a string path
# - help: help text shown in --help
# - required=True: user must supply it on the command line
# - default: default path if not provided (though required=True means it should be supplied)
parser.add_argument(
    "-f", "--dataset_folder",
    type=str,
    help="Path to the floder containing the dataset.",
    required=True,
    default="./../../TextEE/processed_data/"
)

# clean_schema function normalizes the raw schema for a single dataset using the dataset-specific splitter.
# It also builds a mapper from the original event type to a Python-friendly class name format.
############# Example: ###############
# For ACE05, schema_splitters["ace05-en"] == ":".
# So each raw key like `"Conflict:Attack" is split into ["Conflict", "Attack"].
# The function converts it as: parent = "Conflict" → "ConflictEvent", child  = "Attack", final class name = "Attack(ConflictEvent)"
# Similarly: "Contact:Meet" → "Meet(ContactEvent)"
# cleaned_schema becomes:
# {
#   "Attack(ConflictEvent)": ["attacker", "target", "place", "mention"],
#   "Meet(ContactEvent)":    ["entity", "place", "time", "mention"]
# }
# event_mapper (original → cleaned) is:
# {
#   "Conflict:Attack": "Attack(ConflictEvent)",
#   "Contact:Meet":    "Meet(ContactEvent)"
# }

def clean_schema(schema, dataset_name):
    # delimiter to split event type strings, based on the dataset_name.
    splitter = schema_splitters[dataset_name]
    # Will hold cleaned event type names → attributes (list of roles incl. 'mention')
    cleaned_schema = {}    
    # create mapper for new and old event types: Maps original event type strings → cleaned Python class name strings
    event_mapper = {}      

    # Iterate over raw event_type → attributes (list) in the incoming schema for this dataset.
    for event_type, attributes in schema.items():
        # Normalize "n/a" to "Na" so it can be used in class names.
        event_type = event_type.replace("n/a", "Na")
        # Split the event_type string using the dataset-specific splitter (may be "None").
        event_type_parts = event_type.split(splitter)
        # If splitting yields more than one part, we infer a parent-child structure like Parent:Child or Parent.Child.
        if len(event_type_parts) > 1:
            # Parent name: remove "-" and ".", convert "." to "_" to make it identifier-friendly.
            parent_event_name = event_type_parts[0].replace("-", "").replace(".", "_")
            # CASIE wants the parent to be TitleCase parent (like: "vulnerability" → "Vulnerability").
            if(dataset_name=="casie"):
                parent_event_name = parent_event_name.title()
            # Child event name: join remaining parts with "_", again remove "-" and "." then use "_" instead.
            event_name = "_".join(event_type_parts[1:]).replace("-", "").replace(".", "_")
            # Special handling for RAMS: its cleaned class format differs (Parent_Child(Event))
            if(dataset_name=="rams"):
                new_event_type = f"{parent_event_name}_{event_name}(Event)"
            else:
                # Default: append "Event" to the parent, and format as Child(ParentEvent)
                parent_event_name = parent_event_name + "Event"
                new_event_type = f"{event_name}({parent_event_name})"
            # Store the cleaned event type → attributes (roles)
            cleaned_schema[new_event_type] = attributes
            # add the event type to the mapper (original → cleaned)
            if event_type not in event_mapper:
                event_mapper[event_type] = new_event_type
        else:
            # If there was no splitter (or only one part), treat the whole event_type as a leaf class under (Event).
            original_event_type = event_type + ""  # Preserve the original exact string for mapping.
            # Replace "-" and "." to get a Python identifier-friendly class name, then append "(Event)".
            event_type = event_type.replace("-", "").replace(".", "_") + "(Event)"
            # Special casing for SPEED: TitleCase the class name: like "life_die(Event)" → "Life_Die(Event)"
            if(dataset_name=="speed"):
                event_type = event_type.title()
            # Record cleaned event type → attributes
            cleaned_schema[event_type] = attributes
            # add the event type to the mapper (original → cleaned)
            if event_type not in event_mapper:
                event_mapper[original_event_type] = event_type

    # Return both the cleaned schema for this dataset and the mapping from original names → cleaned names.
    return cleaned_schema, event_mapper

# This function derives a per-dataset schema (event types → argument roles) from the raw JSON data examples.
# It scans each JSON example, looks at event_mentions, collects roles, and ensures 'mention' is included.
# What it does:
# makes a dict cur_schema mapping raw event_type → set of roles
# adds each argument role (lowercased, - → _)
# ensures "mention" is present for every event type
# converts sets to lists at the end
# Order in the lists can vary (they came from Python sets).
############# Example: ###############
# {
#   "Conflict:Attack": ["attacker", "target", "place", "mention"],
#   "Contact:Meet":    ["entity", "place", "time", "mention"]
# }

def process_dataset(dataset):
    # event_type → set of attributes (roles plus 'mention')
    cur_schema = {}
    # Loop through each JSON object (one example) in the dataset list.
    for jsn in dataset:
        # Each example is expected to have "event_mentions": a list of event dicts.
        event_mentions = jsn["event_mentions"]
        # Iterate all event mentions in this example.
        for event in event_mentions:
            # Raw event type string as found in the data
            event_type = event["event_type"] 
            if event_type not in cur_schema:
                # Initialize a set to accumulate roles for this event type
                cur_schema[event_type] = set()  
            # get the attributes
            # arguments = [x.replace("-", "_") for x in event["arguments"]]
            # For each argument in the event mention, normalize the role name (lowercase, "-" → "_") and add to set.
            for argument in event["arguments"]:
                role = argument["role"].lower().replace("-", "_")
                cur_schema[event_type].add(role)
            # Ensure "mention" role (event trigger) is always present.
            cur_schema[event_type].add("mention")
    #convert the set to a list
    # Finalize schema: convert role sets → lists (JSON-serializable and order-agnostic)
    for event_type in cur_schema:
        cur_schema[event_type] = list(cur_schema[event_type])
    return cur_schema

# This function emits Python class definitions (as a .py file) from a cleaned schema dict.
# It writes either per-dataset definitions (dataset_name provided) or an "all_ee" combined file.
def generate_python_definitions(schema_address, dataset_name=None):
    # Decide the filename prefix: 'all_ee' if generating global defs, else dataset-specific.
    if(dataset_name is None):
        ddf = "all_ee"
    else:
        ddf = dataset_name
    # Header string placed at the top of the generated Python file. It imports dataclasses and types.
    header="""from dataclasses import dataclass
from typing import List, Optional
from utils_typing import Entity, Event, Relation, dataclass


"""
    # Will accumulate the entire Python file content as a single string.
    dump_string = ""
    # Track unique parent classes (ConflictEvent) to generate their stubs.
    parent_event_classes = set()

    # Iterate over cleaned schema: keys are "Child(ParentEvent)" class names; values are lists of attributes.
    for event_type, attributes in schema_address.items():
        # First we need to get the exact name of the event type and the parent event type. The format is EventType(ParentEventType)
        # Split at '(' to separate "Child" from "ParentEvent)"
        event_parts = event_type.split("(")
        # "Child" (class name without parent)           
        event_name = event_parts[0]
        # "ParentEvent" without trailing ')'          
        parent_event_name = event_parts[1].replace(")", "")  
        # Remember this parent so we can generate an empty base class
        parent_event_classes.add(parent_event_name)   

        # Start writing a dataclass for the event_type (e.g., Attack(ConflictEvent)).
        dump_string += f"@dataclass\n"
        dump_string += f"class {event_type}:\n"
        # Build an __init__ signature with a 'mention' (Optional[str]) plus Optional[List] for each attribute.
        dump_string += f"    def __init__(self, mention: Optional[str] = None, "
        for attribute in attributes:
            if(attribute == "mention"):
                continue
            dump_string += f"{attribute}: Optional[List] = None, "
        # Remove trailing comma+space, close signature, and start body.
        dump_string = dump_string[:-2] + "):\n"
        # Initialize 'mention' to [] if None (note: type annotation says Optional[str], but stores [] by default here).
        dump_string += f"        self.mention = mention if mention is not None else []\n"
        # Initialize each attribute to the provided value or [] if None.
        for attribute in attributes:
            if(attribute == "mention"):
                continue
            dump_string += f"        self.{attribute} = {attribute} if {attribute} is not None else []\n"
        # Implement __repr__ to get a readable printable representation of the object (e.g., Attack(mention='...', arg=...)).
        dump_string += f"    def __repr__(self):\n"
        dump_string += f"        return f\"{event_name}(mention='{{self.mention}}', " 
        for attribute in attributes:
            if(attribute == "mention"):
                continue
            dump_string += f"{attribute}={{self.{attribute}}}, "
        # Trim trailing comma+space and close the format string with a closing parenthesis.
        dump_string = dump_string[:-2] + ")\"\n"
        dump_string += f"\n"

    # Now we need to create the parent event classes
    # Append parent event classes to the beginning of the dump string
    # For each unique parent event class encountered (e.g., ConflictEvent), create a minimal @dataclass stub.
    for parent_event_class in parent_event_classes:
        dump_string = f"@dataclass\nclass {parent_event_class}:\n    pass\n\n" + dump_string

    # now we need to create the parent event classes
    # Prepend the header imports to the top of the file content.
    dump_string = header + dump_string
    # now we need to create the parent event classes
    # Finally, write the accumulated Python code to disk under python_event_defs/{ddf}_definitions_new.py
    with open(f"./python_event_defs/{ddf}_definitions_new.py", "w") as f:
        f.write(dump_string)

        
# This writes an "init prompt" file: simple @dataclass skeletons for each event type and its attributes, intended to be used as initial prompt text for LLMs (no __init__/__repr__, just fields).
def create_init_prompt(dataset, schema):
    """
    Saves dictionary in the format:
    for each event type, create a class with the name of the event type and the attributes as the class variables.
    @dataclass
    class Spread(Event):
        mention: str
        information_source: List
        population: List
        disease: List
        value: List
        trend: List
        place: List
        time: List
    """
    # Will accumulate the class skeletons as a text buffer.
    dump_string = ""  

    # Iterate over event types and their attributes to generate @dataclass skeletons.
    for event_type, attributes in schema.items():
        dump_string += f"@dataclass\n"
        dump_string += f"class {event_type}:\n"
        # make sure always starts with mention
        dump_string += f"    mention: str\n"
        # remove mention from the attributes
        attributes = [attribute for attribute in attributes if attribute != "mention"]
        for attribute in attributes:
            dump_string += f"    {attribute}: List\n"
        dump_string += f"\n"

    # Ensure the output directory exists (./init_prompts).
    os.makedirs(os.path.join(".", "init_prompts"), exist_ok=True)
    # Write the prompt skeletons into init_prompts/{dataset}.txt
    with open(os.path.join(".", "init_prompts", dataset + ".txt"), "w") as f:
        f.write(dump_string)

    
def main():
    args = parser.parse_args()
    dataset_folder = args.dataset_folder

    # Accumulators across *all* datasets under dataset_folder: 
    # full_schema: union of all dataset schemas
    # full_mapper: per-dataset mapping dicts
    full_schema, full_mapper = {}, {}

    # Sanity check: the dataset root folder must exist.
    if not os.path.exists(dataset_folder):
        print(f"Error: The dataset folder '{dataset_folder}' does not exist.")
        sys.exit(1)

    # 1. Mapper dictionary creation: contains per dataset event name mapper:

    # List all immediate children of dataset_folder (expected to be dataset directories like "ace05-en", "maven".).
    directories = glob(os.path.join(dataset_folder, "*"))

    # Iterate each dataset directory with tqdm.
    for directory in tqdm(directories, desc="Processing directories", unit="directory"):
        dataset_name = os.path.basename(directory)  # like "ace05-en"
        # Mapping for this dataset: original event names → cleaned class names
        dataset_mapper = {}
        # Schema for this dataset only: cleaned event class → set of attributes
        dataset_full_schema = {}

        # Validate having a directory.
        if not os.path.isdir(directory):
            print(f"Error: The path '{directory}' is not a directory.")
            sys.exit(1)

        # Log which dataset is being processed.
        print(f"Processing directory: {directory}")

        # Find split subdirectories (like, "split1", "split2", ...).
        split_dirs = glob(os.path.join(directory, "split*"))
        for split_dir in split_dirs:
            # Validate each split_dir.
            if not os.path.isdir(split_dir):
                print(f"Error: The path '{split_dir}' is not a directory.")
                sys.exit(1)
            # For each split, collect all JSON files (train.json, dev.json, test.json).
            files = glob(os.path.join(split_dir, "*.json"))
            for file in files:
                # Open each JSON file: each line is expected to be a JSON object → load all lines into a list.
                with open(file, "r") as f:
                    data = [json.loads(x) for x in f.readlines()]
                    ############# Example: ###############
                    # {"event_mentions": [
                    #     {"event_type": "Conflict:Attack",
                    #     "arguments": [{"role":"Attacker"}, {"role":"Target"}, {"role":"Place"}]},
                    #     {"event_type": "Contact:Meet",
                    #     "arguments": [{"role":"Entity"}, {"role":"Place"}]}
                    # ]}
                    # {"event_mentions": [
                    #     {"event_type": "Conflict:Attack",
                    #     "arguments": [{"role":"Attacker"}, {"role":"Target"}]},
                    #     {"event_type": "Contact:Meet",
                    #     "arguments": [{"role":"Entity"}, {"role":"Time"}]}
                    # ]}

                    # Build a raw event_type → attributes schema from the data (sets of roles + 'mention').
                    dataset_schema = process_dataset(data)
                    ############# Example: ###############
                    # {
                    #   "Conflict:Attack": ["attacker", "target", "place", "mention"],
                    #   "Contact:Meet":    ["entity", "place", "time", "mention"]
                    # }

                    # Clean the schema into Python class names using dataset-specific splitting rules,
                    # Mapping from original names → cleaned names.
                    dataset_schema, event_mapper = clean_schema(dataset_schema, dataset_name=os.path.basename(directory))
                    ############# Example: ###############
                    # cleaned_schema becomes:
                    # {
                    #   "Attack(ConflictEvent)": ["attacker", "target", "place", "mention"],
                    #   "Meet(ContactEvent)":    ["entity", "place", "time", "mention"]
                    # }
                    # event_mapper (original → cleaned) is:
                    # {
                    #   "Conflict:Attack": "Attack(ConflictEvent)",
                    #   "Contact:Meet":    "Meet(ContactEvent)"
                    # }

                    # update the dataset mapper
                    # Merge this split's mapping into dataset-level mapping (without overwriting existing keys).
                    for event_type, new_event_type in event_mapper.items():
                        if event_type not in dataset_mapper:
                            dataset_mapper[event_type] = new_event_type

                    # Merge this split's cleaned schema into the global full_schema accumulator (across datasets).
                    for event_type in dataset_schema:
                        if event_type not in full_schema:
                            full_schema[event_type] = set()
                        attributes = dataset_schema[event_type]
                        for attribute in attributes:
                            full_schema[event_type].add(attribute)

                    # add the dataset schema to dataset_full_schema
                    # Also merge into the per-dataset schema accumulator (across splits for the same dataset).
                    for event_type in dataset_schema:
                        if event_type not in dataset_full_schema:
                            dataset_full_schema[event_type] = set()
                        attributes = dataset_schema[event_type]
                        for attribute in attributes:
                            dataset_full_schema[event_type].add(attribute)

        # After processing all splits, record the dataset-level mapper under full_mapper.
        full_mapper[dataset_name] = dataset_mapper

        # convert the set to a list
        # Convert per-dataset attribute sets → lists for JSON-compatibility output.
        for event_type in dataset_full_schema:
            dataset_full_schema[event_type] = list(dataset_full_schema[event_type])

        # Write an init prompt file for this dataset (class skeletons) for prompting LLMs.
        create_init_prompt(dataset_name, dataset_full_schema)
        ############# Example: ###############
        # This writes init_prompts/ace05-en.txt with minimal @dataclass skeletons for prompting LLMs (no __init__ / __repr__).
        # @dataclass
        # class Attack(ConflictEvent):
        #     mention: str
        #     attacker: List
        #     target: List
        #     place: List
        # @dataclass
        # class Meet(ContactEvent):
        #     mention: str
        #     entity: List
        #     place: List
        #     time: List

        # Generate Python class definition file for this dataset under python_event_defs/{dataset}_definitions_new.py, runnable dataclasses with __init__ and __repr__, plus parent stubs.
        generate_python_definitions(dataset_full_schema, dataset_name)
        ############# Example: ###############
        # This writes a **runnable** Python module that injects parent base classes it saw (like: ConflictEvent, ContactEvent) and defines each child class with an __init__ and __repr__

    # After all datasets are processed, convert the global full_schema attribute sets → lists.
    for event_type in full_schema:
        full_schema[event_type] = list(full_schema[event_type])

    # Write the global combined schema (across all datasets) to schema.json in the current directory.
    with open(os.path.join(".", "schema.json"), "w") as f:
        json.dump(full_schema, f, indent=4)

    # Write the global mapper (dataset_name → per-dataset original→cleaned maps) to mapper.json.
    with open(os.path.join(".", "mapper.json"), "w") as f:
        json.dump(full_mapper, f, indent=4)

    # Workflow completed successfully.
    print("Schema and Mapper generated successfully.")

    # Generate an "all_ee" Python definitions file from the global schema.
    generate_python_definitions(full_schema)

    # Workflow completed successfully.
    print("All event definitions generated successfully.")
             
if __name__ == "__main__":
    main()
