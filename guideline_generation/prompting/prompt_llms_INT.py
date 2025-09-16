# prompting/prompt_llms_INT.py

from glob import glob
from tqdm import tqdm
import argparse
import backoff
import getpass
import json
import ast
import os
import re
import time
from pathlib import Path

# Try to import both SDK client classes. We'll pick at runtime.
try:
    from openai import OpenAI as OpenAIClient  # plain OpenAI
except Exception:
    OpenAIClient = None

try:
    from openai import AzureOpenAI as AzureClient  # Azure OpenAI
except Exception:
    AzureClient = None

# Error type for backoff (be permissive if SDK differs)
try:
    from openai import OpenAIError
    RETRY_EXC = (OpenAIError, IOError)
except Exception:
    RETRY_EXC = (Exception, IOError)

# ------------------------------
# CLI
# ------------------------------
parser = argparse.ArgumentParser()  # Build a command-line interface parser
parser.add_argument("-l", "--llm", help="Model key (e.g., gpt-4o)", default="gpt-4o")  # Select logical model key
parser.add_argument(  # Root directory where text prompts are stored
    "-i", "--prompt_dir",
    help="Base directory where prompt .txt files live",
    default=str(Path(__file__).resolve().parent.parent / "Dataset" / "prompts")
)
parser.add_argument("-t", "--temperature", type=float, default=0)  # Decoding temperature (0 = deterministic)
parser.add_argument("-mxt", "--max_tokens", dest="max_tokens", type=int, default=4096)  # Max tokens in each completion
parser.add_argument("-p", "--top_p", type=float, default=0.7)  # Nucleus sampling parameter
parser.add_argument("-f", "--freq_pen", type=float, default=0.0)  # Frequency penalty
parser.add_argument("-n", "--pres_pen", type=float, default=0.0)  # Presence penalty
parser.add_argument(  # Base output directory; per-dataset/variant subfolders get created inside this
    "-o", "--out_dir",
    default=str(Path(__file__).resolve().parent.parent / "Dataset" / "annotation_guidelines"),
    help="Base output dir for guideline JSONs (writes to <out_dir>/<dataset>/<variant>/)"
)
parser.add_argument("-d", "--dataset_name", required=True)

# INT-only modes
parser.add_argument(  # Choose which INT prompt set(s) to run
    "--mode",
    choices=["PN-INT", "PS-INT", "ALL-INT"],
    required=True,
    help="Which INT prompt set to send (maps to prompts/<dataset>/<mode>). Use ALL-INT to run PN-INT and PS-INT."
)

# Output subfolder under annotation_guidelines
parser.add_argument(  # Optional override for output variant folder name
    "--variant",
    default=None,
    help="Override output subfolder name; defaults to guidelinePN-INT | guidelinePS-INT (per mode)."
)

# Provider selection
parser.add_argument(  # Choose LLM provider or infer from environment
    "--provider",
    choices=["auto", "openai", "azure"],
    default="auto",
    help="LLM provider: 'openai' (plain OpenAI), 'azure' (Azure OpenAI), or 'auto' (infer from env)"
)

# ------------------------------
# Model maps (extend if needed)
# ------------------------------
OPENAI_MODEL_MAP = {  # Map logical model keys to actual OpenAI model names
    "gpt-4o": "gpt-4o-2024-05-13",
}
AZURE_MODEL_MAP = {  # Map logical model keys to Azure deployment names (must match your Azure resource)
    # For Azure, value must be your *deployment name*
    "gpt-4o": "gpt-4o-2024-05-13",
}
AZURE_DEFAULT_API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-04-01-preview")  # Default Azure API version

# ------------------------------
# Helpers
# ------------------------------
def _infer_provider(cli_choice: str) -> str:
    """Resolve provider: honor explicit CLI choice, otherwise infer Azure vs OpenAI from env."""
    if cli_choice != "auto":  # If user specified provider, use it
        return cli_choice
    if os.environ.get("AZURE_OPENAI_ENDPOINT"):  # If Azure endpoint is configured, prefer Azure
        return "azure"
    return "openai"  # Fallback to OpenAI

def _ensure_key(env_var: str) -> str:
    """Fetch an API key from env or prompt interactively if missing, then stash it in env for this run."""
    val = os.environ.get(env_var)  # Try env first
    if not val:  # If missing, ask the user securely
        val = getpass.getpass(prompt=f"Enter your {env_var}: ")
        os.environ[env_var] = val  # Cache in env for subsequent calls
    return val  # Return the key

def build_client(provider: str):
    """
    Instantiate and return an API client for the chosen provider.
    Returns a tuple: (client, is_azure: bool).
    """
    if provider == "azure":  # Azure OpenAI branch
        if AzureClient is None:  # SDK not available guard
            raise RuntimeError("Azure OpenAI SDK client not available. Please update the 'openai' package.")
        api_key = _ensure_key("AZURE_OPENAI_API_KEY")  # Ensure Azure API key
        endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")  # Try endpoint from env
        if not endpoint:  # If missing, prompt interactively
            endpoint = input("Enter your AZURE_OPENAI_ENDPOINT (https://<resource>.openai.azure.com/): ").strip()
            os.environ["AZURE_OPENAI_ENDPOINT"] = endpoint  # Persist to env
        api_version = os.environ.get("AZURE_OPENAI_API_VERSION", AZURE_DEFAULT_API_VERSION)  # Choose API version
        client = AzureClient(api_key=api_key, azure_endpoint=endpoint, api_version=api_version)  # Build client
        return client, True  # Indicate Azure client

    # openai
    if OpenAIClient is None:  # SDK not available guard
        raise RuntimeError("OpenAI SDK client not available. Please update the 'openai' package.")
    key = _ensure_key("OPENAI_API_KEY")  # Ensure OpenAI API key present
    client = OpenAIClient(api_key=key)  # Instantiate OpenAI client
    return client, False  # Indicate non-Azure (plain OpenAI)

def _model_name(llm_key: str, is_azure: bool) -> str:
    """Map a logical model key to provider-specific name/deployment."""
    if is_azure:  # Use Azure deployment mapping
        return AZURE_MODEL_MAP.get(llm_key, llm_key)
    return OPENAI_MODEL_MAP.get(llm_key, llm_key)  # Use OpenAI model mapping

def _strip_prompt_prefixes(basename: str) -> str:
    """
    Normalize a prompt filename stem by removing known prefixes.
    From 'adv_Attack(Event)' or 'prompt_Attack(Event)' → 'Attack(Event)'.
    """
    s = basename  # Start with given stem
    if s.startswith("prompt_"):  # Drop 'prompt_' if present
        s = s[len("prompt_"):]
    if s.startswith("adv_"):  # Drop 'adv_' if present
        s = s[len("adv_"):]
    return s  # Return normalized name

# ------------------------------
# Parsing & Response (INT)
# ------------------------------
@backoff.on_exception(backoff.expo, RETRY_EXC, max_tries=5)  # Retry on transient API errors with exponential backoff
def parse_response_INT(response_text, event_name):
    """
    Convert the model's INT response into the nested shape expected downstream:

      {
        "<EventType>": {
          "description": <str or list>,
          "attributes": { "mention": <str or list>, ... }
        }
      }
    """
    data = response_text if isinstance(response_text, dict) else ast.literal_eval(response_text)  # Parse JSON-ish text to dict
    event_name = _strip_prompt_prefixes(event_name).strip()  # Ensure event key is normalized (no adv_/prompt_)

    # Consolidated description (often a single string)
    description = data.get("Event Definition", "")  # Pull the event definition text (string or list)

    # Consolidated argument guidelines
    arg_defs = (data.get("Arguments Definitions", {}) or {})  # Extract arguments block (default to empty dict)
    attributes = {}  # Collect normalized attribute guidelines here
    # If model provided 'mention', keep it; otherwise default
    if "mention" in arg_defs and isinstance(arg_defs["mention"], (str, list)):  # Respect model-provided 'mention'
        attributes["mention"] = arg_defs["mention"]
    else:  # Otherwise seed with canonical description of 'mention'
        attributes["mention"] = "The text span that triggers the event."
    for k, v in arg_defs.items():  # Copy remaining attributes other than 'mention'
        if k.lower() == "mention":
            continue
        attributes[k] = v

    # <<< key change: nest attributes under the event >>>
    return {
        event_name: {  # Use normalized event name as the sole key
            "description": description,  # Store event definition
            "attributes": attributes     # Store argument/attribute guidelines (with mention guaranteed)
        }
    }

def extract_largest_json_block(text: str) -> str:
    """Pull the largest fenced ```json … ``` block; otherwise strip backticks and return remaining text."""
    # Grab the largest ```json ... ```-style block, or fall back to loose braces
    pattern = re.compile(r'json\n\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}\n', re.DOTALL)  # Regex to capture nested JSON code fences
    matches = pattern.findall(text)  # Find all fenced JSON blocks
    matches = [m.strip('json\n').strip('\n') for m in matches]  # Remove the leading 'json\n' and trailing newline
    if matches:  # If any fenced blocks found, choose the largest by length
        return max(matches, key=len)
    # Fallback: strip code fences & 'json' token
    return text.replace("```", "").replace("json", "")  # De-fence and return raw text

def get_response(client, model_name, prompt, args, event_name, dataset_name):
    """Send one INT prompt to the model, log prompt/response, parse and store JSON, with retry/cooldown control."""
    print("-*" * 50)  # Visual delimiter (pre-request)
    print(prompt)  # Print full prompt for debugging/traceability
    log_key = os.path.split(event_name)[-1].replace(".txt", "")  # Derive a concise log filename stem

    retries = 3  # Number of API retry attempts
    delay = 20  # Base delay between requests (seconds)
    cooldown_period = 60  # Initial cooldown between batches or on error
    batch_size = 5  # After this many calls, insert a batch cooldown
    token_limit = 50000  # Soft token usage limit before cooling down
    total_tokens_used = 0  # Track approximate token usage across calls

    for attempt in range(retries):  # Retry loop
        try:
            prompt_tokens = len(prompt.split())  # Naive token estimate by whitespace split
            total_tokens_used += prompt_tokens  # Accumulate usage
            if total_tokens_used > token_limit:  # If nearing limit, cooldown and reset counter
                print(f"Token usage approaching limit ({total_tokens_used}/{token_limit}). Cooldown...")
                time.sleep(cooldown_period)
                total_tokens_used = 0

            resp = client.chat.completions.create(  # Create a chat completion using given provider client
                model=model_name,  # Provider-specific model/deployment name
                messages=[{"role": "user", "content": prompt}],  # Single-turn user prompt
                temperature=args.temperature,  # Decoding params from CLI
                max_tokens=args.max_tokens,
                top_p=args.top_p,
                frequency_penalty=args.freq_pen,
                presence_penalty=args.pres_pen,
            )
            response_text = resp.choices[0].message.content  # Extract assistant message text

            # Logs
            os.makedirs(f"./logs/{dataset_name}/{args.variant}", exist_ok=True)  # Ensure logs directory exists
            with open(f"./logs/{dataset_name}/{args.variant}/{log_key}.json", "w", encoding="utf-8") as f:  # Persist prompt+response
                json.dump({"Prompt": prompt, "Response": response_text}, f, indent=4, ensure_ascii=False)

            largest_json = extract_largest_json_block(response_text)  # Try to isolate the JSON block from the response

            print("--" * 50)  # Visual delimiter (post-response)
            print(largest_json)  # Print the extracted JSON (or fallback text) for visibility
            print("-*" * 50)  # Visual delimiter

            # Save parsed response (legacy INT shape)
            os.makedirs(f"{args.out_dir}", exist_ok=True)  # Ensure base output dir exists
            event_key = _strip_prompt_prefixes(log_key)  # Normalize event file stem
            parsed = parse_response_INT(largest_json, event_key)  # Convert response JSON to desired nested format
            with open(os.path.join(args.out_dir, f"{event_key}.json"), "w", encoding="utf-8") as f:  # Write per-event JSON
                json.dump(parsed, f, indent=4, ensure_ascii=False)

            if (attempt + 1) % batch_size == 0:  # Periodic cooldown after a batch of requests
                print(f"Processed {batch_size} requests. Batch cooldown...")
                time.sleep(cooldown_period)

            time.sleep(delay)  # Gentle delay between requests to respect rate limits
            return largest_json  # Return extracted JSON/text for caller

        except Exception as e:  # Catch-all for API/network issues
            print(f"[WARN] API error: {e}. Retrying in {cooldown_period} seconds... (Attempt {attempt + 1}/{retries})")  # Diagnostic
            time.sleep(cooldown_period)  # Backoff wait
            cooldown_period = min(cooldown_period * 2, 600)  # Exponential backoff with an upper bound

    raise RuntimeError(f"Failed to get response for {event_name} after {retries} retries.")  # Exhausted retries

# ------------------------------
# Runner (INT-only)
# ------------------------------
def run_for_mode_INT(args, client, model_name, dataset_name, mode):
    """Drive a single INT mode: read prompts, skip existing outputs, call the model, and write JSONs."""
    # Output variant (annotation_guidelines) & prompt subdir (prompts)
    mode2variant = {  # Map mode to its output guidelines subfolder
        "PN-INT": "guidelinePN-INT",
        "PS-INT": "guidelinePS-INT",
    }
    mode2promptsub = {  # Map mode to its prompts subfolder
        "PN-INT": "PN-INT",
        "PS-INT": "PS-INT",
    }
    variant = args.variant or mode2variant.get(mode, mode)  # Allow override, else default to standard mapping
    prompt_subdir = mode2promptsub.get(mode, mode)  # Resolve which prompt directory to read from

    # compute out_dir for this mode
    out_dir = os.path.join(args.out_dir, dataset_name, variant)  # Compose output directory path
    os.makedirs(out_dir, exist_ok=True)  # Ensure output dir exists

    # read prompts for this mode
    prompt_files = glob(os.path.join(args.prompt_dir, dataset_name, prompt_subdir, "*.txt"))  # Collect all prompt files
    if not prompt_files:  # Guard: no prompts present
        raise FileNotFoundError(
            f"No prompts found at {args.prompt_dir}/{dataset_name}/{prompt_subdir}. "
            f"Run create_prompts_INT.py first or pass --prompt_dir."
        )

    # skip already-generated
    existing_files = [  # Build a set of already-produced guideline JSON basenames (without extension)
        os.path.splitext(os.path.basename(ff))[0]
        for ff in glob(os.path.join(out_dir, "*.json"))
    ]
    remaining = []  # Prompts that still need generation
    for pf in prompt_files:  # Iterate prompt files
        stem = os.path.splitext(os.path.basename(pf))[0]  # Extract filename stem (e.g., adv_Attack(...))
        event_key = _strip_prompt_prefixes(stem)  # Normalize to event type
        if event_key not in existing_files:  # Only queue if not already generated
            remaining.append(pf)

    print(f"[{mode}] Found {len(existing_files)} existing, {len(remaining)} to generate.")  # Progress summary

    # run
    for prompt_file in tqdm(remaining, total=len(remaining), desc=f"Prompting ({mode}) ..."):  # Iterate remaining prompts with progress bar
        with open(prompt_file, encoding="utf-8") as f:  # Read prompt text
            prompt = f.read()
        get_response(  # Call the LLM and write outputs
            client=client,
            model_name=model_name,
            prompt=prompt,
            args=argparse.Namespace(**{**vars(args), "variant": variant, "out_dir": out_dir}),  # Inject resolved variant/out_dir
            event_name=prompt_file,
            dataset_name=dataset_name,
        )
        time.sleep(2)  # Small inter-call delay

# ------------------------------
# Main
# ------------------------------
if __name__ == "__main__": 
    args = parser.parse_args()
    dataset_name = args.dataset_name

    # Build client (OpenAI or Azure)
    provider = _infer_provider(args.provider)  # Decide provider based on CLI/env
    client, is_azure = build_client(provider)  # Instantiate the correct client
    model_name = _model_name(args.llm, is_azure)  # Resolve provider-specific model name

    # INT suites
    if args.mode == "ALL-INT":  # Run both PN-INT and PS-INT suites
        for m in ["PN-INT", "PS-INT"]:
            run_for_mode_INT(args, client, model_name, dataset_name, m)  
    else:  # Single INT mode selected
        run_for_mode_INT(args, client, model_name, dataset_name, args.mode)  