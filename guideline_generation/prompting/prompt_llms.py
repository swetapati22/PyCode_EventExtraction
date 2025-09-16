# guideline_generation/prompting/prompt_llms.py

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
parser = argparse.ArgumentParser()  # Create a command-line argument parser
parser.add_argument("-l", "--llm", help="Model key (e.g., gpt-4o)", default="gpt-4o")  # Choose logical model key
parser.add_argument(
    "-i", "--prompt_dir",
    help="Base directory where prompt .txt files live",
    # default to guideline_generation/Dataset/prompts (works no matter where you run from)
    default=str(Path(__file__).resolve().parent.parent / "Dataset" / "prompts")  # Resolve default prompts root
)
parser.add_argument("-t", "--temperature", type=float, default=0)  # Sampling temperature for generation
parser.add_argument("-mxt", "--max_tokens", dest="max_tokens", type=int, default=4096)  # Max tokens returned by the API
parser.add_argument("-p", "--top_p", type=float, default=0.7)  # Nucleus sampling parameter
parser.add_argument("-f", "--freq_pen", type=float, default=0.0)  # Frequency penalty (discourage repetition)
parser.add_argument("-n", "--pres_pen", type=float, default=0.0)  # Presence penalty (encourage new topics)
parser.add_argument(
    "-o", "--out_dir",
    default=str(Path(__file__).resolve().parent.parent / "Dataset" / "annotation_guidelines"),  # Default output root
    help="Base output dir for guideline JSONs (writes to <out_dir>/<dataset>/<variant>/)"
)
parser.add_argument("-d", "--dataset_name", default="richere-en")  # Dataset slug (e.g., ace05-en, richere-en)

# Which prompt subset to send (maps to prompts/<dataset>/<mode>)
parser.add_argument(
    "--mode",
    choices=["P", "PN", "PS", "ALL"],  # Supported prompt suites
    default="P",
    help="Which prompt set to send to the LLM (maps to prompts/<dataset>/<mode>). Use ALL to run P, PN, PS."
)

# Output subfolder under annotation_guidelines
parser.add_argument(
    "--variant",
    default=None,  # If omitted, will be inferred from mode
    help="Output subfolder name; default inferred from mode: guidelineP|guidelinePN|guidelinePS. For ALL, each mode uses its own."
)

# Provider selection
parser.add_argument(
    "--provider",
    choices=["auto", "openai", "azure"],  # Pick OpenAI, Azure, or auto-detect from env
    default="auto",
    help="LLM provider: 'openai' (plain OpenAI), 'azure' (Azure OpenAI), or 'auto' (infer from env)"
)

# ------------------------------
# Model maps (extend if needed)
# ------------------------------
OPENAI_MODEL_MAP = {
    "gpt-4o": "gpt-4o-2024-05-13",  # Map friendly key to concrete OpenAI model version
}
AZURE_MODEL_MAP = {
    # For Azure, value must be your *deployment name*
    "gpt-4o": "gpt-4o-2024-05-13",  # Map friendly key to Azure deployment name
}
AZURE_DEFAULT_API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-04-01-preview")  # Default Azure API version

# ------------------------------
# Helpers
# ------------------------------
def _infer_provider(cli_choice: str) -> str:
    """Decide which provider to use: honor CLI choice unless 'auto', then infer from env vars."""
    if cli_choice != "auto":  # If user explicitly selected a provider, use it
        return cli_choice
    if os.environ.get("AZURE_OPENAI_ENDPOINT"):  # If Azure endpoint is configured, prefer Azure
        return "azure"
    return "openai"  # Otherwise default to OpenAI

def _ensure_key(env_var: str) -> str:
    """Fetch API key from environment or interactively prompt and stash it in the environment for this session."""
    val = os.environ.get(env_var)  # Check environment for the key
    if not val:  # If missing, prompt securely
        val = getpass.getpass(prompt=f"Enter your {env_var}: ")
        os.environ[env_var] = val  # Save it so subsequent calls don't re-prompt
    return val  # Return the key value

def build_client(provider: str):
    """
    Instantiate an SDK client for the chosen provider and return (client, is_azure).
    """
    if provider == "azure":  # Azure branch
        if AzureClient is None:  # Guard against missing SDK
            raise RuntimeError("Azure OpenAI SDK client not available. Please update the 'openai' package.")
        api_key = _ensure_key("AZURE_OPENAI_API_KEY")  # Ensure Azure API key exists
        endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")  # Resolve endpoint
        if not endpoint:  # If not set, ask user
            endpoint = input("Enter your AZURE_OPENAI_ENDPOINT (https://<resource>.openai.azure.com/): ").strip()
            os.environ["AZURE_OPENAI_ENDPOINT"] = endpoint  # Persist to env var
        api_version = os.environ.get("AZURE_OPENAI_API_VERSION", AZURE_DEFAULT_API_VERSION)  # API version
        client = AzureClient(api_key=api_key, azure_endpoint=endpoint, api_version=api_version)  # Build client
        return client, True  # Flag True indicates Azure

    # openai
    if OpenAIClient is None:  # Guard against missing SDK
        raise RuntimeError("OpenAI SDK client not available. Please update the 'openai' package.")
    key = _ensure_key("OPENAI_API_KEY")  # Ensure OpenAI API key exists
    client = OpenAIClient(api_key=key)  # Instantiate the OpenAI client
    return client, False  # Non-Azure provider flag

def _model_name(llm_key: str, is_azure: bool) -> str:
    """Translate a friendly model key to the provider-specific model/deployment name."""
    if is_azure:  # Use Azure mapping if applicable
        return AZURE_MODEL_MAP.get(llm_key, llm_key)
    return OPENAI_MODEL_MAP.get(llm_key, llm_key)  # Otherwise use OpenAI mapping

# ------------------------------
# Parsing & Response (no ontology)
# ------------------------------
@backoff.on_exception(backoff.expo, RETRY_EXC, max_tries=5)  # Auto-retry parsing on transient errors
def parse_response(response_text, event_name):
    """
    Parse the model's response without any external ontology:
    - Use "Event Definition" as description
    - Use "Arguments Definitions" as attributes
    - Force 'mention' first with fixed text
    """
    data = response_text if isinstance(response_text, dict) else ast.literal_eval(response_text)  # Convert string to dict if needed
    event_name = event_name.replace("prompt_", "").strip()  # Normalize key by stripping the 'prompt_' prefix

    # Always put mention first
    attributes = {"mention": "The text span that triggers the event."}  # Ensure canonical 'mention' guideline exists at top

    # Add model-provided arguments (skip any 'mention' it might include)
    for k, v in (data.get("Arguments Definitions", {}) or {}).items():  # Iterate provided argument definitions
        if k.lower() == "mention":  # Ignore model's own 'mention' to keep canonical one
            continue
        attributes[k] = v  # Append remaining attributes in the given order

    return {
        event_name: {"description": data.get("Event Definition", "")},  # Store event definition text
        "attributes": attributes  # Store merged/normalized attributes
    }

def extract_largest_json_block(text: str) -> str:
    """Extract the largest fenced JSON block (```json ... ```); fallback to text with code fences removed."""
    pattern = re.compile(r'json\n\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}\n', re.DOTALL)  # Regex to capture nested JSON in code fences
    matches = pattern.findall(text)  # Find all candidate blocks
    matches = [m.strip('json\n').strip('\n') for m in matches]  # Strip leading 'json\n' and trailing newline
    if matches:  # If any fenced JSON block found
        return max(matches, key=len)  # Return the longest one (heuristic for the "main" JSON)
    return text.replace("```", "").replace("json", "")  # Otherwise, remove fences/tokens and return raw text

def get_response(client, model_name, prompt, args, event_name, dataset_name):
    """Send a single prompt, log prompt/response, parse JSON, and write normalized guideline JSON to disk."""
    print("-*" * 50)  # Visual separator
    print(prompt)  # Echo the prompt for transparency/debugging
    log_key = os.path.split(event_name)[-1].replace(".txt", "")  # Use filename stem as log key

    retries = 3  # Max API retry attempts
    delay = 20  # Base delay between requests (seconds)
    cooldown_period = 60  # Initial cooldown on error or after batches
    batch_size = 5  # After every N calls, enforce cooldown
    token_limit = 50000  # Soft token usage threshold per loop to avoid rate limiting
    total_tokens_used = 0  # Track cumulative prompt token estimate

    for attempt in range(retries):  # Retry loop
        try:
            prompt_tokens = len(prompt.split())  # Rough token estimate (whitespace split)
            total_tokens_used += prompt_tokens  # Update cumulative token count
            if total_tokens_used > token_limit:  # If we exceeded threshold, cooldown and reset
                print(f"Token usage approaching limit ({total_tokens_used}/{token_limit}). Cooldown...")
                time.sleep(cooldown_period)
                total_tokens_used = 0

            resp = client.chat.completions.create(  # Call chat completion endpoint
                model=model_name,  # Provider-specific model name or Azure deployment
                messages=[{"role": "user", "content": prompt}],  # Single-turn user message containing the prompt
                temperature=args.temperature,  # Decoding parameters from CLI
                max_tokens=args.max_tokens,
                top_p=args.top_p,
                frequency_penalty=args.freq_pen,
                presence_penalty=args.pres_pen,
            )
            response_text = resp.choices[0].message.content  # Extract assistant's text content

            # Logs
            os.makedirs(f"./logs/{dataset_name}/{args.variant}", exist_ok=True)  # Ensure log directory structure exists
            with open(f"./logs/{dataset_name}/{args.variant}/{log_key}.json", "w", encoding="utf-8") as f:  # Write prompt+response log
                json.dump({"Prompt": prompt, "Response": response_text}, f, indent=4, ensure_ascii=False)

            largest_json = extract_largest_json_block(response_text)  # Try to isolate the main JSON blob from the response

            print("--" * 50)  # Visual separator
            print(largest_json)  # Print extracted JSON blob for visibility
            print("-*" * 50)  # Visual separator

            # Save parsed response
            os.makedirs(f"{args.out_dir}", exist_ok=True)  # Ensure the base output directory exists
            event_key = log_key.replace("prompt_", "")  # Normalize event filename stem
            parsed = parse_response(largest_json, event_key)  # Convert model JSON to target schema
            with open(os.path.join(args.out_dir, f"{event_key}.json"), "w", encoding="utf-8") as f:  # Persist per-event guideline JSON
                json.dump(parsed, f, indent=4, ensure_ascii=False)

            if (attempt + 1) % batch_size == 0:  # After every batch, add a cooldown to be gentle with rate limits
                print(f"Processed {batch_size} requests. Batch cooldown...")
                time.sleep(cooldown_period)

            time.sleep(delay)  # Gentle delay after each successful request
            return largest_json  # Return extracted JSON to caller

        except Exception as e:  # Catch transient/other errors
            print(f"[WARN] API error: {e}. Retrying in {cooldown_period} seconds... (Attempt {attempt + 1}/{retries})")  # Diagnostic
            time.sleep(cooldown_period)  # Wait before retrying
            cooldown_period = min(cooldown_period * 2, 600)  # Exponential backoff capped at 10 minutes

    raise RuntimeError(f"Failed to get response for {event_name} after {retries} retries.")  # Give up after retries

# ------------------------------
# Runner (per-mode)
# ------------------------------
def run_for_mode(args, client, model_name, dataset_name, mode):
    """Run one suite (P/PN/PS): read prompts, skip already-done outputs, call API, and write guideline JSONs."""
    # infer variant for this mode
    mode2variant = {"P": "guidelineP", "PN": "guidelinePN", "PS": "guidelinePS"}  # Map prompt mode to output folder name
    variant = args.variant or mode2variant.get(mode, mode)  # Allow manual override, else infer

    # compute out_dir for this mode
    out_dir = os.path.join(args.out_dir, dataset_name, variant)  # Compose output directory path
    os.makedirs(out_dir, exist_ok=True)  # Ensure directory exists

    # read prompts for this mode
    prompt_files = glob(os.path.join(args.prompt_dir, dataset_name, mode, "*.txt"))  # Collect all prompt files for this mode
    if not prompt_files:  # If no prompts found, guide user what to run
        raise FileNotFoundError(
            f"No prompts found at {args.prompt_dir}/{dataset_name}/{mode}. "
            f"Run create_prompts.py first or pass --prompt_dir to the correct folder."
        )

    # skip already-generated
    existing_files = [  # Get all event keys already generated (without .json extension)
        os.path.splitext(os.path.basename(ff))[0]
        for ff in glob(os.path.join(out_dir, "*.json"))
    ]
    remaining = [pf for pf in prompt_files  # Filter prompts to those not yet generated
                 if os.path.split(pf)[-1].replace("prompt_", "").replace(".txt", "") not in existing_files]

    print(f"[{mode}] Found {len(existing_files)} existing, {len(remaining)} to generate.")  # Progress summary

    # run
    for prompt_file in tqdm(remaining, total=len(remaining), desc=f"Prompting ({mode}) ..."):  # Iterate with progress bar
        with open(prompt_file, encoding="utf-8") as f:  # Read the prompt text from file
            prompt = f.read()
        get_response(  # Send to LLM and persist outputs
            client=client,
            model_name=model_name,
            prompt=prompt,
            args=argparse.Namespace(**{**vars(args), "variant": variant, "out_dir": out_dir}),  # Pass resolved variant/out_dir
            event_name=prompt_file,
            dataset_name=dataset_name,
        )
        time.sleep(2)  # Small pause between requests

# ------------------------------
# Main
# ------------------------------
if __name__ == "__main__":  
    args = parser.parse_args()
    dataset_name = args.dataset_name

    # Build client (OpenAI or Azure)
    provider = _infer_provider(args.provider)  # Resolve provider (openai/azure) from CLI/env
    client, is_azure = build_client(provider)  # Instantiate the appropriate client
    model_name = _model_name(args.llm, is_azure)  # Map logical model key to provider-specific name

    # Run all or single
    if args.mode == "ALL":  # If ALL requested, run P, PN, and PS sequentially
        for m in ["P", "PN", "PS"]:  # Deterministic order of modes
            run_for_mode(args, client, model_name, dataset_name, m)  # Execute one mode
    else:
        run_for_mode(args, client, model_name, dataset_name, args.mode)  # Execute the requested single mode
