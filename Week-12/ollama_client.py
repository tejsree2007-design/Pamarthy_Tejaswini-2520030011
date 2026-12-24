import requests
from . import config


def check_connection():
    try:
        response = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=10)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Cannot reach Ollama. Start the Ollama application and check that "
            f"{config.OLLAMA_HOST} is available. Details: {exc}"
        ) from exc
    models = response.json().get("models", [])
    names = [item.get("name", "") for item in models]
    if not names:
        raise RuntimeError("Ollama is running, but no models are installed. Run: ollama pull llama3.2")
    # Accept an exact model name or the same model name without the :latest tag.
    requested = config.OLLAMA_MODEL
    match = next((n for n in names if n == requested), None)
    if match is None and requested.endswith(":latest"):
        match = next((n for n in names if n == requested[:-7]), None)
    if match is None:
        raise RuntimeError(
            f"Model '{requested}' was not found. Installed models: {', '.join(names)}. "
            "Set OLLAMA_MODEL to an exact name shown by `ollama list`."
        )
    return match


def generate(model, prompt, temperature, top_p):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": config.MAX_OUTPUT_TOKENS,
        },
    }
    response = requests.post(
        f"{config.OLLAMA_HOST}/api/generate",
        json=payload,
        timeout=config.OLLAMA_TIMEOUT,
    )
    response.raise_for_status()
    data = response.json()
    return {
        "output": (data.get("response") or "").strip(),
        "input_tokens": data.get("prompt_eval_count", ""),
        "output_tokens": data.get("eval_count", ""),
        "total_duration_ns": data.get("total_duration", ""),
        "load_duration_ns": data.get("load_duration", ""),
        "prompt_eval_duration_ns": data.get("prompt_eval_duration", ""),
        "eval_duration_ns": data.get("eval_duration", ""),
    }
