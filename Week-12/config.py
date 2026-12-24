import os

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:latest")
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "300"))
MAX_OUTPUT_TOKENS = 350
REPEATS = 2
TEMPERATURES = [0.2, 0.7, 1.0]
TOP_P_VALUES = [0.8, 0.9, 1.0]
PROMPTS = [
    "Explain object-oriented programming using a simple real-world example.",
    "Explain why database normalization is important, with a small example.",
    "Compare supervised learning and unsupervised learning with examples.",
]
