import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

CONFIDENCE_THRESHOLD = 0.80
DEFAULT_MAX_BUDGET_USD = 0.05

MODELS = {
    # Easy Tier: Groq LPU
    "easy": "groq/openai/gpt-oss-20b",
    "small": "groq/openai/gpt-oss-20b",

    # Moderate Tier: Google Gemini Flash-Lite
    "moderate": "gemini/gemini-3.5-flash-lite",
    "medium": "gemini/gemini-3.5-flash-lite",

    # High-Risk Tier / Escalation: Groq 120B
    "high_risk": "groq/openai/gpt-oss-120b",
    "large": "groq/openai/gpt-oss-120b",

    # Quality Auditor / LLM-as-a-Judge
    "verifier": "gemini/gemini-3.5-flash-lite",

    # Multimodal Specialists
    "vision": "gemini/gemini-3.5-flash-lite",
    "audio": "groq/whisper-large-v3-turbo",
}
