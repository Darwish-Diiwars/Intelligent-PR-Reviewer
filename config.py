import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

PROMPT_VERSION = "v1"
MAX_DIFF_CHARS = int(os.getenv("MAX_DIFF_CHARS", "24000"))
TOP_K_CHUNKS = int(os.getenv("TOP_K_CHUNKS", "4"))
