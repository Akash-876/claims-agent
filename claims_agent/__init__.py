# Load OPENAI_API_KEY (and optional CLAIMS_MODEL) from a .env file in the project folder, if present.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv not installed: fall back to normal environment variables
    pass
