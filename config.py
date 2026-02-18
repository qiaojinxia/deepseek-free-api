"""Configuration loader for the DeepSeek proxy service."""

import os
import yaml
from pathlib import Path

CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    """Load configuration from config.yaml, with environment variable overrides."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Allow environment variable overrides
    if os.getenv("DS_BEARER_TOKEN"):
        config["deepseek"]["bearer_token"] = os.getenv("DS_BEARER_TOKEN")
    if os.getenv("DS_SESSION_ID"):
        config["deepseek"]["cookies"]["ds_session_id"] = os.getenv("DS_SESSION_ID")
    if os.getenv("PROXY_API_KEY"):
        config["server"]["api_key"] = os.getenv("PROXY_API_KEY")
    if os.getenv("PROXY_PORT"):
        config["server"]["port"] = int(os.getenv("PROXY_PORT"))

    return config


CONFIG = load_config()
