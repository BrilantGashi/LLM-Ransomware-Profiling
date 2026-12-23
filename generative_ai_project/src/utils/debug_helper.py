"""
Checks the connection to the GPUStack server with cURL, without the OpenAI SDK.

Usage:
    python src/utils/debug_helper.py
"""

import json
import os
import subprocess
import sys

from dotenv import load_dotenv


DEFAULT_BASE_URL = "https://gpustack.ing.unibs.it/v1"


def test_cluster_connection() -> bool:
    """
    Send one short request with cURL and print the answer.

    Returns:
        True if cURL received an answer from the server
    """
    load_dotenv()
    api_key = os.getenv("GPUSTACK_API_KEY")
    base_url = os.getenv("GPUSTACK_BASE_URL") or DEFAULT_BASE_URL

    if not api_key:
        print("GPUSTACK_API_KEY not found!")
        return False

    # "-H @-" reads the header from stdin. On the command line the key would be
    # visible in the process list.
    curl_command = [
        "curl",
        f"{base_url}/chat/completions",
        "-H", "Content-Type: application/json",
        "-H", "@-",
        "-d", json.dumps({
            "model": "qwen3",
            "messages": [
                {"role": "system", "content": "You are a test assistant."},
                {"role": "user", "content": "Reply with 'OK' if you receive this."}
            ],
            "temperature": 0.6,
            "max_tokens": 50
        })
    ]

    print("Testing API connection...")
    print(f"Endpoint: {base_url}")

    try:
        result = subprocess.run(
            curl_command,
            input=f"Authorization: Bearer {api_key}",
            capture_output=True,
            text=True,
            timeout=30
        )
    except Exception as e:
        print(f"Exception: {e}")
        return False

    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        return False

    print("Connection OK!")
    print(f"Response: {result.stdout[:200]}")
    return True


if __name__ == "__main__":
    sys.exit(0 if test_cluster_connection() else 1)
