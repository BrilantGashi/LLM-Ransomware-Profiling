"""Loads the Ransomchats dataset and prepares the messages for the prompts."""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Tuple

import requests


# Ransomchats repository
CHAT_INDEX_URL = "https://raw.githubusercontent.com/Casualtek/Ransomchats/main/chat_index.json"
BASE_RAW_URL = "https://raw.githubusercontent.com/Casualtek/Ransomchats/main/"

# Folders of the Ransomchats repository that contain no chats
IGNORED_FOLDERS = ('.git', '.github', 'parsers', 'src')


def iter_chat_folders(
    source_folder: Path,
    ignored: Iterable[str] = IGNORED_FOLDERS
) -> Iterator[Tuple[str, List[Path]]]:
    """
    Yield the chat files of each ransomware group.

    Groups and files are sorted by name, ignoring case. The order of the chats
    decides which ones a random sample contains, so it must not depend on the
    file system.

    Args:
        source_folder: Extracted Ransomchats repository
        ignored: Names of the folders to skip. Hidden folders are always skipped.

    Yields:
        Group name and list of its JSON files. Groups without files are skipped.
    """
    ignored = set(ignored)

    for folder in sorted(source_folder.iterdir(), key=lambda path: path.name.upper()):
        if not folder.is_dir() or folder.name in ignored or folder.name.startswith('.'):
            continue

        json_files = sorted(folder.glob("*.json"), key=lambda path: path.name.upper())
        if json_files:
            yield folder.name, json_files


def read_dialogue(chat_file: Path) -> List[Dict[str, Any]]:
    """
    Read the messages of one chat file.

    Args:
        chat_file: JSON file with a list of messages, or with an object that
            has the list under "messages" or "dialogue"

    Returns:
        Messages of the chat, empty if the file has none
    """
    content = json.loads(chat_file.read_text(encoding='utf-8'))

    if isinstance(content, list):
        return content
    if isinstance(content, dict):
        return content.get("messages", content.get("dialogue", []))
    return []


def download_and_load_messages_db(local_path_str: str) -> Dict[str, Dict[str, Any]]:
    """
    Load messages.json. If it is missing, build it from the Ransomchats-main folder.

    The folder must be next to messages.json. Nothing is downloaded here:
    update_database.py does that.

    Args:
        local_path_str: Path to messages.json

    Returns:
        {group: {chat_id: {"dialogue": [...]}}}, empty if no data is found
    """
    local_path = Path(local_path_str)

    if local_path.exists():
        try:
            content = json.loads(local_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print("messages.json corrupted, regenerating...")
        else:
            if content:
                print(f"Loading local data from {local_path}...")
                return content
            print("messages.json is empty, regenerating...")
    else:
        print("messages.json file not found. Generating from local files...")

    source_folder = local_path.parent / "Ransomchats-main"
    if not source_folder.exists():
        print(f"Error: Folder {source_folder} not found.")
        print("Make sure you have extracted Ransomchats-main inside data/raw/")
        return {}

    all_chats = {}
    for group_name, json_files in iter_chat_folders(source_folder):
        print(f"   Reading {group_name}: {len(json_files)} chats...")
        all_chats[group_name] = {}

        for chat_file in json_files:
            try:
                msgs = read_dialogue(chat_file)
            except (OSError, ValueError) as e:
                print(f"   Skipping {group_name}/{chat_file.name}: {e}")
                continue

            if msgs:
                all_chats[group_name][chat_file.stem] = {"dialogue": msgs}

    if not all_chats:
        print("No chats found in local folders.")
        return {}

    with open(local_path, "w", encoding="utf-8") as f:
        json.dump(all_chats, f, indent=2)
    print("Generated messages.json successfully!")
    return all_chats


def download_from_github(local_path_str: str, limit: int = 5) -> Dict[str, Dict[str, Any]]:
    """
    Load messages.json. If it is missing, download the first chats from GitHub.

    This gives a small dataset for quick tests. Use update_database.py to
    download all the chats.

    Args:
        local_path_str: Path to messages.json
        limit: Number of chats to download

    Returns:
        {group: {chat_id: {"dialogue": [...]}}}, empty if the download fails
    """
    local_path = Path(local_path_str)

    if local_path.exists():
        print(f"Loading local data from {local_path}...")
        return json.loads(local_path.read_text(encoding="utf-8"))

    print("Local file not found. Starting download from GitHub...")
    local_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        print(f"Downloading index: {CHAT_INDEX_URL}")
        index_resp = requests.get(CHAT_INDEX_URL, timeout=60)
        index_resp.raise_for_status()
        index = index_resp.json()

        print(f"Index found. Total available chats: {len(index)}")
        print(f"Downloading first {limit} chats...")

        messages_db = {}
        count = 0

        for entry in index:
            if count >= limit:
                break

            if isinstance(entry, str):
                # "group/chat.json"
                file_path = entry
                parts = file_path.split('/')
                group = parts[0] if len(parts) > 1 else "Unknown"
                chat_id = Path(file_path).stem
            elif isinstance(entry, dict):
                # {"file_path": ..., "group": ..., "chat_id": ...}
                file_path = entry.get('file_path', '')
                group = entry.get('group', 'Unknown')
                chat_id = entry.get('chat_id', 'Unknown')
            else:
                continue

            try:
                response = requests.get(BASE_RAW_URL + file_path, timeout=60)
                if response.status_code == 200:
                    content = response.json()
                    msgs = content if isinstance(content, list) else content.get('messages', [])
                    messages_db.setdefault(group, {})[chat_id] = {"dialogue": msgs}

                    print(f"   Downloaded: {group}/{chat_id}")
                    count += 1
            except Exception as e:
                print(f"   Error downloading chat {file_path}: {e}")

        with open(local_path, "w", encoding="utf-8") as f:
            json.dump(messages_db, f, indent=2)

        print(f"Download complete. Saved to {local_path}")
        return messages_db

    except Exception as e:
        print(f"Critical error during download: {e}")
        return {}


def clean_message_list(dialogue: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Decode the escape sequences (such as \\n or \\u00e9) in the "message" field.

    The other fields are copied unchanged. A message without the field gets an
    empty one.

    Args:
        dialogue: Messages of a chat

    Returns:
        New list with copies of the messages
    """
    cleaned = []
    for item in dialogue:
        message = dict(item)
        text = message.get("message", "")
        if isinstance(text, str):
            try:
                message["message"] = text.encode("utf-8").decode("unicode_escape")
            except UnicodeError:
                pass
        cleaned.append(message)
    return cleaned
