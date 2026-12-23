#!/usr/bin/env python3
"""
Downloads the Ransomchats dataset and builds data/raw/messages.json from it.

The previous version of the dataset is moved to data/raw/archive. The source,
the SHA256 of the download and the number of chats are written to
data/raw/DATA_MANIFEST.json.

Usage:
    python update_database.py

Author: Brilant Gashi
Project: LLM Ransomware Profiling - University of Brescia
"""

import hashlib
import json
import logging
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Union

import requests
import yaml

from src.handlers.error_handler import ErrorHandler
from src.utils.data_loader import IGNORED_FOLDERS, iter_chat_folders, read_dialogue
from src.utils.progress import tqdm


logger = logging.getLogger("DatabaseUpdater")


class DatabaseUpdater:
    """
    Downloads, extracts and indexes the Ransomchats dataset.

    Attributes:
        base_dir (Path): Folder that contains config/ and data/
        data_dir (Path): data/raw
        ransomchats_dir (Path): Extracted dataset
        archive_dir (Path): Previous versions of the dataset
        zip_path (Path): Downloaded archive, deleted at the end
        manifest_file (Path): DATA_MANIFEST.json
        error_handler (ErrorHandler): Retries the download when it fails
        config (dict): Content of model_config.yaml
    """

    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        """
        Read the configuration and create the data folders.

        Args:
            config_path: Path to model_config.yaml (default: config/model_config.yaml)
        """
        self.base_dir = Path(__file__).resolve().parent
        self.data_dir = self.base_dir / "data" / "raw"
        self.ransomchats_dir = self.data_dir / "Ransomchats-main"
        self.archive_dir = self.data_dir / "archive"
        self.zip_path = self.data_dir / "Ransomchats-main.zip"
        self.manifest_file = self.data_dir / "DATA_MANIFEST.json"

        self.archive_dir.mkdir(parents=True, exist_ok=True)

        if config_path is None:
            config_path = self.base_dir / "config" / "model_config.yaml"
        self.config = self._load_config(Path(config_path))

        retry_config = self.config.get('processing', {}).get('retry', {})
        self.error_handler = ErrorHandler(
            max_retries=retry_config.get('max_attempts', 3),
            backoff_factor=retry_config.get('backoff_factor', 2)
        )

        dataset_config = self.config.get('dataset', {})
        self.github_repo = dataset_config.get('github_repo', 'Casualtek/Ransomchats')
        self.zip_url = f"https://github.com/{self.github_repo}/archive/refs/heads/main.zip"

        logger.info("DatabaseUpdater initialized")
        logger.info(f"Repository: {self.github_repo}")
        logger.info(f"Data directory: {self.data_dir}")

    def _load_config(self, config_path: Path) -> dict:
        """Read the YAML configuration. Returns an empty dict if it cannot be read."""
        if not config_path.exists():
            logger.warning(f"Config file not found: {config_path}. Using defaults.")
            return {}

        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning(f"Could not load config: {e}. Using defaults.")
            return {}

    def check_disk_space(self, required_mb: int = 100) -> bool:
        """
        Check that the disk has enough free space.

        Args:
            required_mb: Required space in megabytes

        Returns:
            False if the space is not enough, True if it is or cannot be measured
        """
        try:
            free_mb = shutil.disk_usage(self.data_dir).free // (1024 * 1024)
        except Exception as e:
            logger.warning(f"Could not check disk space: {e}")
            return True

        if free_mb < required_mb:
            logger.error(
                f"Insufficient disk space: {free_mb}MB available, "
                f"{required_mb}MB required"
            )
            return False

        logger.info(f"Disk space OK: {free_mb}MB available")
        return True

    def download_ransomchats(self) -> bool:
        """
        Download the repository as a zip file, retrying if the download fails.

        Returns:
            True if the file was downloaded
        """
        logger.info(f"Downloading from {self.zip_url}...")

        try:
            self.error_handler.with_retry(self._perform_download)
        except Exception as e:
            logger.error(f"Download failed: {e}")
            return False

        logger.info(f"Download completed: {self.zip_path}")
        return True

    def _perform_download(self) -> None:
        """Download the zip file once."""
        response = requests.get(self.zip_url, stream=True, timeout=60)
        response.raise_for_status()

        # GitHub does not always send the size. Without it tqdm shows only the
        # downloaded bytes.
        total_size = int(response.headers.get('content-length', 0))

        with open(self.zip_path, 'wb') as f, tqdm(
            total=total_size or None,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
            desc="Downloading",
            ncols=80
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    def verify_download(self, zip_path: Path) -> Tuple[bool, str]:
        """
        Compute the SHA256 of the downloaded file and check that it is not empty.

        GitHub publishes no checksum for these archives. The hash is saved in
        the manifest to tell which version was downloaded.

        Args:
            zip_path: Downloaded file

        Returns:
            (True, hash) if the file can be read and is not too small
        """
        logger.info("Verifying download integrity...")

        try:
            sha256_hash = hashlib.sha256()
            with open(zip_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    sha256_hash.update(chunk)
            file_hash = sha256_hash.hexdigest()
            file_size_mb = zip_path.stat().st_size / (1024 * 1024)
        except Exception as e:
            logger.error(f"Verification failed: {e}")
            return False, ""

        logger.info(f"SHA256: {file_hash[:32]}...")

        if file_size_mb < 0.001:
            logger.error("Downloaded file is suspiciously small")
            return False, file_hash

        logger.info(f"File size: {file_size_mb:.2f}MB")
        return True, file_hash

    def extract_zip(self) -> bool:
        """
        Extract the zip file, after moving the previous version to the archive.

        The previous version stays in place if the zip file cannot be opened.

        Returns:
            True if the dataset folder was extracted
        """
        logger.info("Extracting archive...")

        if not self.zip_path.exists():
            logger.error(f"File not found: {self.zip_path}")
            return False

        try:
            with zipfile.ZipFile(self.zip_path, 'r') as zip_ref:
                self._backup_previous_version()
                for member in tqdm(zip_ref.namelist(), desc="Extracting", ncols=80):
                    zip_ref.extract(member, self.data_dir)
        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            return False

        if not self.ransomchats_dir.exists():
            logger.error("Extracted folder not found")
            return False

        logger.info(f"Extraction completed: {self.ransomchats_dir}")
        return True

    def _backup_previous_version(self) -> None:
        """Move the current dataset folder to the archive, with a timestamp in the name."""
        if not self.ransomchats_dir.exists():
            return

        logger.info("Creating backup of previous version...")
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_dir = self.archive_dir / f"Ransomchats-main_backup_{timestamp}"
        shutil.move(str(self.ransomchats_dir), str(backup_dir))
        logger.info(f"Backup saved to: {backup_dir.name}")

    def generate_messages_json(self) -> bool:
        """
        Collect the chats of all groups into messages.json.

        A chat file that cannot be read is logged and skipped.

        Returns:
            True if messages.json was written
        """
        logger.info("Generating messages.json...")

        if not self.ransomchats_dir.exists():
            logger.error(f"Folder not found: {self.ransomchats_dir}")
            return False

        ignored = self.config.get('dataset', {}).get('ignored_groups', IGNORED_FOLDERS)

        try:
            all_chats = {}
            for group_name, json_files in iter_chat_folders(self.ransomchats_dir, ignored):
                logger.info(f"  Processing {group_name}: {len(json_files)} chats")
                all_chats[group_name] = {}

                for chat_file in json_files:
                    try:
                        msgs = read_dialogue(chat_file)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid JSON in {chat_file.name}: {e}")
                        continue
                    except Exception as e:
                        logger.warning(f"Error reading {chat_file.name}: {e}")
                        continue

                    if msgs:
                        all_chats[group_name][chat_file.stem] = {"dialogue": msgs}

            if not all_chats:
                logger.error("No chats found in dataset")
                return False

            messages_path = self.data_dir / "messages.json"
            with open(messages_path, 'w', encoding='utf-8') as f:
                json.dump(all_chats, f, indent=2, ensure_ascii=False)

        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return False

        logger.info(f"messages.json generated: {messages_path}")
        logger.info(f"   Total groups: {len(all_chats)}")
        return True

    def count_stats(self) -> dict:
        """
        Count groups, chats and messages in messages.json.

        Returns:
            Dictionary with total_groups, total_chats, total_messages and, under
            "groups", the chat_count and message_count of each group
        """
        stats = {
            "total_groups": 0,
            "total_chats": 0,
            "total_messages": 0,
            "groups": {}
        }
        messages_path = self.data_dir / "messages.json"

        if not messages_path.exists():
            logger.warning("messages.json not found, cannot calculate stats")
            return stats

        try:
            with open(messages_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            stats["total_groups"] = len(data)

            for group_name, chats in data.items():
                message_count = sum(len(chat.get("dialogue", [])) for chat in chats.values())

                stats["total_chats"] += len(chats)
                stats["total_messages"] += message_count
                stats["groups"][group_name] = {
                    "chat_count": len(chats),
                    "message_count": message_count
                }

        except Exception as e:
            logger.error(f"Error counting statistics: {e}")

        return stats

    def update_manifest(self, stats: dict, file_hash: str = "") -> bool:
        """
        Write DATA_MANIFEST.json.

        Args:
            stats: Result of count_stats
            file_hash: SHA256 of the downloaded archive

        Returns:
            True if the manifest was written
        """
        logger.info("Updating manifest...")

        dataset_config = self.config.get('dataset', {})
        manifest = {
            "dataset_name": "Ransomchats Snapshot",
            "last_updated": datetime.now().isoformat(),
            "source_repository": f"https://github.com/{self.github_repo}",
            "file_hash_sha256": file_hash,
            "statistics": stats,
            "config": {
                "ignored_groups": list(dataset_config.get('ignored_groups', [])),
                "source_type": dataset_config.get('source', 'local')
            }
        }

        try:
            with open(self.manifest_file, 'w', encoding='utf-8') as f:
                json.dump(manifest, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Manifest update failed: {e}")
            return False

        logger.info(f"Manifest updated: {self.manifest_file}")
        return True

    def cleanup(self) -> None:
        """Delete the downloaded zip file."""
        try:
            if self.zip_path.exists():
                self.zip_path.unlink()
                logger.info("Temporary zip file removed")
        except Exception as e:
            logger.warning(f"Could not remove zip file: {e}")

    def run(self) -> bool:
        """
        Run the whole update: download, extraction, messages.json and manifest.

        Returns:
            True if messages.json was updated
        """
        logger.info("=" * 70)
        logger.info("DATABASE UPDATE STARTED")
        logger.info("=" * 70)

        if not self.check_disk_space(required_mb=100):
            logger.error("Update aborted: insufficient disk space")
            return False

        if not self.download_ransomchats():
            logger.error("Update aborted: download failed")
            return False

        verified, file_hash = self.verify_download(self.zip_path)
        if not verified:
            logger.warning("Download verification failed, but continuing...")
            file_hash = ""

        if not self.extract_zip():
            logger.error("Update aborted: extraction failed")
            return False

        if not self.generate_messages_json():
            logger.error("Update aborted: messages.json generation failed")
            return False

        stats = self.count_stats()

        if not self.update_manifest(stats, file_hash):
            logger.warning("Manifest update failed, but dataset is ready")

        self.cleanup()

        logger.info("=" * 70)
        logger.info("DATABASE UPDATE COMPLETED SUCCESSFULLY")
        logger.info("-" * 70)
        logger.info("Statistics:")
        logger.info(f"   Ransomware Groups: {stats['total_groups']}")
        logger.info(f"   Total Chats:       {stats['total_chats']}")
        logger.info(f"   Total Messages:    {stats['total_messages']}")
        logger.info(f"Location: {self.data_dir / 'messages.json'}")
        logger.info("=" * 70)

        if self.error_handler.get_error_count() > 0:
            logger.info("\nSome errors occurred during update:")
            print(self.error_handler.get_error_report(max_entries=5))

        return True


def main():
    """Update the dataset. The exit code is 0 on success, 1 on failure."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )

    try:
        success = DatabaseUpdater().run()
    except KeyboardInterrupt:
        logger.info("\nUpdate interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"\nFatal error: {e}", exc_info=True)
        sys.exit(1)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
