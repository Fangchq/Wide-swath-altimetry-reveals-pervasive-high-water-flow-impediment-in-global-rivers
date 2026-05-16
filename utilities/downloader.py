#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Downloader Script
Description:
  This script downloads files from a list of URLs provided in a text file.
  It handles authentication, manages redirects, and ensures that files are not
  re-downloaded if they already exist in the specified directory.
@Author: Ceres Chan
@Email : chensy57@mail2.sysu.edu.cn
@EditTime : 2024/09/29 15:03 (updated for netrc support)
@Usage:
    python downloader.py --save-dir <SAVE_DIR> \
                        [--username <USERNAME>] \
                        [--password <PASSWORD>] \
                        --txt-dir <TXT_FILE_PATH>

@Example:
    # Will fallback to _netrc if username/password not provided
    python downloader.py --save-dir ./downloads \
                        --txt-dir urls.txt

"""
import os
import sys
import argparse
import logging
from pathlib import Path
from typing import List
from netrc import netrc, NetrcParseError

import requests
import pandas as pd
from tqdm import tqdm

# Constants
AUTH_HOST = 'urs.earthdata.nasa.gov'

CHUNK_SIZE = 1024 * 1024  # 1 MB
MAX_RETRIES = 5


def setup_logging(log_path: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stdout)
        ]
    )


class SessionWithHeaderRedirection(requests.Session):
    def __init__(self, username: str, password: str):
        super().__init__()
        self.auth = (username, password)

    def rebuild_auth(self, prepared_request, response):
        super().rebuild_auth(prepared_request, response)
        original_host = requests.utils.urlparse(response.request.url).hostname
        redirect_host = requests.utils.urlparse(prepared_request.url).hostname

        if (original_host != redirect_host and
            redirect_host != AUTH_HOST and
            original_host != AUTH_HOST):
            if 'Authorization' in prepared_request.headers:
                del prepared_request.headers['Authorization']
                logging.debug(f"Removed Authorization header for host: {redirect_host}")


class Downloader:
    def __init__(self, save_dir: Path, username: str, password: str, txt_dir: Path):
        self.save_dir = save_dir
        self.username = username
        self.password = password
        self.txt_dir = txt_dir

        self.session = SessionWithHeaderRedirection(self.username, self.password)
        self.session.headers.update({'User-Agent': 'Downloader/1.0'})

        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.urls = self.load_urls()
        self.to_download = self.filter_existing_files()

    def load_urls(self) -> List[str]:
        try:
            df = pd.read_csv(self.txt_dir, header=None, dtype=str)
            urls = df.iloc[:, 0].dropna().tolist()
            logging.info(f"Loaded {len(urls)} URLs from {self.txt_dir}")
            return urls
        except Exception as e:
            logging.error(f"Failed to read URLs from {self.txt_dir}: {e}")
            sys.exit(1)

    def filter_existing_files(self) -> List[str]:
        to_download = []
        for url in self.urls:
            filename = self.save_dir / Path(url).name
            if filename.exists():
                logging.info(f"File already exists, skipping: {filename}")
            else:
                to_download.append(url)
        logging.info(f"{len(to_download)} files to download.")
        return to_download

    def download_all(self) -> None:
        for url in tqdm(self.to_download, desc="Downloading", unit="file"):
            self.download_with_retries(url)

    def download_with_retries(self, url: str) -> None:
        filename = self.save_dir / Path(url).name
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                with self.session.get(url, stream=True, timeout=30) as response:
                    response.raise_for_status()
                    with open(filename, 'wb') as file_handle:
                        for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                            if chunk:
                                file_handle.write(chunk)
                logging.info(f"Successfully downloaded: {filename}")
                break
            except requests.exceptions.RequestException as e:
                logging.error(f"Attempt {attempt} failed for {url}: {e}")
                if attempt == MAX_RETRIES:
                    logging.error(f"Max retries reached. Failed to download: {url}")
                else:
                    logging.info(f"Retrying ({attempt}/{MAX_RETRIES})...")


def remove_proxy_env_vars() -> None:
    proxies_removed = False
    for proxy in ['http_proxy', 'https_proxy']:
        if proxy in os.environ:
            del os.environ[proxy]
            logging.info(f"Removed environment variable: {proxy}")
            proxies_removed = True
    if not proxies_removed:
        logging.info("No proxy environment variables to remove.")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download files from a list of URLs.")
    parser.add_argument(
        '--save-dir',
        type=Path,
        required=True,
        help='Directory to save downloaded files.'
    )
    parser.add_argument(
        '--username',
        type=str,
        required=False,
        default=None,
        help='Earthdata username (optional, fallback to _netrc if not set).'
    )
    # --- Modification: make password optional
    parser.add_argument(
        '--password',
        type=str,
        required=False,
        default=None,
        help='Earthdata password (optional, fallback to _netrc if not set).'
    )
    parser.add_argument(
        '--txt-dir',
        type=Path,
        required=True,
        help='Path to the text file containing URLs.'
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    txt_file = os.path.basename(args.txt_dir)
    LOG_FILE = f"download_{txt_file[:-4]}.log"
    # Setup logging
    log_path = Path.cwd() / LOG_FILE
    setup_logging(log_path)
    logging.info("Starting the downloader script.")

    # Remove proxy environment variables
    remove_proxy_env_vars()

    # --- Modification: fallback to _netrc if credentials missing
    if args.username is None or args.password is None:
        netrc_path = os.path.expanduser('~/_netrc')
        try:
            auth = netrc(netrc_path).authenticators(AUTH_HOST)
        except (FileNotFoundError, NetrcParseError):
            auth = None
        if auth is None:
            logging.error("No credentials provided and no valid _netrc found.")
            sys.exit(1)
        args.username, _, args.password = auth
        logging.info("Loaded credentials from _netrc.")

    downloader = Downloader(
        save_dir=args.save_dir,
        username=args.username,
        password=args.password,
        txt_dir=args.txt_dir
    )
    downloader.download_all()
    logging.info("Downloader script completed successfully.")

if __name__ == "__main__":
    main()
