"""Heartbeat — writes the server's IP to a shared location.

Run alongside the TTS server on the remote machine.
FRIDAY reads the IP file to find the server, even if IP changes after restart.

Options:
  1. Write to a shared file (NFS, Google Drive, Dropbox, etc.)
  2. Write to a simple key-value API (jsonbin.io, val.town, etc.)
  3. Write to a local file that gets synced

Usage:
    python heartbeat.py --method file --path /shared/friday_tts_ip.txt
    python heartbeat.py --method url --url https://your-endpoint.com/ip
"""

import os
import socket
import time
import argparse
import requests


def get_local_ip() -> str:
    """Get the machine's local network IP."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()


def heartbeat_file(path: str, port: int, interval: int):
    """Write IP:port to a file periodically."""
    while True:
        ip = get_local_ip()
        addr = f"http://{ip}:{port}"
        with open(path, "w") as f:
            f.write(addr)
        print(f"[Heartbeat] Wrote {addr} to {path}")
        time.sleep(interval)


def heartbeat_url(url: str, port: int, interval: int):
    """POST IP:port to a URL periodically."""
    while True:
        ip = get_local_ip()
        addr = f"http://{ip}:{port}"
        try:
            requests.post(url, json={"tts_server": addr}, timeout=5)
            print(f"[Heartbeat] Posted {addr} to {url}")
        except Exception as e:
            print(f"[Heartbeat] Failed to post: {e}")
        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["file", "url"], default="file")
    parser.add_argument("--path", default=os.path.expanduser("~/friday_tts_ip.txt"))
    parser.add_argument("--url", default="")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--interval", type=int, default=60, help="Seconds between heartbeats")
    args = parser.parse_args()

    if args.method == "file":
        heartbeat_file(args.path, args.port, args.interval)
    else:
        heartbeat_url(args.url, args.port, args.interval)
