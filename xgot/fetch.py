"""Download NHL regular-season play-by-play from the public API and cache it locally.

Usage:
    python -m xgot.fetch --seasons 2023 2024 2025

A season is named by its start year (2025 = 2025-26). Raw JSON is cached gzipped in
data/raw/<season>/<game_id>.json.gz so feature work never has to hit the API again.
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

API = "https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play"
RAW_DIR = Path("data/raw")
MAX_REGULAR_SEASON_GAMES = 1312  # 32 teams x 82 games / 2


def game_ids(season: int) -> list[int]:
    return [int(f"{season}02{n:04d}") for n in range(1, MAX_REGULAR_SEASON_GAMES + 1)]


def fetch_game(session: requests.Session, game_id: int, season: int, retries: int = 4) -> str:
    out = RAW_DIR / str(season) / f"{game_id}.json.gz"
    if out.exists():
        return "cached"
    for attempt in range(retries):
        try:
            r = session.get(API.format(game_id=game_id), timeout=30)
            if r.status_code == 404:
                return "missing"
            r.raise_for_status()
            data = r.json()
            if data.get("gameState") not in ("OFF", "FINAL"):
                return "not-final"
            out.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(out, "wt", encoding="utf-8") as f:
                json.dump(data, f)
            return "ok"
        except (requests.RequestException, ValueError):
            time.sleep(2 ** attempt)
    return "failed"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025])
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    session = requests.Session()
    session.headers["User-Agent"] = "nhl-xgot research script"
    for season in args.seasons:
        ids = game_ids(season)
        counts: dict[str, int] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fetch_game, session, g, season) for g in ids]
            for i, fut in enumerate(as_completed(futures), 1):
                status = fut.result()
                counts[status] = counts.get(status, 0) + 1
                if i % 200 == 0:
                    print(f"  {season}: {i}/{len(ids)} {counts}", flush=True)
        print(f"{season}-{(season + 1) % 100:02d}: {counts}", flush=True)


if __name__ == "__main__":
    main()
