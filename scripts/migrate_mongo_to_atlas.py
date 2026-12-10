"""Copy local MongoDB database to Atlas. Usage:

  python scripts/migrate_mongo_to_atlas.py --target "$ATLAS_URI"

Does not print URIs. Upserts by _id. Creates indexes best-effort.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pymongo import MongoClient, ReplaceOne

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv_uri() -> str:
    env = ROOT / ".env"
    if not env.exists():
        return "mongodb://127.0.0.1:27017"
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.startswith("MONGO_URI=") and not line.strip().startswith("#"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return "mongodb://127.0.0.1:27017"


def _load_db_name() -> str:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("MONGO_DB=") and not line.strip().startswith("#"):
                return line.split("=", 1)[1].strip() or "hanoi_aq"
    return "hanoi_aq"


def migrate(source_uri: str, target_uri: str, db_name: str, batch: int = 500) -> None:
    src = MongoClient(source_uri, serverSelectionTimeoutMS=10000)
    dst = MongoClient(target_uri, serverSelectionTimeoutMS=20000)
    src.admin.command("ping")
    dst.admin.command("ping")

    sdb = src[db_name]
    ddb = dst[db_name]
    names = sorted(sdb.list_collection_names())
    print(f"collections={len(names)} db={db_name}", flush=True)

    for name in names:
        if name.startswith("system."):
            continue
        scol = sdb[name]
        dcol = ddb[name]
        total = scol.estimated_document_count()
        print(f"  {name}: start {total}", flush=True)
        copied = 0
        ops: list[ReplaceOne] = []
        for doc in scol.find({}):
            ops.append(ReplaceOne({"_id": doc["_id"]}, doc, upsert=True))
            if len(ops) >= batch:
                dcol.bulk_write(ops, ordered=False)
                copied += len(ops)
                ops = []
                print(f"  {name}: {copied}/{total}", flush=True)
        if ops:
            dcol.bulk_write(ops, ordered=False)
            copied += len(ops)
        print(f"  {name}: done {copied}/{total}", flush=True)

        for idx in scol.list_indexes():
            key = list(idx["key"].items())
            if key == [("_id", 1)]:
                continue
            opts = {}
            if idx.get("unique"):
                opts["unique"] = True
            if idx.get("name"):
                opts["name"] = idx["name"]
            try:
                dcol.create_index(key, **opts)
            except Exception as exc:  # noqa: BLE001
                print(f"  index skip {name}.{idx.get('name')}: {exc}", flush=True)

    print("migrate_ok", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=_load_dotenv_uri())
    p.add_argument("--target", required=True)
    p.add_argument("--db", default=_load_db_name())
    args = p.parse_args()
    if "mongodb.net" not in args.target and "+srv" not in args.target:
        print("target does not look like Atlas URI", file=sys.stderr)
        return 2
    migrate(args.source, args.target, args.db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
