"""Create MongoDB indexes for the Hanoi AQ collections."""

from __future__ import annotations

import json

from pymongo import ASCENDING, DESCENDING

from .client import get_db, ping
from .schema import INDEXES


def main() -> None:
    ping()
    db = get_db()
    created: dict[str, list[str]] = {}
    for collection, specs in INDEXES.items():
        names = []
        for keys, options in specs:
            key_list = [(name, ASCENDING if direction == 1 else DESCENDING) for name, direction in keys]
            names.append(db[collection].create_index(key_list, **options))
        created[collection] = names
    print(json.dumps({"ok": True, "indexes": created}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
