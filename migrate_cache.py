import json
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--apply", action="store_true", default=True)
args = parser.parse_args()

cache = Path("storage/cache")

if not cache.is_dir():
    raise FileNotFoundError(cache)

migrated = 0
skipped = 0

for pk in sorted(cache.glob("*/*/*/pk.json")):
    root = pk.parent
    vk = root / "vk.json"
    meta = root / "metadata.json"
    target = root / "compact"

    if not vk.is_file() or not meta.is_file():
        print(f"SKIPPED (incomplete): {root}")
        skipped += 1
        continue

    info = json.loads(meta.read_text())
    keys = info.get("keys")

    if not keys or set(keys.get("sha256", {})) != {
        "pk.json", "vk.json"
    }:
        print(f"SKIPPED (invalid metadata): {root}")
        skipped += 1
        continue

    if target.exists():
        print(f"SKIPPED (destination exists): {root}")
        skipped += 1
        continue

    print(f"MIGRATE: {root}")

    if args.apply:
        keys["representation"] = "compact"

        target.mkdir()

        pk.rename(target / "pk.json")
        vk.rename(target / "vk.json")

        (target / "metadata.json").write_text(
            json.dumps({"keys": keys}, indent=2)
        )

        del info["keys"]

        temporary = root / ".metadata-migration.tmp"
        temporary.write_text(json.dumps(info, indent=2))
        temporary.replace(meta)

    migrated += 1

print("\nMigration summary")
print(f"Mode: {'APPLY' if args.apply else 'DRY RUN'}")
print(f"{'Migrated' if args.apply else 'Eligible'}: {migrated}")
print(f"Skipped: {skipped}")
