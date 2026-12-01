"""Check every appid in config/games.yaml against the Steam store, and that the
train/val and test game sets are disjoint."""
import sys

from .paths import load_config
from .steam_api import app_name


def main():
    cfg = load_config()
    tv = {g["appid"]: g["name"] for g in cfg["train_val"]}
    te = {g["appid"]: g["name"] for g in cfg["test"]}

    overlap = set(tv) & set(te)
    bad = []
    for split, games in (("train_val", tv), ("test", te)):
        for appid, configured in games.items():
            actual = app_name(appid)
            status = "OK"
            if actual is None:
                status = "NOT FOUND"
                bad.append((appid, configured, None))
            elif actual.strip().lower() != configured.strip().lower():
                status = "MISMATCH"
                bad.append((appid, configured, actual))
            print(f"{split:10s} {appid:<9} {status:<10} configured={configured!r} store={actual!r}")

    if overlap:
        print(f"\nFAIL: appids in both splits: {sorted(overlap)}")
    if bad:
        print("\nFix these in config/games.yaml:")
        for appid, configured, actual in bad:
            print(f"  {appid}: {configured!r} -> {actual!r}")
    if not bad and not overlap:
        print(f"\nAll {len(tv) + len(te)} appids resolve; game sets are disjoint.")
    return 1 if (bad or overlap) else 0


if __name__ == "__main__":
    sys.exit(main())
