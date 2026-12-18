"""Pre-retrieval RBAC permission filtering matching `reference/access_rules.txt`."""

from __future__ import annotations

import csv
from pathlib import Path

from sia.schemas import AssetRecord, UserContext


def load_users(csv_path: Path) -> dict[str, UserContext]:
    """Load user profiles and access groups from `users.csv`."""
    users: dict[str, UserContext] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_groups = row.get("groups") or ""
            groups = [g.strip() for g in raw_groups.split(";") if g.strip()]
            user = UserContext(
                user_id=row["user_id"].strip(),
                name=row["name"].strip(),
                email=(row.get("email") or "").strip(),
                region=(row.get("region") or "Global").strip(),
                role=(row.get("role") or "").strip(),
                groups=groups or ["all-employees"],
            )
            users[user.user_id] = user
    return users


def can_access(user: UserContext, asset: AssetRecord) -> bool:
    """Return True iff `asset` is APPROVED and `user.groups` satisfies its access_level.

    Enforces `reference/access_rules.txt`:
    - `public`: visible to every user
    - `internal`: visible to members of `all-employees` (or `content-admins`)
    - `client_confidential`: visible only to members of `allowed_groups` or `content-admins`
    """
    if asset.review_status != "APPROVED":
        return False

    level = asset.common.access_level
    user_groups = set(user.groups)
    if level == "public":
        return True
    if "content-admins" in user_groups:
        return True
    if level == "internal":
        return "all-employees" in user_groups
    if level == "client_confidential":
        return bool(user_groups & set(asset.common.allowed_groups))
    return False


def filter_accessible_assets(
    user: UserContext, assets: list[AssetRecord]
) -> dict[str, AssetRecord]:
    """Pre-filter catalog assets into an ID-indexed dictionary permitted for `user`."""
    return {asset.asset_id: asset for asset in assets if can_access(user, asset)}
