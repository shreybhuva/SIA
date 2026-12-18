"""Incremental filesystem crawler with 3-tier repo-root boundary resolution."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from sia.extractors.base import IGNORED_DIRS
from sia.schemas import AssetType

DOC_EXTENSIONS = frozenset({".pptx", ".pdf"})

CODE_EXTENSIONS = frozenset(
    {
        ".py",
        ".dart",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".go",
        ".rs",
        ".java",
        ".kt",
        ".rb",
        ".cs",
    }
)

MANIFEST_FILENAMES = frozenset(
    {
        "pyproject.toml",
        "requirements.txt",
        "package.json",
        "pubspec.yaml",
        "docker-compose.yml",
        "docker-compose.yaml",
        "dockerfile",
        "go.mod",
        "cargo.toml",
    }
)


class DiscoveredAsset(BaseModel):
    """Single asset unit identified by the crawler."""

    local_path: Path
    source_location: str
    asset_type: AssetType


class RepoBoundaryResult(BaseModel):
    """Structured output emitted by Tier-3 Orchestrator boundary disambiguation."""

    repo_roots: list[str] = Field(
        default_factory=list,
        description="Relative POSIX paths (from the inspected subtree root) of repository roots.",
    )


def _has_code_or_manifest(directory: Path) -> bool:
    """Return True if any non-ignored file inside `directory` is source code or a manifest."""
    for item in directory.rglob("*"):
        if not item.is_file():
            continue
        rel_parts = item.relative_to(directory).parts
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        if item.suffix.lower() in CODE_EXTENSIONS or item.name.lower() in MANIFEST_FILENAMES:
            return True
    return False


def _has_direct_code_or_manifest(directory: Path) -> bool:
    """Check only immediate children of `directory` for code/manifest markers."""
    for item in directory.iterdir():
        if not item.is_file():
            continue
        if item.suffix.lower() in CODE_EXTENSIONS or item.name.lower() in MANIFEST_FILENAMES:
            return True
    return False


def render_tree_skeleton(root: Path, *, max_depth: int = 4, max_entries: int = 200) -> str:
    """Render a compact directory tree skeleton (paths/names only, no file contents)."""
    lines: list[str] = [f"{root.name}/"]
    count = 0

    def _walk(cur: Path, depth: int, prefix: str) -> None:
        nonlocal count
        if depth > max_depth or count >= max_entries:
            return
        children = sorted(
            (p for p in cur.iterdir() if p.name not in IGNORED_DIRS),
            key=lambda p: (not p.is_dir(), p.name.lower()),
        )
        for idx, child in enumerate(children):
            if count >= max_entries:
                lines.append(f"{prefix}... (truncated)")
                return
            is_last = idx == len(children) - 1
            connector = "`-- " if is_last else "|-- "
            label = f"{child.name}/" if child.is_dir() else child.name
            lines.append(f"{prefix}{connector}{label}")
            count += 1
            if child.is_dir():
                ext = "    " if is_last else "|   "
                _walk(child, depth + 1, prefix + ext)

    _walk(root, 1, "")
    return "\n".join(lines)


def heuristic_repo_roots(subtree_root: Path) -> list[str]:
    """Deterministic fallback for Tier-3 boundary resolution when no LLM resolver is supplied."""
    # If the subtree root itself directly holds a README, compose file, or manifest, it's 1 repo.
    direct_names = {p.name.lower() for p in subtree_root.iterdir() if p.is_file()}
    if direct_names & (MANIFEST_FILENAMES | {"readme.md", "readme.txt"}):
        return ["."]

    # Otherwise check immediate subdirectories that contain code/manifests.
    roots: list[str] = []
    for child in sorted(subtree_root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir() or child.name in IGNORED_DIRS:
            continue
        if _has_code_or_manifest(child):
            roots.extend(heuristic_repo_roots_for_child(subtree_root, child))
    return sorted(set(roots))


def heuristic_repo_roots_for_child(anchor: Path, child: Path) -> list[str]:
    direct = {p.name.lower() for p in child.iterdir() if p.is_file()}
    if direct & (MANIFEST_FILENAMES | {"readme.md", "readme.txt"}) or _has_direct_code_or_manifest(
        child
    ):
        return [child.relative_to(anchor).as_posix()]
    # Descend one more level if `child` is just a grouping folder (e.g. `accelerators/python/...`).
    nested: list[str] = []
    for grand in sorted(child.iterdir(), key=lambda p: p.name.lower()):
        if grand.is_dir() and grand.name not in IGNORED_DIRS and _has_code_or_manifest(grand):
            nested.append(grand.relative_to(anchor).as_posix())
    return nested or [child.relative_to(anchor).as_posix()]


def discover_assets(
    root_dir: Path,
    *,
    source_prefix: str = "",
    resolve_repo_boundaries: Callable[[Path, str], list[str]] | None = None,
) -> list[DiscoveredAsset]:
    """Crawl `root_dir` using 3-tier repo-root resolution without hardcoding folder names.

    Tier 1: `.git` directories are authoritative repo roots; pure doc subtrees skip LLM checks.
    Tier 2: Subtrees with code/manifests trigger boundary classification.
    Tier 3: `resolve_repo_boundaries(subtree_root, tree_skeleton)` returns repo root paths
            so monorepos stay intact and non-repo docs alongside them still get ingested.
    """
    resolved_root = root_dir.resolve()
    if resolved_root.is_file():
        ext = resolved_root.suffix.lower()
        if ext not in DOC_EXTENSIONS:
            raise ValueError(f"Unsupported file extension: {resolved_root}")
        loc = source_prefix or resolved_root.name
        return [
            DiscoveredAsset(
                local_path=resolved_root,
                source_location=loc,
                asset_type="deck" if ext == ".pptx" else "pdf",
            )
        ]

    discovered: list[DiscoveredAsset] = []
    seen_paths: set[Path] = set()

    def _make_source_location(target: Path) -> str:
        rel = target.relative_to(resolved_root).as_posix()
        if not source_prefix:
            return rel
        return f"{source_prefix.rstrip('/')}/{rel}" if rel != "." else source_prefix.rstrip("/")

    def _emit_doc(file_path: Path) -> None:
        ext = file_path.suffix.lower()
        if ext not in DOC_EXTENSIONS or file_path in seen_paths:
            return
        seen_paths.add(file_path)
        discovered.append(
            DiscoveredAsset(
                local_path=file_path,
                source_location=_make_source_location(file_path),
                asset_type="deck" if ext == ".pptx" else "pdf",
            )
        )

    def _emit_repo(repo_path: Path) -> None:
        repo_path = repo_path.resolve()
        if repo_path in seen_paths:
            return
        seen_paths.add(repo_path)
        discovered.append(
            DiscoveredAsset(
                local_path=repo_path,
                source_location=_make_source_location(repo_path),
                asset_type="repo",
            )
        )

    def _walk(cur: Path) -> None:
        if cur.name in IGNORED_DIRS:
            return
        # Tier 1a: authoritative .git root
        if (cur / ".git").exists():
            _emit_repo(cur)
            return

        # Tier 1b: document-only subtree fast-path (0 LLM calls)
        if not _has_code_or_manifest(cur):
            for item in sorted(cur.rglob("*")):
                if item.is_file() and not any(
                    p in IGNORED_DIRS for p in item.relative_to(cur).parts
                ):
                    _emit_doc(item)
            return

        # If `cur` mixes non-code subdirs (e.g. `drives/`) and code subdirs (`repos/`),
        # descend separately so pure-doc folders never trigger Tier 3 boundary calls.
        subdirs = [d for d in sorted(cur.iterdir()) if d.is_dir() and d.name not in IGNORED_DIRS]
        if not _has_direct_code_or_manifest(cur) and any(
            not _has_code_or_manifest(d) for d in subdirs
        ):
            for item in sorted(cur.iterdir()):
                if item.is_file():
                    _emit_doc(item)
            for subdir in subdirs:
                _walk(subdir)
            return

        # Tier 2 -> Tier 3: unresolved code subtree; ask Orchestrator boundary resolver.
        tree_text = render_tree_skeleton(cur)
        rel_roots = (
            resolve_repo_boundaries(cur, tree_text)
            if resolve_repo_boundaries is not None
            else heuristic_repo_roots(cur)
        )
        repo_paths: list[Path] = []
        for rel in rel_roots:
            candidate = cur if rel in {".", ""} else (cur / rel).resolve()
            if candidate.is_dir():
                repo_paths.append(candidate)
                _emit_repo(candidate)

        # Any doc files in `cur` OUTSIDE identified repo roots remain standalone assets.
        for item in sorted(cur.rglob("*")):
            if not item.is_file():
                continue
            if any(p in IGNORED_DIRS for p in item.relative_to(cur).parts):
                continue
            item_res = item.resolve()
            if any(rp == item_res or rp in item_res.parents for rp in repo_paths):
                continue
            _emit_doc(item)

    _walk(resolved_root)
    return sorted(discovered, key=lambda d: d.source_location)
