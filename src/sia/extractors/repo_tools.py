"""Safe read-only code repository seed builder and bounded inspection tools."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

from sia.extractors.base import (
    IGNORED_DIRS,
    ExtractedSeed,
    compute_repo_hash,
    sanitize_compact_text,
)
from sia.llm.ports import ToolDefinition

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "Python",
    ".dart": "Dart",
    ".js": "JavaScript",
    ".jsx": "JavaScript (React)",
    ".ts": "TypeScript",
    ".tsx": "TypeScript (React)",
    ".go": "Go",
    ".java": "Java",
    ".kt": "Kotlin",
    ".rs": "Rust",
    ".sql": "SQL",
}

PRIORITY_SEED_FILENAMES = (
    "readme.md",
    "readme.txt",
    "docker-compose.yml",
    "docker-compose.yaml",
    "dockerfile",
    "pyproject.toml",
    "requirements.txt",
    "package.json",
    "pubspec.yaml",
    "go.mod",
    "cargo.toml",
)


class ReadRepoFileArgs(BaseModel):
    """Arguments for safely reading one file inside a repository root."""

    relative_path: str = Field(description="Path relative to repository root.")
    start_line: int = Field(default=1, ge=1)
    max_lines: int = Field(default=160, ge=1, le=400)


class SearchInRepoArgs(BaseModel):
    """Arguments for searching text/patterns inside a repository."""

    pattern: str = Field(min_length=1, description="Case-insensitive text or regex pattern.")
    max_hits: int = Field(default=20, ge=1, le=50)


def iter_repo_files(repo_root: Path) -> list[Path]:
    """Return sorted repository files excluding VCS/dependency/build directories."""
    root = repo_root.resolve()
    files: list[Path] = []
    for item in root.rglob("*"):
        if not item.is_file():
            continue
        rel_parts = item.relative_to(root).parts
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        files.append(item)
    return sorted(files)


def _safe_read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _detect_languages(files: list[Path]) -> list[str]:
    counts: dict[str, int] = {}
    for file_path in files:
        lang = EXTENSION_TO_LANGUAGE.get(file_path.suffix.lower())
        if lang:
            counts[lang] = counts.get(lang, 0) + len(_safe_read_text(file_path).splitlines())
    return [lang for lang, _ in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)]


def _is_priority_seed_file(rel_path: Path) -> bool:
    name_lower = rel_path.name.lower()
    if name_lower in PRIORITY_SEED_FILENAMES:
        return True
    if rel_path.parts and rel_path.parts[0].lower() == "docs" and rel_path.suffix.lower() == ".md":
        return True
    return False


def make_repo_tools(repo_root: Path) -> list[ToolDefinition]:
    """Build sandboxed read-only `read_repo_file` and `search_in_repo` tools."""
    resolved_root = repo_root.resolve()

    def _read_file(args: BaseModel) -> str:
        parsed = ReadRepoFileArgs.model_validate(args)
        target = (resolved_root / parsed.relative_path).resolve()
        try:
            target.relative_to(resolved_root)
        except ValueError:
            return f"Tool error: path '{parsed.relative_path}' escapes repository root."
        if not target.is_file():
            return f"Tool error: file '{parsed.relative_path}' not found."
        lines = _safe_read_text(target).splitlines()
        lo = parsed.start_line - 1
        hi = lo + parsed.max_lines
        slice_lines = lines[lo:hi]
        numbered = [f"{lo + idx + 1}: {line}" for idx, line in enumerate(slice_lines)]
        body, _ = sanitize_compact_text("\n".join(numbered), max_chars=8000)
        return f"=== {parsed.relative_path} (total {len(lines)} lines) ===\n{body}"

    def _search_repo(args: BaseModel) -> str:
        parsed = SearchInRepoArgs.model_validate(args)
        try:
            regex = re.compile(parsed.pattern, flags=re.IGNORECASE)
        except re.error:
            regex = re.compile(re.escape(parsed.pattern), flags=re.IGNORECASE)
        hits: list[str] = []
        for file_path in iter_repo_files(resolved_root):
            rel = file_path.relative_to(resolved_root).as_posix()
            for lineno, line in enumerate(_safe_read_text(file_path).splitlines(), start=1):
                if regex.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()[:180]}")
                    if len(hits) >= parsed.max_hits:
                        return "\n".join(hits)
        return "\n".join(hits) if hits else "No matches found."

    return [
        ToolDefinition(
            name="read_repo_file",
            description=(
                "Read a file inside the repository by relative path (use when README is missing "
                "or to inspect API endpoints, databases, models, or frameworks)."
            ),
            parameters_schema=ReadRepoFileArgs,
            handler=_read_file,
        ),
        ToolDefinition(
            name="search_in_repo",
            description=(
                "Search filenames and source contents in the repository for a regex or keyword."
            ),
            parameters_schema=SearchInRepoArgs,
            handler=_search_repo,
        ),
    ]


def build_repo_seed(
    repo_root: Path,
    *,
    source_location: str,
    max_chars: int = 12000,
) -> ExtractedSeed:
    """Build deterministic code dossier (tree + README + manifests + exact counts) for a repo."""
    resolved_root = repo_root.resolve()
    files = iter_repo_files(resolved_root)
    file_count = len(files)
    total_loc = sum(len(_safe_read_text(p).splitlines()) for p in files)
    languages = _detect_languages(files)
    has_readme = any(p.relative_to(resolved_root).as_posix().lower() == "readme.md" for p in files)

    tree_lines: list[str] = []
    seed_sections: list[str] = []
    for file_path in files:
        rel = file_path.relative_to(resolved_root)
        loc = len(_safe_read_text(file_path).splitlines())
        tree_lines.append(f"  {rel.as_posix()} ({loc} lines)")
        if _is_priority_seed_file(rel):
            content, _ = sanitize_compact_text(_safe_read_text(file_path), max_chars=3000)
            seed_sections.append(f"=== {rel.as_posix()} ===\n{content}")

    header = (
        f"Source Location: {source_location}\n"
        f"Repo Name: {repo_root.name}\n"
        f"Asset Type: repo\n"
        f"File Count: {file_count}\n"
        f"Lines of Code: {total_loc}\n"
        f"Detected Languages: {', '.join(languages) if languages else 'Unknown'}\n"
        f"Has README: {has_readme}\n\n"
        "Directory Tree:\n" + "\n".join(tree_lines[:150]) + "\n\n"
    )
    if not has_readme:
        header += (
            "[Note: No README.md found. Use read_repo_file / search_in_repo to inspect key "
            "source files such as entrypoints, API clients, models, and services.]\n\n"
        )
    seed_body, truncated = sanitize_compact_text("\n\n".join(seed_sections), max_chars=max_chars)

    return ExtractedSeed(
        asset_type="repo",
        file_name=repo_root.name,
        source_location=source_location,
        local_path=str(repo_root),
        content_hash=compute_repo_hash(resolved_root, files),
        compact_text=header + seed_body,
        attachments=[],
        deterministic_specific={
            "languages": languages,
            "has_readme": has_readme,
            "file_count": file_count,
            "lines_of_code": total_loc,
        },
        total_units=file_count,
        truncated=truncated,
    )
