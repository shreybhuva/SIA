"""Tests for PPTX, PDF (text + scanned), and code repository extractors & tools."""

from __future__ import annotations

from pathlib import Path

from sia.extractors import (
    compute_file_hash,
    extract_asset,
    make_repo_tools,
)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "SIA_Starter_Pack" / "corpus"


def test_extract_pptx_captures_slides_and_speaker_notes() -> None:
    rel_loc = (
        "drives/EMEA/Sales Enablement/Industries/Manufacturing/Automotive/Pursuits/2025/"
        "ER-2041 Telematics/Final/Connected Vehicle Telematics - Pitch Deck v3.pptx"
    )
    deck_path = CORPUS / rel_loc
    seed = extract_asset(deck_path, source_location=rel_loc)
    assert seed.asset_type == "deck"
    assert seed.deterministic_specific["slide_count"] == 9
    assert seed.deterministic_specific["has_speaker_notes"] is True
    assert "[Speaker Notes]:" in seed.compact_text
    assert "ER-2041" in seed.compact_text
    assert seed.content_hash == compute_file_hash(deck_path)


def test_extract_pdf_text_and_scanned_detection() -> None:
    normal_pdf = (
        CORPUS
        / "drives/EMEA/Sales Enablement/Industries/Manufacturing/Automotive/Case Studies"
        / "Case Study - Connected Vehicle PdM.pdf"
    )
    normal_seed = extract_asset(
        normal_pdf,
        source_location="drives/EMEA/Case Study - Connected Vehicle PdM.pdf",
    )
    assert normal_seed.asset_type == "pdf"
    assert normal_seed.deterministic_specific["page_count"] == 2
    assert normal_seed.deterministic_specific["scanned"] is False
    assert normal_seed.attachments == []
    assert "ER-2041" in normal_seed.compact_text

    scanned_pdf = CORPUS / "drives/AMER/Marketing/Case Studies/Retail/scanned/scan_0042.pdf"
    scanned_seed = extract_asset(
        scanned_pdf,
        source_location="drives/AMER/Marketing/Case Studies/Retail/scanned/scan_0042.pdf",
    )
    assert scanned_seed.asset_type == "pdf"
    assert scanned_seed.deterministic_specific["page_count"] == 1
    assert scanned_seed.deterministic_specific["scanned"] is True
    assert len(scanned_seed.attachments) == 1
    assert scanned_seed.attachments[0].kind == "pdf"


def test_repo_seed_and_sandboxed_tools() -> None:
    telematics_repo = CORPUS / "repos/telematics-pdm-accelerator"
    t_seed = extract_asset(
        telematics_repo,
        source_location="https://github.example.com/accelerators/telematics-pdm-accelerator",
    )
    assert t_seed.asset_type == "repo"
    assert t_seed.deterministic_specific["has_readme"] is True
    assert t_seed.deterministic_specific["file_count"] == 14
    assert t_seed.deterministic_specific["lines_of_code"] == 310
    assert "Python" in t_seed.deterministic_specific["languages"]

    flutter_repo = CORPUS / "repos/fs-mobile-app"
    f_seed = extract_asset(
        flutter_repo,
        source_location="https://github.example.com/accelerators/fs-mobile-app",
    )
    assert f_seed.deterministic_specific["has_readme"] is False
    assert f_seed.deterministic_specific["file_count"] == 11
    assert f_seed.deterministic_specific["lines_of_code"] == 274
    assert "Dart" in f_seed.deterministic_specific["languages"]
    assert "No README.md found" in f_seed.compact_text

    tools = {tool.name: tool for tool in make_repo_tools(flutter_repo)}
    api_text = tools["read_repo_file"].handler(
        tools["read_repo_file"].parameters_schema(relative_path="lib/services/api_client.dart")
    )
    assert "lumenfiber.example" in api_text

    hits = tools["search_in_repo"].handler(
        tools["search_in_repo"].parameters_schema(pattern="Lumen")
    )
    assert "lib/main.dart" in hits

    escape_attempt = tools["read_repo_file"].handler(
        tools["read_repo_file"].parameters_schema(relative_path="../../README.md")
    )
    assert "escapes repository root" in escape_attempt
