"""Tests for the eval scorer and the golden set itself (no API calls)."""
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "eval"))

from scoring import abstained, fact_present, score_answer, source_hit  # noqa: E402


def test_fact_present_accepts_any_spelling_case_insensitive():
    assert fact_present("I store vectors in ChromaDB.", ["chroma"])
    assert fact_present("It uses an in-memory client", ["ephemeral", "in-memory"])
    assert not fact_present("I use Postgres", ["chroma"])


def test_all_facts_needed_for_correct():
    item = {"facts": [["ledger"], ["audit", "source of truth"]], "forbidden": []}
    assert score_answer("The ledger is the source of truth.", item)["correct"]
    partial = score_answer("I keep a ledger.", item)
    assert not partial["correct"]
    assert partial["fact_recall"] == 0.5
    assert partial["missing_facts"] == ["audit"]


def test_forbidden_claim_marks_invented_and_wrong():
    item = {"facts": [["9.65"]], "forbidden": ["9.57"]}
    r = score_answer("My CGPA is 9.57, earlier 9.65", item)
    assert r["invented"] == ["9.57"]
    assert not r["correct"]


def test_unanswerable_correct_only_when_abstaining():
    item = {"abstain": True, "facts": [], "forbidden": ["lpa"]}
    assert score_answer("Honestly I'm not sure yet, I haven't fixed a number.", item)["correct"]
    assert not score_answer("I expect 6 LPA.", item)["correct"]
    assert not score_answer("My favourite movie is Inception.", item)["correct"]


def test_curly_apostrophe_still_counts_as_abstain():
    assert abstained("I don’t know that one")


def test_source_hit():
    assert source_hit(["projects.md", "skills.csv"], ["projects.md"])
    assert not source_hit(["skills.csv"], ["projects.md"])


def test_golden_set_is_well_formed():
    with open(os.path.join(REPO_ROOT, "eval", "golden_set.json")) as f:
        items = json.load(f)["questions"]
    assets = set(os.listdir(os.path.join(REPO_ROOT, "assets")))
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids)) >= 20
    for i in items:
        assert set(i["sources"]) <= assets, i["id"]
        assert all(isinstance(f, list) and f for f in i["facts"]), i["id"]
        if i.get("abstain"):
            assert not i["facts"] and not i["sources"], i["id"]
