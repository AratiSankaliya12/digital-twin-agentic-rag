from agent_module.agent import assets_fingerprint


def make_assets(tmp_path, files):
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return str(tmp_path)


def test_same_files_same_fingerprint(tmp_path):
    folder = make_assets(tmp_path, {"resume.md": "skills: python", "notes.txt": "hi"})
    assert assets_fingerprint(folder) == assets_fingerprint(folder)


def test_edited_file_changes_fingerprint(tmp_path):
    folder = make_assets(tmp_path, {"resume.md": "skills: python"})
    before = assets_fingerprint(folder)
    (tmp_path / "resume.md").write_text("skills: python, node.js")
    assert assets_fingerprint(folder) != before


def test_added_file_changes_fingerprint(tmp_path):
    folder = make_assets(tmp_path, {"resume.md": "skills: python"})
    before = assets_fingerprint(folder)
    (tmp_path / "new_project.md").write_text("bank system")
    assert assets_fingerprint(folder) != before


def test_removed_file_changes_fingerprint(tmp_path):
    folder = make_assets(tmp_path, {"a.md": "one", "b.md": "two"})
    before = assets_fingerprint(folder)
    (tmp_path / "b.md").unlink()
    assert assets_fingerprint(folder) != before


def test_renamed_file_changes_fingerprint(tmp_path):
    folder = make_assets(tmp_path, {"old.md": "same content"})
    before = assets_fingerprint(folder)
    (tmp_path / "old.md").rename(tmp_path / "new.md")
    assert assets_fingerprint(folder) != before


def test_nested_folder_is_included(tmp_path):
    folder = make_assets(tmp_path, {"projects/bank.md": "v1"})
    before = assets_fingerprint(folder)
    (tmp_path / "projects" / "bank.md").write_text("v2")
    assert assets_fingerprint(folder) != before
