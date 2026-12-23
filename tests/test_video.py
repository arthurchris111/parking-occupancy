"""Tests for the dashboard's video upload cache and result invalidation.

Both cover bugs that were real: every Streamlit rerun wrote another copy of the uploaded
video to /tmp, and swapping the layout left the old clip's results on screen under the
new layout's name.
"""

from pathlib import Path

from core.video import analysis_signature, cache_upload, content_id


def test_content_id_is_stable_and_content_dependent():
    assert content_id(b"abc") == content_id(b"abc")
    assert content_id(b"abc") != content_id(b"abd")
    assert len(content_id(b"abc")) == 16


def test_cache_upload_writes_once_per_distinct_file(tmp_path):
    raw = b"pretend this is an mp4"
    first = cache_upload(raw, "clip.MP4", cache_dir=tmp_path)
    assert first.is_file()
    assert first.suffix == ".mp4", "the suffix must be lower-cased and kept"

    second = cache_upload(raw, "clip.MP4", cache_dir=tmp_path)
    assert second == first
    assert second.read_bytes() == raw, "the same upload must not be rewritten"
    # Its timestamp IS refreshed on purpose: that is how pruning knows it was used.

    # A different video with the same name gets its own file.
    other = cache_upload(b"a different video", "clip.MP4", cache_dir=tmp_path)
    assert other != first
    assert other.is_file()


def test_cache_upload_creates_the_cache_directory(tmp_path):
    target = tmp_path / "does" / "not" / "exist"
    written = cache_upload(b"x", "v.mp4", cache_dir=target)
    assert written.is_file()


def test_reruns_of_the_same_upload_do_not_accumulate_files(tmp_path):
    raw = b"one clip, many reruns"
    for _ in range(5):
        cache_upload(raw, "clip.mp4", cache_dir=tmp_path)
    assert len(list(Path(tmp_path).iterdir())) == 1


def test_signature_changes_when_any_input_changes(tmp_path):
    base = analysis_signature("abc123", "Aerial top-down (demo photo)", "cnn.pt", 1.0, 154)

    assert base == analysis_signature("abc123", "Aerial top-down (demo photo)", "cnn.pt", 1.0, 154)
    # Every one of these invalidates the results on screen.
    assert base != analysis_signature("def456", "Aerial top-down (demo photo)", "cnn.pt", 1.0, 154)
    assert base != analysis_signature("abc123", "PKLot PUCPR (demo)", "cnn.pt", 1.0, 154)
    assert base != analysis_signature("abc123", "Aerial top-down (demo photo)", "mobilenet_v3.pt", 1.0, 154)
    assert base != analysis_signature("abc123", "Aerial top-down (demo photo)", "cnn.pt", 2.0, 154)
    assert base != analysis_signature("abc123", "Aerial top-down (demo photo)", "cnn.pt", 1.0, 100)
    # Two custom layouts can share a name and bay count; their coordinates must still differ.
    assert base != analysis_signature("abc123", "Aerial top-down (demo photo)", "cnn.pt", 1.0, 154,
                                      layout_hash="different-geometry")


def test_cache_evicts_the_oldest_files_over_the_size_limit(tmp_path):
    # Each fake video is 10 bytes; a 25-byte cache fits two of them.
    first = cache_upload(b"a" * 10, "one.mp4", cache_dir=tmp_path, max_bytes=25)
    second = cache_upload(b"b" * 10, "two.mp4", cache_dir=tmp_path, max_bytes=25)
    third = cache_upload(b"c" * 10, "three.mp4", cache_dir=tmp_path, max_bytes=25)

    remaining = sorted(p.name for p in tmp_path.iterdir())
    assert third.name in remaining, "the video just uploaded must never be pruned"
    assert len(remaining) == 2, f"expected two files to remain, got {remaining}"
    assert first.name not in remaining, "the least recently used file goes first"
    assert second.name in remaining


def test_cache_reuse_keeps_a_file_alive(tmp_path):
    first = cache_upload(b"a" * 10, "one.mp4", cache_dir=tmp_path, max_bytes=25)
    cache_upload(b"b" * 10, "two.mp4", cache_dir=tmp_path, max_bytes=25)
    # Re-uploading the first video marks it as used again, so the second is evicted next.
    cache_upload(b"a" * 10, "one.mp4", cache_dir=tmp_path, max_bytes=25)
    cache_upload(b"c" * 10, "three.mp4", cache_dir=tmp_path, max_bytes=25)
    assert first.is_file()
    assert not (tmp_path / "two.mp4").is_file()


def test_signature_is_hashable_so_session_state_can_store_it():
    sig = analysis_signature("abc", "Aerial", "cnn.pt", 1.0, 154)
    assert {sig: "results"}[sig] == "results"
