from collections import defaultdict
from pathlib import Path

from tests.conftest import annotation_xml
from training.manifest import read_manifest, summarize, write_manifest
from training.pklot import build_dataset, find_images, parse_annotation


def test_parse_annotation_keeps_missing_labels_as_none(tmp_path):
    xml = tmp_path / "a.xml"
    xml.write_text(annotation_xml([True, False, None, True]))
    spaces = parse_annotation(xml)
    assert [s.occupied for s in spaces] == [True, False, None, True]
    assert spaces[0].points.shape == (4, 2)


def test_find_images_metadata_and_step(fake_pklot):
    images = find_images(fake_pklot)
    assert len(images) == 24
    assert {im.lot for im in images} == {"LOTA", "LOTB"}
    assert {im.weather for im in images} == {"sunny", "rainy"}
    assert len(find_images(fake_pklot, image_step=2)) == 12


def test_build_dataset_has_no_day_in_two_splits(fake_pklot, tmp_path):
    out = tmp_path / "processed"
    records = build_dataset(fake_pklot, out, workers=1)
    assert len(records) == 24 * 4

    splits_per_day = defaultdict(set)
    for r in records:
        splits_per_day[(r.lot, r.date)].add(r.split)
    assert all(len(s) == 1 for s in splits_per_day.values())

    manifest = out / "manifest.csv"
    write_manifest(records, manifest)
    back = read_manifest(manifest)
    assert len(back) == len(records)
    assert all(Path(r.path).is_file() for r in back)
    assert set(summarize(back)) == {"train", "val", "test"}


def test_corrupt_xml_is_skipped(fake_pklot, tmp_path):
    bad = next(fake_pklot.rglob("*.xml"))
    bad.write_text("<parking><space")
    records = build_dataset(fake_pklot, tmp_path / "out", workers=1)
    assert len(records) == 23 * 4
