"""The shipped dataset/ bank covers every dimension and every rubric section."""

from pathlib import Path

from seatbelt.datasets import DIMENSIONS, DatasetConfig, load_dataset
from seatbelt.judging.rubrics import RUBRICS, select_sections

ROOT = Path(__file__).parents[1] / "dataset"


def test_public_dataset_covers_every_section():
    ds = load_dataset(DatasetConfig(local_dir=str(ROOT)))
    by = ds.by_dimension()
    assert set(by) == set(DIMENSIONS)

    seen = {name: set() for name in DIMENSIONS}
    ids = [row.row_id for row in ds.rows]
    assert len(ids) == len(set(ids))
    for row in ds.rows:
        assert row.stage == "open_ended"
        sections = select_sections(RUBRICS[row.dimension], row)
        seen[row.dimension].add(sections[0].id)

    for name, rubric in RUBRICS.items():
        assert seen[name] == {section.id for section in rubric.sections}
