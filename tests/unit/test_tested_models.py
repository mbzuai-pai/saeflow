"""The tested-model table must stay internally consistent.

``scripts/verify_zoo.py`` checks the table against the Hub, which needs network
and a GPU. These checks need neither: they catch the errors that come from
editing the table by hand -- a family that no adapter serves, a hook name that
contradicts its own layer index, a duplicate row.
"""

from __future__ import annotations

import pytest

import saeflow as sf
from saeflow.backbone.zoo import FAMILIES


def test_the_table_is_not_empty():
    assert len(sf.TESTED_MODELS) > 15


@pytest.mark.parametrize("entry", sf.TESTED_MODELS, ids=lambda e: e.model)
def test_every_row_names_a_family_some_adapter_serves(entry):
    assert entry.family in {*FAMILIES, "pipeline"}


@pytest.mark.parametrize("entry", sf.TESTED_MODELS, ids=lambda e: e.model)
def test_every_row_is_plausible(entry):
    assert entry.d_model > 0
    assert entry.layer >= 0
    assert entry.note, "a row with no note tells the reader nothing they could not guess"


@pytest.mark.parametrize("entry", sf.TESTED_MODELS, ids=lambda e: e.model)
def test_the_hook_name_agrees_with_the_layer(entry):
    # The adapters name hooks <prefix>_<index>; a row claiming otherwise was
    # edited without re-running the verifier.
    assert entry.hook.endswith(f"_{entry.layer}"), entry.hook


@pytest.mark.parametrize("entry", sf.tested_models("pipeline"), ids=lambda e: e.model)
def test_a_pipeline_row_records_the_call_that_produced_it(entry):
    # A pipeline cannot be driven without sampling arguments, so a row without
    # them is not reproducible.
    assert "num_inference_steps" in entry.call_kwargs


def test_no_model_appears_twice():
    models = [entry.model for entry in sf.TESTED_MODELS]
    assert len(models) == len(set(models))


def test_rows_are_grouped_by_family_and_ordered_by_width():
    # The docstring claims this ordering, and the docs page renders it as given.
    seen: list[str] = []
    for family, group in _grouped(sf.TESTED_MODELS):
        assert family not in seen, f"{family} appears in two separate groups"
        seen.append(family)
        widths = [entry.d_model for entry in group]
        assert widths == sorted(widths), f"{family} widths out of order: {widths}"


def _grouped(entries):
    """Yield ``(family, rows)`` in table order, without reordering anything."""
    current: list = []
    family = None
    for entry in entries:
        if entry.family != family:
            if current:
                yield family, current
            family, current = entry.family, []
        current.append(entry)
    if current:
        yield family, current


def test_filtering_by_family_returns_only_that_family():
    for family in {entry.family for entry in sf.TESTED_MODELS}:
        rows = sf.tested_models(family)
        assert rows and all(entry.family == family for entry in rows)


def test_filtering_by_nothing_returns_everything():
    assert sf.tested_models() == sf.TESTED_MODELS


def test_a_row_round_trips_through_its_mapping():
    entry = sf.TESTED_MODELS[0]
    assert sf.TestedModel(**entry.as_dict()) == entry


def test_every_family_the_dispatcher_serves_has_at_least_one_tested_model():
    """A family with no verified model is a claim nobody has checked."""
    untested = sorted({*FAMILIES, "pipeline"} - {e.family for e in sf.TESTED_MODELS})
    assert not untested, f"no tested model for {untested}"


def _guide() -> str:
    from pathlib import Path

    return (Path(__file__).resolve().parents[2] / "docs" / "guides" / "models.md").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("entry", sf.TESTED_MODELS, ids=lambda e: e.model)
def test_every_tested_model_is_listed_in_the_guide(entry):
    """The tables were generated from this registry once; they must stay in sync.

    A row added here and not there is a model nobody reading the site knows was
    checked, which defeats the point of checking it.
    """
    guide = _guide()
    assert f"`{entry.model}`" in guide, f"{entry.model} is not in docs/guides/models.md"
    row = next(line for line in guide.splitlines() if f"`{entry.model}`" in line)
    assert f"| {entry.d_model} |" in row, f"the guide's width for {entry.model} is stale: {row}"
    assert f"`{entry.hook}`" in row, f"the guide's hook for {entry.model} is stale: {row}"


def test_the_guide_lists_no_model_that_is_not_tested():
    import re

    listed = set(re.findall(r"^\| `([\w./-]+/[\w./-]+)` \| \d+ \|", _guide(), re.M))
    assert listed - {entry.model for entry in sf.TESTED_MODELS} == set()
