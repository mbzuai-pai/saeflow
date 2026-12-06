"""Every Python snippet in the documentation must run, or say why it cannot.

A snippet that does not execute is worse than no snippet: it is an instruction
to do something that fails, published on the front page. This test extracts
every fenced ``python`` block from the README and the guides and runs it.

A block that genuinely cannot run -- it needs a network download, a GPU, or is
an illustrative fragment -- opts out with an HTML comment on the line before
it, which is invisible in the rendered page::

    <!-- skip: needs a model download -->
    ```python
    backbone = sf.CausalLMBackbone.from_pretrained("EleutherAI/pythia-70m", layers=[3])
    ```

Opting out is a deliberate act with a stated reason, so the default pressure is
toward examples that work.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests._helpers.docs import ROOT, Snippet, collect_snippets

SNIPPETS = collect_snippets()
PAGES = sorted({s.path for s in SNIPPETS})


def test_documentation_was_found():
    assert len(SNIPPETS) > 20, f"only found {len(SNIPPETS)} snippets; the extractor is broken"


@pytest.mark.parametrize("snippet", SNIPPETS, ids=[s.id for s in SNIPPETS])
def test_snippet_parses(snippet: Snippet):
    # Even a skipped snippet must be valid Python; a syntax error is never
    # something a reader should copy.
    compile(snippet.code, snippet.id, "exec")


@pytest.mark.parametrize("page", PAGES, ids=[str(p.relative_to(ROOT)) for p in PAGES])
def test_page_snippets_run_in_order(page: Path, tmp_path, monkeypatch):
    """Run a page's snippets in sequence, sharing one namespace.

    That is how a reader uses a page: a later block may reasonably build on a
    name an earlier one defined. Running each block in isolation would force
    every example to repeat its imports, which makes the docs worse.
    """
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {"__name__": "__doc_snippet__"}
    # Snippets that register a custom SAE are undone by the autouse registry
    # fixture in tests/conftest.py, so they cannot leak into later tests.
    for snippet in [s for s in SNIPPETS if s.path == page]:
        if snippet.skip is not None:
            continue
        try:
            exec(compile(snippet.code, snippet.id, "exec"), namespace)
        except Exception as exc:
            pytest.fail(
                f"{snippet.id} does not run: {type(exc).__name__}: {exc}\n"
                f"--- snippet ---\n{snippet.code}\n"
                "If it cannot run, precede the fence with <!-- skip: reason -->."
            )
