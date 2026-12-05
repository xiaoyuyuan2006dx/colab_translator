---
description: Project-specific invariants and local verification rules for TaroColabTrans (colab_translator).
---

# TaroColabTrans Workspace Rules

## Local Mock UI Preview & Testing
- **Offline Unit Tests**: Run `python3 -m unittest discover -s tests -v`.
- **Local Gradio Mock Preview**: System `python3` does not have `gradio` installed; use `uv`'s offline cache instead:
  ```bash
  uv run --offline --with gradio python -m ui.app --mock --port 7860
  ```
- **Git Hygiene**: Never commit local untracked `tests/test.log`.

## Name Protection & Translation Pipeline Invariants
- **Interval-Based Arbitration Only**: Resolve overlapping terms strictly by source character offsets with explicit priority `manual (temp, 3) > work (2) > auto (1)`. Never apply global `str.replace()` across a chunk during placeholder masking.
- **Registry vs. Bare-Lock Separation**: Keep `DocumentNameRegistry` (known full names and conditional vocative stems) separate from global bare-stem locks. Never globally bare-lock ambiguous everyday hiragana nouns (e.g., `こと`, `もの`, `ひと`).
- **Single-Pass Restoration & Interval QC**: Restore `Nxx` placeholders via a single-pass regex callback (handling halfwidth/fullwidth and preventing `N10`/`N100` prefix collisions), validate expected occurrence counts, and pass exact restored intervals to QC (`evaluate_qc_flags` / `postprocess_chunk_text`).
- **Retry Selection**: Never allow empty or refusal outputs to beat a usable retry, and prioritize placeholder integrity over heuristic flags.
- **UI Controller Boundary**: Keep `WorkbenchController` methods in `ui/app.py` pure Python (return plain values; convert to `gr.update(...)` only inside `build_gradio_app` event wrappers).
