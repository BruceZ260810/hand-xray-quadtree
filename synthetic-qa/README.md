# CPU smoke tests

Run `python synthetic-qa/run.py` from the repository root after installing dependencies. For preprocessing alone, append `--data-only`.

- [make_fixture.py](make_fixture.py) generates 8 training, 4 validation and 4 test images with shuffled category IDs.
- [check_frozen.py](check_frozen.py) checks exact canvas coverage, patch bounds, constant images and cache agreement for six layouts and budgets.
- [negative.py](negative.py) checks duplicate or missing labels, patient overlap, cross-center ID reuse and image dimensions.
- [run.py](run.py) executes the five-seed runner for one epoch per configuration, exports 60 prediction sets, calculates the paired statistics and validates the outputs.

The full test needs temporary space for model checkpoints. The temporary directory is cleared at exit. These tests exercise the pipeline without evaluating clinical performance or GPU timing. See the [Windows adapter](windows/) for platform-specific details.
