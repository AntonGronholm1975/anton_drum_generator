"""Dataset manifest building: ties guitar features, drum transcriptions, and
band/album/song metadata into one table of trainable examples with train/val/test
splits (see `drum_generator.dataset.manifest`)."""

from drum_generator.dataset.manifest import (
    DEFAULT_TEST_FRACTION,
    DEFAULT_VAL_FRACTION,
    VALID_GROUP_BY,
    DatasetEntry,
    assign_splits,
    build_manifest,
    load_manifest,
    save_manifest,
)

__all__ = [
    "DatasetEntry",
    "build_manifest",
    "assign_splits",
    "save_manifest",
    "load_manifest",
    "DEFAULT_VAL_FRACTION",
    "DEFAULT_TEST_FRACTION",
    "VALID_GROUP_BY",
]
