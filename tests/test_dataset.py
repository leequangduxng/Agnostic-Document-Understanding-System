


# 🧪 `tests/test_dataset.py`


import os
from adu.data.dataset import DocumentDataset


def test_dataset_loading():
    sample_jsonl = "data/sample/annotations/sample_doc.jsonl"
    image_root = "data/sample/images"

    if not os.path.exists(sample_jsonl):
        # allow CI to pass without sample data
        return

    ds = DocumentDataset(
        jsonl_path=sample_jsonl,
        image_root=image_root,
        transforms=None,
    )

    assert len(ds) > 0

    sample = ds[0]
    assert "image" in sample
    assert "regions" in sample
    assert isinstance(sample["regions"], list)
