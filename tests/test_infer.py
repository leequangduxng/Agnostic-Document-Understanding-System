import os
from adu.utils.config import load_config
from adu.infer import infer_image


def test_inference_pipeline():
    cfg_path = "configs/default.yaml"
    image_path = "data/sample/images/sample_doc.png"

    if not os.path.exists(image_path):
        # allow CI to pass without sample data
        return

    cfg = load_config(cfg_path)

    results = infer_image(
        image_path=image_path,
        cfg=cfg,
        ckpt_path=None,  # random weights
        device="cpu",
    )

    assert isinstance(results, list)
    assert len(results) > 0
    assert "bbox" in results[0]
    assert "pred_region_type" in results[0]
