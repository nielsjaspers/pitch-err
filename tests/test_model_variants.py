from __future__ import annotations

import pytest

from filler_classify.model import (
    BINARY_LABELS,
    MODEL_VARIANTS,
    build_model,
    import_torch,
    label_for_loaded_labels,
    label_for_variant,
    labels_for_variant,
)


def test_variant_label_sets_and_target_mapping() -> None:
    assert "baseline3" in MODEL_VARIANTS
    assert "binary" in MODEL_VARIANTS
    assert "strong_cnn" in MODEL_VARIANTS
    assert labels_for_variant("baseline3") == ("filler", "speech", "noise")
    assert labels_for_variant("strong_cnn") == ("filler", "speech", "noise")
    assert labels_for_variant("binary") == BINARY_LABELS
    assert label_for_variant("filler", "binary") == "filler"
    assert label_for_variant("speech", "binary") == "non_filler"
    assert label_for_variant("noise", "binary") == "non_filler"
    assert label_for_loaded_labels("speech", ["filler", "non_filler"]) == "non_filler"


def test_unknown_variant_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported model variant"):
        labels_for_variant("transformer")


def test_model_variants_preserve_log_mel_input_contract() -> None:
    torch = import_torch()
    for variant in MODEL_VARIANTS:
        labels = labels_for_variant(variant)
        model = build_model(variant, num_classes=len(labels))
        output = model(torch.zeros(2, 1, 64, 98, dtype=torch.float32))
        assert tuple(output.shape) == (2, len(labels))


def test_strong_model_can_be_torchscript_traced() -> None:
    torch = import_torch()
    labels = labels_for_variant("strong_cnn")
    model = build_model("strong_cnn", num_classes=len(labels))
    traced = torch.jit.trace(model.eval(), torch.zeros(1, 1, 64, 98, dtype=torch.float32))
    output = traced(torch.zeros(1, 1, 64, 98, dtype=torch.float32))
    assert tuple(output.shape) == (1, len(labels))
