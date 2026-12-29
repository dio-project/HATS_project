from __future__ import annotations

import hashlib

import pytest

from hats_api.layer2.artifact_store import (
    Layer2ArtifactStoreError,
    Layer2LocalArtifactStore,
)
from hats_api.layer2.training import (
    Layer2LightGBMConfig,
    Layer2TrainingError,
    _fit_temperature,
    _softmax_temperature,
)


def test_layer2_artifact_store_is_content_addressed_and_idempotent(tmp_path):
    store = Layer2LocalArtifactStore(tmp_path)
    artifact = b"trusted-layer2-model-artifact"
    digest = hashlib.sha256(artifact).hexdigest()

    assert store.put(artifact) == digest
    assert store.put(artifact, expected_sha256=digest) == digest
    assert store.get(digest) == artifact


def test_layer2_artifact_store_rejects_wrong_digest_and_corruption(tmp_path):
    store = Layer2LocalArtifactStore(tmp_path)
    artifact = b"model"
    digest = store.put(artifact)

    with pytest.raises(Layer2ArtifactStoreError, match="expected digest"):
        store.put(b"different", expected_sha256=digest)

    path = tmp_path / digest[:2] / f"{digest}.artifact"
    path.write_bytes(b"corrupted")
    with pytest.raises(Layer2ArtifactStoreError, match="integrity"):
        store.get(digest)


def test_layer2_artifact_store_rejects_missing_and_invalid_digest(tmp_path):
    store = Layer2LocalArtifactStore(tmp_path)

    with pytest.raises(ValueError, match="SHA-256"):
        store.get("../invalid")

    with pytest.raises(Layer2ArtifactStoreError, match="not stored"):
        store.get("a" * 64)


def test_layer2_training_config_validates_model_and_calibration_parameters():
    config = Layer2LightGBMConfig(
        model_id="layer2-phase",
        model_version="candidate-1",
    )

    assert config.n_estimators == 500
    assert config.num_leaves == 15
    assert config.random_state == 42

    with pytest.raises(Layer2TrainingError, match="learning_rate"):
        Layer2LightGBMConfig(
            model_id="layer2-phase",
            model_version="candidate-2",
            learning_rate=0,
        )
    with pytest.raises(Layer2TrainingError, match="temperature bounds"):
        Layer2LightGBMConfig(
            model_id="layer2-phase",
            model_version="candidate-3",
            calibration_min_temperature=4,
            calibration_max_temperature=1,
        )


def test_temperature_scaling_returns_normalized_probabilities():
    calibrated = _softmax_temperature((0.8, 0.1, 0.05, 0.03, 0.01, 0.01), 1.5)

    assert len(calibrated) == 6
    assert sum(calibrated) == pytest.approx(1.0)
    assert all(0 <= value <= 1 for value in calibrated)


def test_temperature_fitting_uses_only_supplied_validation_probabilities():
    rows = (
        (0.80, 0.10, 0.04, 0.03, 0.02, 0.01),
        (0.10, 0.80, 0.04, 0.03, 0.02, 0.01),
        (0.04, 0.10, 0.80, 0.03, 0.02, 0.01),
        (0.04, 0.10, 0.03, 0.80, 0.02, 0.01),
        (0.04, 0.10, 0.03, 0.02, 0.80, 0.01),
        (0.04, 0.10, 0.03, 0.02, 0.01, 0.80),
    )
    labels = (0, 1, 2, 3, 4, 5)

    temperature = _fit_temperature(
        rows,
        labels,
        minimum=0.25,
        maximum=4.0,
        grid_points=151,
    )

    assert 0.25 < temperature < 4.0
