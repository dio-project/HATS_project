import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer2.catboost_adapter import CatBoostPhaseModelAdapter
from hats_api.layer2.contracts import MarketPhase, PhaseDirection
from hats_api.layer2.dataset import PhaseTrainingExample, split_phase_dataset
from hats_api.layer2.inference import PhaseInferenceError
from hats_api.layer2.model_contract import PHASE_FEATURES
from hats_api.layer2.training import (
    PHASE_LABELS,
    PhaseTrainingConfig,
    PhaseTrainingError,
    train_catboost_phase_model,
)

BASE = datetime(2026, 1, 1, tzinfo=UTC)

class FakeCatBoost:
    def __init__(self, **kwargs):
        self.classes_ = list(PHASE_LABELS)
        self.parameters = kwargs
        self.fitted = False

    def fit(self, features, labels, **kwargs):
        self.fitted = True
        assert features
        assert labels
        assert kwargs["eval_set"][0]
        return self

    def predict_proba(self, features):
        return [[0.60, 0.10, 0.10, 0.10, 0.10] for _ in features]

    def get_best_iteration(self):
        return 321

    def save_model(self, path, format):
        assert format == "cbm"
        with open(path, "wb") as artifact:
            artifact.write(b"fake-catboost-model")


def make_split():
    examples = []
    for index in range(100):
        reference = BASE + timedelta(days=index)
        phase = MarketPhase(PHASE_LABELS[index % len(PHASE_LABELS)])
        examples.append(
            PhaseTrainingExample(
                symbol="EURUSD",
                source="train-feed",
                session_id=f"session-{index}",
                reference_time_utc=reference,
                label_end_utc=reference + timedelta(hours=4),
                features={name: Decimal("0.1") for name in PHASE_FEATURES},
                label=phase,
                direction=(
                    PhaseDirection.NEUTRAL
                    if phase is MarketPhase.NO_TRADE
                    else PhaseDirection.BULLISH
                ),
            )
        )
    return split_phase_dataset(
        examples,
        train_fraction=Decimal("0.60"),
        validation_fraction=Decimal("0.25"),
    )


def test_catboost_training_creates_immutable_candidate_and_calibration(tmp_path):
    artifact_path = tmp_path / "phase.cbm"
    report = train_catboost_phase_model(
        make_split(),
        model_id="phase-model",
        model_version="1.0.0",
        artifact_path=artifact_path,
        config=PhaseTrainingConfig(
            minimum_calibration_examples_per_class=2,
        ),
        model_factory=FakeCatBoost,
    )

    metadata_path = artifact_path.with_suffix(".cbm.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert report.status == "candidate"
    assert report.best_iteration == 321
    assert report.train_count > report.calibration_count
    assert report.artifact_sha256 == metadata["artifact_sha256"]
    assert metadata["status"] == "candidate"
    assert metadata["feature_names"] == list(PHASE_FEATURES)
    assert metadata["phase_labels"] == list(PHASE_LABELS)
    assert 0.05 <= report.calibration_temperature <= 10.0


def test_training_refuses_to_overwrite_existing_candidate(tmp_path):
    artifact_path = tmp_path / "phase.cbm"
    artifact_path.write_bytes(b"existing")
    with pytest.raises(PhaseTrainingError, match="immutable"):
        train_catboost_phase_model(
            make_split(),
            model_id="phase-model",
            model_version="1.0.0",
            artifact_path=artifact_path,
            config=PhaseTrainingConfig(minimum_calibration_examples_per_class=2),
            model_factory=FakeCatBoost,
        )


def test_catboost_serving_adapter_applies_temperature_and_validates_schema():
    adapter = CatBoostPhaseModelAdapter(
        FakeCatBoost(),
        model_id="phase-model",
        model_version="1.0.0",
        artifact_sha256="a" * 64,
        temperature=1.0,
        class_order=PHASE_LABELS,
    )
    probabilities = adapter.predict_calibrated_proba(
        {name: Decimal("0.1") for name in PHASE_FEATURES}
    )

    assert adapter.approved is True
    assert set(probabilities) == set(PHASE_LABELS)
    assert abs(sum(probabilities.values(), Decimal(0)) - Decimal(1)) < Decimal("0.000001")
    with pytest.raises(PhaseInferenceError, match="feature vector"):
        adapter.predict_calibrated_proba({"unknown": Decimal("0.1")})


def test_serving_adapter_rejects_unapproved_candidate_metadata(tmp_path):
    artifact = tmp_path / "candidate.cbm"
    artifact.write_bytes(b"candidate-model")
    metadata = {
        "status": "candidate",
        "schema_version": 1,
    }
    artifact.with_suffix(".cbm.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(PhaseInferenceError, match="not approved"):
        CatBoostPhaseModelAdapter.load(artifact)


def test_training_config_rejects_invalid_hyperparameters():
    with pytest.raises(PhaseTrainingError, match="depth"):
        PhaseTrainingConfig(depth=10)
    with pytest.raises(PhaseTrainingError, match="learning_rate"):
        PhaseTrainingConfig(learning_rate=float("nan"))



def test_approved_metadata_also_requires_deployment_digest_allowlist(
    tmp_path,
    monkeypatch,
):
    artifact = tmp_path / "approved.cbm"
    artifact.write_bytes(b"approved-model")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    metadata = {
        "status": "approved",
        "model_family": "catboost",
        "schema_version": 1,
        "feature_names": list(PHASE_FEATURES),
        "phase_labels": list(PHASE_LABELS),
        "feature_set_version": "core-v1",
        "feature_schema_version": 1,
        "artifact_sha256": digest,
    }
    artifact.with_suffix(".cbm.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    monkeypatch.delenv("HATS_LAYER2_APPROVED_ARTIFACT_SHA256", raising=False)

    with pytest.raises(PhaseInferenceError, match="approval allowlist"):
        CatBoostPhaseModelAdapter.load(artifact)
