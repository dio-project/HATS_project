"""Layer 2 tactical market-phase identification contracts and services."""

from hats_api.layer2.catboost_adapter import CatBoostPhaseModelAdapter
from hats_api.layer2.classification import (
    PhaseClassificationError,
    PhaseDecisionPolicy,
    classify_phase,
    normalized_entropy,
)
from hats_api.layer2.contracts import (
    Layer2PhasePrediction,
    MarketPhase,
    PhaseDirection,
    PhasePublicationStatus,
)
from hats_api.layer2.dataset import (
    PhaseDatasetError,
    PhaseDatasetSplit,
    PhaseTrainingExample,
    build_phase_training_example,
    split_phase_dataset,
)
from hats_api.layer2.inference import (
    Layer2InferenceService,
    PhaseInferenceError,
    PhaseModelAdapter,
)
from hats_api.layer2.labeling import (
    BrokerSessionResolver,
    PhaseLabelBuildResult,
    PhaseLabelingError,
    PhaseLabelingService,
)
from hats_api.layer2.labels import (
    PhaseLabelBar,
    PhaseLabelConfig,
    PhaseLabelContext,
    PhaseLabelCosts,
    PhaseLabelError,
    PhaseLabelResult,
    label_market_phase,
)
from hats_api.layer2.model_contract import (
    PHASE_FEATURES,
    build_phase_model_contract,
)
from hats_api.layer2.persistence import (
    Layer2PersistenceConflict,
    Layer2PersistenceError,
    Layer2PersistenceResult,
    Layer2PhaseStore,
)
from hats_api.layer2.training import (
    PhaseTrainingConfig,
    PhaseTrainingError,
    PhaseTrainingReport,
    train_catboost_phase_model,
)

__all__ = [
    "PHASE_FEATURES",
    "BrokerSessionResolver",
    "CatBoostPhaseModelAdapter",
    "Layer2InferenceService",
    "Layer2PersistenceConflict",
    "Layer2PersistenceError",
    "Layer2PersistenceResult",
    "Layer2PhasePrediction",
    "Layer2PhaseStore",
    "MarketPhase",
    "PhaseClassificationError",
    "PhaseDatasetError",
    "PhaseDatasetSplit",
    "PhaseDecisionPolicy",
    "PhaseDirection",
    "PhaseInferenceError",
    "PhaseLabelBar",
    "PhaseLabelBuildResult",
    "PhaseLabelConfig",
    "PhaseLabelContext",
    "PhaseLabelCosts",
    "PhaseLabelError",
    "PhaseLabelResult",
    "PhaseLabelingError",
    "PhaseLabelingService",
    "PhaseModelAdapter",
    "PhasePublicationStatus",
    "PhaseTrainingConfig",
    "PhaseTrainingError",
    "PhaseTrainingExample",
    "PhaseTrainingReport",
    "build_phase_model_contract",
    "build_phase_training_example",
    "classify_phase",
    "label_market_phase",
    "normalized_entropy",
    "split_phase_dataset",
    "train_catboost_phase_model",
]
