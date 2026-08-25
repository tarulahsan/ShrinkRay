"""Test fixtures: tiny models generated at runtime — never commit binaries.

Heavy/optional dependencies (tensorflow, onnx, sklearn) are imported lazily
inside each fixture and skipped when absent, so the rest of the suite still
runs on minimal installs.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

N_FEATURES = 10
N_CLASSES = 3


@pytest.fixture(scope="session")
def tiny_keras_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 2-layer Keras dense net trained 1 epoch on random data (.keras + .h5).

    Returns the .keras path; the .h5 sibling is also written for format tests.
    Skips if TensorFlow is not installed.
    """
    tf = pytest.importorskip("tensorflow", reason="TensorFlow not installed")
    rng = np.random.default_rng(42)
    x = rng.random((64, N_FEATURES), dtype=np.float32)
    y = rng.integers(0, N_CLASSES, size=64)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(N_FEATURES,)),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(N_CLASSES, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    model.fit(x, y, epochs=1, verbose=0)

    out = tmp_path_factory.mktemp("models")
    keras_path = out / "tiny.keras"
    h5_path = out / "tiny.h5"
    model.save(keras_path)
    model.save(h5_path)
    return keras_path


@pytest.fixture(scope="session")
def tiny_tflite_model(tiny_keras_model: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A float32 TFLite conversion of the tiny Keras fixture. Skips without TF."""
    tf = pytest.importorskip("tensorflow", reason="TensorFlow not installed")
    model = tf.keras.models.load_model(tiny_keras_model)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_bytes = converter.convert()
    out = tmp_path_factory.mktemp("models")
    path = out / "tiny.tflite"
    path.write_bytes(tflite_bytes)
    return path


@pytest.fixture(scope="session")
def tiny_sklearn_forest(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A tiny RandomForestClassifier pickled to disk. Skips without sklearn."""
    pytest.importorskip("sklearn", reason="scikit-learn not installed")
    from sklearn.ensemble import RandomForestClassifier  # noqa: PLC0415

    rng = np.random.default_rng(42)
    x = rng.random((60, 4))
    y = rng.integers(0, 2, size=60)
    forest = RandomForestClassifier(n_estimators=3, max_depth=3, random_state=42)
    forest.fit(x, y)

    out = tmp_path_factory.mktemp("models")
    path = out / "tiny_forest.pkl"
    with path.open("wb") as fh:
        pickle.dump(forest, fh)
    return path


@pytest.fixture(scope="session")
def tiny_onnx_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A minimal ONNX graph (one Gemm node). Skips without the onnx package."""
    onnx = pytest.importorskip("onnx", reason="onnx not installed")

    rng = np.random.default_rng(42)
    weights = rng.random((N_FEATURES, N_CLASSES)).astype(np.float32)
    w_init = onnx.helper.make_tensor("W", onnx.TensorProto.FLOAT, [N_FEATURES, N_CLASSES], weights)
    node = onnx.helper.make_node("Gemm", inputs=["X", "W"], outputs=["Y"])
    graph = onnx.helper.make_graph(
        [node],
        "tiny-gemm",
        inputs=[onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, N_FEATURES])],
        outputs=[onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, N_CLASSES])],
        initializer=[w_init],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])
    out = tmp_path_factory.mktemp("models")
    path = out / "tiny.onnx"
    onnx.save(model, path)
    return path
