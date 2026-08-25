"""Pipeline registry.

The CLI discovers converters exclusively through :func:`get_pipelines` and
never imports concrete pipeline modules itself. Imports here must stay cheap:
heavy dependencies (TensorFlow, ESP-PPQ, ...) are imported lazily inside each
pipeline's ``convert()``, so the registry works on minimal installs.
"""

from __future__ import annotations

from shrinkray.pipelines.base import Artifact, Pipeline

__all__ = ["Artifact", "Pipeline", "get_pipelines"]


def get_pipelines() -> list[Pipeline]:
    """Instantiate every registered pipeline, in priority order.

    The first pipeline whose ``can_handle()`` returns True wins.
    """
    from shrinkray.pipelines.espdl import EspdlPipeline
    from shrinkray.pipelines.sklearn_c import SklearnCPipeline
    from shrinkray.pipelines.tflite_c import TfliteCPipeline

    return [TfliteCPipeline(), SklearnCPipeline(), EspdlPipeline()]
