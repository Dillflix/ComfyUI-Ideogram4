from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


class _ProgressBar:
  def update_absolute(self, _value):
    pass


def _load_nodes_module():
  comfy = types.ModuleType("comfy")
  comfy_utils = types.ModuleType("comfy.utils")
  comfy_utils.ProgressBar = _ProgressBar
  comfy.utils = comfy_utils

  module_path = Path(__file__).parents[1] / "nodes.py"
  spec = importlib.util.spec_from_file_location(
    "ideogram4_comfy_test_nodes", module_path
  )
  if spec is None or spec.loader is None:
    raise RuntimeError(f"Unable to load {module_path}")
  module = importlib.util.module_from_spec(spec)
  with (
    mock.patch.dict(
      os.environ,
      {
        "IDEOGRAM4_DIFFUSION_DEVICE": "cuda:3",
        "IDEOGRAM4_TEXT_DEVICE": "cuda:7",
      },
    ),
    mock.patch.dict(
      sys.modules,
      {"comfy": comfy, "comfy.utils": comfy_utils},
    ),
  ):
    spec.loader.exec_module(module)
  return module


class DeviceRoutingTests(unittest.TestCase):
  def test_loader_passes_devices_and_separates_cache_key(self) -> None:
    nodes = _load_nodes_module()
    captured: dict[str, object] = {}

    class FakeConfig:
      def __init__(self, **kwargs):
        captured["config"] = kwargs

    class FakePipeline:
      @classmethod
      def from_pretrained(cls, **kwargs):
        captured["pipeline_kwargs"] = kwargs
        return object()

    loader = nodes.Ideogram4PipelineLoader()
    loader._CACHE = {}
    with (
      mock.patch.object(nodes.torch.cuda, "is_available", return_value=True),
      mock.patch.object(nodes, "_apply_hf_token"),
      mock.patch.object(
        nodes,
        "_load_pipeline_classes",
        return_value=(FakePipeline, FakeConfig),
      ),
      mock.patch.object(nodes, "_progress", return_value=_ProgressBar()),
      mock.patch.object(nodes, "_send_progress_text"),
    ):
      loader.load("4.0 NF4")

    pipeline_kwargs = captured["pipeline_kwargs"]
    self.assertEqual(pipeline_kwargs["device"], "cuda:3")
    self.assertEqual(pipeline_kwargs["text_device"], "cuda:7")
    self.assertIn(
      (
        "4.0 NF4",
        "ideogram-ai/ideogram-4-nf4",
        "",
        "cuda:3",
        "cuda:7",
      ),
      loader._CACHE,
    )


if __name__ == "__main__":
  unittest.main()
