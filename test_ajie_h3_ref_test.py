from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
if str(DIRECTORY) not in sys.path:
    sys.path.insert(0, str(DIRECTORY))
SPEC = importlib.util.spec_from_file_location(
    "ajie_h3_5s_ref_test", DIRECTORY / "ajie_h3_5s_ref_test.py"
)
assert SPEC is not None and SPEC.loader is not None
h3_test = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(h3_test)


def object_info() -> dict[str, object]:
    value: dict[str, object] = {node: {} for node in h3_test.REQUIRED_LOCAL_NODES}
    value["CLIPLoader"] = {
        "input": {
            "required": {
                "clip_name": [[h3_test.DEFAULT_CLIP_MODEL]],
            }
        }
    }
    value["VAELoader"] = {
        "input": {
            "required": {
                "vae_name": [
                    [h3_test.DEFAULT_VIDEO_VAE, h3_test.DEFAULT_AUDIO_VAE]
                ],
            }
        }
    }
    value["LoadImage"] = {"input": {"required": {"image": [[]]}}}
    return value


class PromptAndParameterTests(unittest.TestCase):
    def test_default_prompt_has_the_h3_field_order(self):
        prompt = h3_test.load_h3_prompt(h3_test.DEFAULT_PROMPT_FILE)
        self.assertLess(
            prompt.index("integrated_multimodal_description:"),
            prompt.index("overall_soundscape:"),
        )
        self.assertLess(
            prompt.index("overall_soundscape:"),
            prompt.index("non_diegetic_music:"),
        )

    def test_five_second_h3_parameters_are_valid(self):
        h3_test.validate_h3_parameters(512, 288, 124, 10)
        for frames in (120, 125, 363):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                h3_test.validate_h3_parameters(512, 288, frames, 10)

    def test_reference_manifest_is_portable_and_redacted(self):
        manifest_path = DIRECTORY / "h3-5s-reference" / "manifest.json"
        text = manifest_path.read_text(encoding="utf-8")
        value = __import__("json").loads(text)
        self.assertTrue(value["portable"])
        for forbidden in (
            "task_id",
            "input_file",
            "latent_file",
            "local_comfy",
            "tasks/windows",
            "C:\\\\Users",
        ):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, text)


class CapabilityTests(unittest.TestCase):
    def test_requires_bridge_nodes_and_exact_models(self):
        h3_test.validate_local_h3_capabilities(
            object_info(),
            clip_model=h3_test.DEFAULT_CLIP_MODEL,
            video_vae=h3_test.DEFAULT_VIDEO_VAE,
            audio_vae=h3_test.DEFAULT_AUDIO_VAE,
        )
        missing = object_info()
        del missing["SaveH3Conditioning"]
        with self.assertRaises(h3_test.H3TestError):
            h3_test.validate_local_h3_capabilities(
                missing,
                clip_model=h3_test.DEFAULT_CLIP_MODEL,
                video_vae=h3_test.DEFAULT_VIDEO_VAE,
                audio_vae=h3_test.DEFAULT_AUDIO_VAE,
            )


class GraphTests(unittest.TestCase):
    def test_encode_graph_has_no_local_dit_sampler(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, "conditioning.pt")
            graph = h3_test.build_encode_graph(
                prompt="test prompt",
                output_path=output,
                width=512,
                height=288,
                frames=124,
                clip_model=h3_test.DEFAULT_CLIP_MODEL,
                video_vae=h3_test.DEFAULT_VIDEO_VAE,
                audio_vae=h3_test.DEFAULT_AUDIO_VAE,
            )
        classes = {node["class_type"] for node in graph.values()}
        self.assertEqual(
            {"CLIPLoader", "VAELoader", "MiniMaxH3ImageToVideo", "SaveH3Conditioning"},
            classes,
        )
        self.assertNotIn("UNETLoader", classes)
        self.assertNotIn("SamplerCustomAdvanced", classes)
        conditioning = next(
            node for node in graph.values() if node["class_type"] == "MiniMaxH3ImageToVideo"
        )
        self.assertEqual(124, conditioning["inputs"]["length"])

    def test_reference_encode_graph_uses_ref2va_node(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, "conditioning.pt")
            graph = h3_test.build_encode_graph(
                prompt="test prompt",
                output_path=output,
                width=512,
                height=288,
                frames=124,
                clip_model=h3_test.DEFAULT_CLIP_MODEL,
                video_vae=h3_test.DEFAULT_VIDEO_VAE,
                audio_vae=h3_test.DEFAULT_AUDIO_VAE,
                reference_image_names=["ajie-front.png", "ajie-side.png"],
            )
        classes = {node["class_type"] for node in graph.values()}
        self.assertIn("MiniMaxH3ReferenceToVideo", classes)
        self.assertNotIn("MiniMaxH3ImageToVideo", classes)
        reference = next(
            node
            for node in graph.values()
            if node["class_type"] == "MiniMaxH3ReferenceToVideo"
        )
        self.assertEqual(
            "ajie-front.png",
            graph["4"]["inputs"]["image"],
        )
        self.assertEqual("ajie-side.png", graph["5"]["inputs"]["image"])
        self.assertEqual(["4", 0], reference["inputs"]["ref_images.ref_image_0"])
        self.assertEqual(["5", 0], reference["inputs"]["ref_images.ref_image_1"])
        self.assertEqual("max", reference["inputs"]["ref_image_size"])

    def test_decode_graph_restores_video_and_audio_without_dit(self):
        graph = h3_test.build_decode_graph(
            latent_path=Path("Z:/latent.pt"),
            filename_prefix="AjieH3/test",
            video_vae=h3_test.DEFAULT_VIDEO_VAE,
            audio_vae=h3_test.DEFAULT_AUDIO_VAE,
            fps=6.2,
        )
        classes = {node["class_type"] for node in graph.values()}
        self.assertTrue(
            {"LoadH3AVLatent", "VAEDecode", "VAEDecodeAudio", "CreateVideo", "SaveVideo"}
            <= classes
        )
        self.assertNotIn("UNETLoader", classes)
        self.assertNotIn("SamplerCustomAdvanced", classes)


if __name__ == "__main__":
    unittest.main()
