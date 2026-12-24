import base64
import importlib.util
import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

import sinogate_client as client


ROOT = Path(__file__).resolve().parents[1]


def _make_png_bytes(color=(15, 106, 92)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _load_nodes_module():
    pkg_name = "sinogate_nodes_pkg"
    if pkg_name + ".nodes" in sys.modules:
        return sys.modules[pkg_name + ".nodes"]

    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(ROOT)]
    pkg.__package__ = pkg_name
    sys.modules[pkg_name] = pkg

    client_spec = importlib.util.spec_from_file_location(
        pkg_name + ".sinogate_client",
        ROOT / "sinogate_client.py",
    )
    client_mod = importlib.util.module_from_spec(client_spec)
    sys.modules[pkg_name + ".sinogate_client"] = client_mod
    assert client_spec.loader is not None
    client_spec.loader.exec_module(client_mod)

    nodes_spec = importlib.util.spec_from_file_location(
        pkg_name + ".nodes",
        ROOT / "nodes.py",
    )
    nodes_mod = importlib.util.module_from_spec(nodes_spec)
    sys.modules[pkg_name + ".nodes"] = nodes_mod
    assert nodes_spec.loader is not None
    nodes_spec.loader.exec_module(nodes_mod)
    return nodes_mod


class TestSinoGateClient(unittest.TestCase):
    def setUp(self):
        self._saved_env = {
            key: os.environ.get(key)
            for key in (
                client.OVERSEAS_BASE_URL_ENV,
                client.DOMESTIC_BASE_URL_ENV,
            )
        }
        for key in self._saved_env:
            os.environ.pop(key, None)

    def tearDown(self):
        for key, value in self._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_site_and_base_url_resolution(self):
        self.assertEqual(client.resolve_base_url(client.SITE_OPTIONS[0]), client.OVERSEAS_BASE_URL)
        self.assertEqual(client.resolve_base_url(client.SITE_OPTIONS[1]), client.DOMESTIC_BASE_URL)
        self.assertEqual(
            client.resolve_base_url(client.SITE_OPTIONS[0], "https://gw.example.com/v1/"),
            client.OVERSEAS_BASE_URL,
        )
        self.assertEqual(
            client.resolve_base_url(client.SITE_OPTIONS[0], "http://127.0.0.1:8188"),
            client.OVERSEAS_BASE_URL,
        )

    def test_operator_env_overrides_api_root(self):
        os.environ[client.OVERSEAS_BASE_URL_ENV] = "https://gateway.internal.example/v1/"
        os.environ[client.DOMESTIC_BASE_URL_ENV] = "https://cn-gateway.internal.example/v1/"
        self.assertEqual(
            client.resolve_base_url(client.SITE_OPTIONS[0]),
            "https://gateway.internal.example/v1",
        )
        self.assertEqual(
            client.resolve_base_url(client.SITE_OPTIONS[1]),
            "https://cn-gateway.internal.example/v1",
        )

    def test_operator_env_rejects_non_http_url(self):
        os.environ[client.OVERSEAS_BASE_URL_ENV] = "file:///etc/passwd"
        with self.assertRaises(RuntimeError):
            client.resolve_base_url(client.SITE_OPTIONS[0])

    def test_generate_images_and_tensor_conversion(self):
        png_b64 = base64.b64encode(_make_png_bytes()).decode("ascii")
        mock_resp = MagicMock(ok=True, status_code=200)
        mock_resp.json.return_value = {"data": [{"b64_json": png_b64}]}
        session = MagicMock()
        session.post.return_value = mock_resp

        images, urls = client.generate_images(
            base_url=client.OVERSEAS_BASE_URL,
            api_key="sk-sg-test",
            model="dola-seedream-5-5-261028",
            prompt="a glowing jade gate",
            session=session,
        )
        self.assertEqual(len(images), 1)
        self.assertEqual(urls, [])
        posted = session.post.call_args
        self.assertEqual(posted.kwargs["json"]["response_format"], "b64_json")
        tensor = client.pil_to_comfy_tensor(images)
        self.assertEqual(tuple(tensor.shape), (1, 16, 16, 3))

        data_url = client.comfy_tensor_to_data_url(tensor)
        self.assertTrue(data_url.startswith("data:image/png;base64,"))

    def test_image_url_download_allows_service_hosts(self):
        png = _make_png_bytes()
        mock_resp = MagicMock(ok=True, status_code=200)
        mock_resp.json.return_value = {
            "data": [{"url": "https://cdn.sinogate.ai/generated/demo.png"}]
        }
        img_resp = MagicMock(ok=True, status_code=200, content=png, is_redirect=False, headers={})
        session = MagicMock()
        session.post.return_value = mock_resp
        session.get.return_value = img_resp

        images, urls = client.generate_images(
            base_url=client.OVERSEAS_BASE_URL,
            api_key="sk-sg-test",
            model="dola-seedream-5-5-261028",
            prompt="a glowing jade gate",
            session=session,
        )
        self.assertEqual(len(images), 1)
        self.assertEqual(urls, ["https://cdn.sinogate.ai/generated/demo.png"])
        session.get.assert_called_once()
        self.assertEqual(session.get.call_args.args[0], "https://cdn.sinogate.ai/generated/demo.png")
        self.assertFalse(session.get.call_args.kwargs.get("allow_redirects", True))

    def test_image_url_download_rejects_foreign_and_local_hosts(self):
        session = MagicMock()
        for bad_url in (
            "https://evil.example/steal.png",
            "http://127.0.0.1/secret.png",
            "https://127.0.0.1/secret.png",
            "http://localhost:8188/internal.png",
            "file:///etc/passwd",
            "https://volces.com/tmp.png",
        ):
            mock_resp = MagicMock(ok=True, status_code=200)
            mock_resp.json.return_value = {"data": [{"url": bad_url}]}
            session.post.return_value = mock_resp
            session.get.reset_mock()
            with self.assertRaises(RuntimeError):
                client.generate_images(
                    base_url=client.OVERSEAS_BASE_URL,
                    api_key="sk-sg-test",
                    model="dola-seedream-5-5-261028",
                    prompt="a glowing jade gate",
                    session=session,
                )
            session.get.assert_not_called()

    def test_image_url_redirect_off_service_host_is_blocked(self):
        mock_resp = MagicMock(ok=True, status_code=200)
        mock_resp.json.return_value = {
            "data": [{"url": "https://api.sinogate.ai/v1/images/tmp.png"}]
        }
        redirect = MagicMock(
            ok=False,
            status_code=302,
            is_redirect=True,
            headers={"Location": "http://127.0.0.1/latest/meta-data"},
        )
        session = MagicMock()
        session.post.return_value = mock_resp
        session.get.return_value = redirect

        with self.assertRaises(RuntimeError):
            client.generate_images(
                base_url=client.OVERSEAS_BASE_URL,
                api_key="sk-sg-test",
                model="dola-seedream-5-5-261028",
                prompt="a glowing jade gate",
                session=session,
            )

    def test_generate_video_submit_poll_download(self):
        submit_resp = MagicMock(ok=True, status_code=200)
        submit_resp.json.return_value = {"id": "vid_comfy_1", "status": "queued"}

        poll_resp = MagicMock(ok=True, status_code=200)
        poll_resp.json.return_value = {"id": "vid_comfy_1", "status": "succeeded"}

        dl_resp = MagicMock(ok=True, status_code=200, content=b"fake-mp4-bytes")

        session = MagicMock()
        session.post.return_value = submit_resp
        session.get.side_effect = [poll_resp, dl_resp]

        mp4, job_id = client.generate_video(
            base_url=client.DOMESTIC_BASE_URL,
            api_key="sk-sg-cn",
            model="dreamina-seedance-2-0-fast-260128",
            prompt="cinematic aerial view of West Lake",
            poll_interval_seconds=0.01,
            domestic=True,
            session=session,
        )
        self.assertEqual(job_id, "vid_comfy_1")
        self.assertEqual(mp4, b"fake-mp4-bytes")

    def test_generate_video_rejects_unsafe_job_id(self):
        submit_resp = MagicMock(ok=True, status_code=200)
        submit_resp.json.return_value = {"id": "../../tmp/pwn", "status": "succeeded"}
        session = MagicMock()
        session.post.return_value = submit_resp

        with self.assertRaises(RuntimeError):
            client.generate_video(
                base_url=client.OVERSEAS_BASE_URL,
                api_key="sk-sg-test",
                model="dreamina-seedance-2-0-fast-260128",
                prompt="cinematic aerial view of West Lake",
                poll_interval_seconds=0.01,
                session=session,
            )
        session.get.assert_not_called()

    def test_video_output_path_stays_inside_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "output")
            path = client.resolve_video_output_path(out_dir, "sinogate_video", "vid_comfy_1")
            self.assertEqual(os.path.dirname(path), os.path.realpath(out_dir))
            self.assertTrue(path.endswith("sinogate_video_vid_comfy_1.mp4"))

            with self.assertRaises(RuntimeError):
                client.resolve_video_output_path(out_dir, "sinogate_video", "../escape")
            with self.assertRaises(RuntimeError):
                client.resolve_video_output_path(out_dir, "sinogate_video", "/tmp/abs")
            with self.assertRaises(RuntimeError):
                client.resolve_video_output_path(out_dir, "sinogate_video", "..")

    def test_chat_complete(self):
        resp = MagicMock(ok=True, status_code=200)
        resp.json.return_value = {
            "choices": [
                {"message": {"content": "Enhanced cinematic prompt", "reasoning_content": "Thinking..."}}
            ]
        }
        session = MagicMock()
        session.post.return_value = resp

        content, reasoning = client.chat_complete(
            base_url=client.OVERSEAS_BASE_URL,
            api_key="sk-sg-test",
            model="deepseek-v4-1-flash-261017",
            system_prompt="Enhance prompt",
            user_prompt="cat in rain",
            session=session,
        )
        self.assertEqual(content, "Enhanced cinematic prompt")
        self.assertEqual(reasoning, "Thinking...")


class TestSinoGateNodes(unittest.TestCase):
    def test_nodes_do_not_expose_custom_base_url_widget(self):
        nodes = _load_nodes_module()
        for cls in (nodes.SinoGateImageGen, nodes.SinoGateVideoGen, nodes.SinoGatePromptEnhance):
            optional = cls.INPUT_TYPES().get("optional") or {}
            self.assertNotIn("custom_base_url", optional)

    def test_video_node_writes_sanitized_path(self):
        nodes = _load_nodes_module()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "output")
            os.makedirs(out_dir, exist_ok=True)
            with patch.object(nodes, "_get_output_dir", return_value=out_dir), patch.object(
                nodes, "generate_video", return_value=(b"fake-mp4-bytes", "vid_comfy_1")
            ), patch.object(nodes, "resolve_api_key", return_value="sk-sg-test"):
                path, job_id = nodes.SinoGateVideoGen().generate(
                    prompt="west lake",
                    model="dreamina-seedance-2-0-fast-260128",
                    duration=5,
                    resolution="720p",
                    ratio="16:9",
                    site=client.SITE_OPTIONS[0],
                    custom_base_url="http://127.0.0.1:9",
                )
            self.assertEqual(job_id, "vid_comfy_1")
            self.assertEqual(os.path.dirname(path), os.path.realpath(out_dir))
            self.assertTrue(os.path.isfile(path))

            with patch.object(nodes, "_get_output_dir", return_value=out_dir), patch.object(
                nodes, "generate_video", return_value=(b"fake-mp4-bytes", "../../escape")
            ), patch.object(nodes, "resolve_api_key", return_value="sk-sg-test"):
                with self.assertRaises(RuntimeError):
                    nodes.SinoGateVideoGen().generate(
                        prompt="west lake",
                        model="dreamina-seedance-2-0-fast-260128",
                        duration=5,
                        resolution="720p",
                        ratio="16:9",
                        site=client.SITE_OPTIONS[0],
                    )
            escaped = os.path.join(tmp, "escape.mp4")
            self.assertFalse(os.path.exists(escaped))


if __name__ == "__main__":
    unittest.main()
