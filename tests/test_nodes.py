import base64
import io
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np
from PIL import Image

import sinogate_client as client


def _make_png_bytes(color=(15, 106, 92)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="PNG")
    return buf.getvalue()


class TestSinoGateClient(unittest.TestCase):
    def test_site_and_base_url_resolution(self):
        self.assertEqual(client.resolve_base_url(client.SITE_OPTIONS[0]), client.OVERSEAS_BASE_URL)
        self.assertEqual(client.resolve_base_url(client.SITE_OPTIONS[1]), client.DOMESTIC_BASE_URL)
        self.assertEqual(
            client.resolve_base_url(client.SITE_OPTIONS[0], "https://gw.example.com/v1/"),
            "https://gw.example.com/v1",
        )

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
        tensor = client.pil_to_comfy_tensor(images)
        self.assertEqual(tuple(tensor.shape), (1, 16, 16, 3))

        data_url = client.comfy_tensor_to_data_url(tensor)
        self.assertTrue(data_url.startswith("data:image/png;base64,"))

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


if __name__ == "__main__":
    unittest.main()
