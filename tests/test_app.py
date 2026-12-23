import io

import pytest

pytest.importorskip("flask")
pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from app import create_app  # noqa: E402


class FakeCaptioner:
    def __init__(self, text="a dog runs"):
        self.text = text

    def caption(self, image):
        return self.text


def client(text="a dog runs"):
    return create_app(FakeCaptioner(text)).test_client()


def image_bytes(fmt="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(buffer, fmt)
    return buffer.getvalue()


def post(c, data, name="x.png"):
    return c.post("/", data={"image": (io.BytesIO(data), name)}, content_type="multipart/form-data")


def test_home_and_security_headers():
    response = client().get("/")
    assert response.status_code == 200
    assert "default-src 'self'" in response.headers["Content-Security-Policy"]


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_valid_image_is_captioned(fmt):
    response = post(client(), image_bytes(fmt))
    assert response.status_code == 200
    assert b"a dog runs" in response.data


@pytest.mark.parametrize("data", [b"", b"<svg onload=alert(1)>", b"<html></html>", image_bytes("GIF")])
def test_bad_uploads_are_rejected(data):
    assert post(client(), data).status_code == 400


def test_oversized_upload():
    assert post(client(), b"0" * (6 * 1024 * 1024)).status_code == 413


def test_missing_field():
    assert client().post("/", data={}).status_code == 400


def test_empty_caption_is_not_invented():
    assert b"could not describe" in post(client(""), image_bytes()).data


def test_health():
    assert client().get("/health").status_code == 200


def test_rate_limit():
    c = client()
    codes = [post(c, image_bytes()).status_code for _ in range(21)]
    assert codes[:20] == [200] * 20
    assert codes[20] == 429
