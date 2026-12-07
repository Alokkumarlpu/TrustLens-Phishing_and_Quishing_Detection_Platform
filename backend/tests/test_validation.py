import pytest

from app.validation import (
    UnsafeURLError,
    UploadRejectedError,
    sniff_image_type,
    validate_upload,
    validate_url,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1",  # TC-11
        "http://127.0.0.1:8000/api/health",
        "http://169.254.169.254",
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost",
        "http://foo.localhost",
        "http://0.0.0.0",
        "http://10.0.0.1",
        "http://172.16.0.1",
        "http://192.168.1.1",
        "http://100.64.0.1",  # CGNAT
        "http://[::1]",
        "http://[::ffff:127.0.0.1]",
        "http://[fd00:ec2::254]",
        "http://internal.test",  # resolves to 10.0.0.5
        "http://metadata.test",  # resolves to 169.254.169.254
        "http://mixed.test",  # one public + one loopback record
        "http://does-not-resolve.test",
        "ftp://example.com",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "example.com",
        "http://",
        "http://example.com:99999",
        "",
    ],
)
def test_rejects_unsafe_urls(url: str) -> None:
    with pytest.raises(UnsafeURLError):
        validate_url(url)


@pytest.mark.parametrize(
    ("url", "normalised"),
    [
        ("https://example.com", "https://example.com"),
        ("  HTTPS://EXAMPLE.com/Path?q=1 ", "https://example.com/Path?q=1"),
        ("http://user@example.com:8080/x", "http://user@example.com:8080/x"),
        ("http://93.184.215.14/", "http://93.184.215.14/"),
    ],
)
def test_accepts_public_urls(url: str, normalised: str) -> None:
    assert validate_url(url) == normalised


def test_rejects_overlong_url() -> None:
    with pytest.raises(UnsafeURLError):
        validate_url("https://example.com/" + "a" * 3000)


def test_sniff_image_types() -> None:
    assert sniff_image_type(PNG) == "image/png"
    assert sniff_image_type(b"\xff\xd8\xff\xe0rest") == "image/jpeg"
    assert sniff_image_type(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    assert sniff_image_type(b"GIF89a") is None


def test_upload_too_large() -> None:
    with pytest.raises(UploadRejectedError) as e:
        validate_upload(PNG + b"\x00" * 100, "image/png", max_bytes=50)
    assert e.value.status_code == 413


@pytest.mark.parametrize(
    ("data", "ctype"),
    [(b"%PDF-1.7 ...", "application/pdf"), (b"GIF89a....", "image/gif"), (b"hello", "text/plain")],
)
def test_upload_wrong_type(data: bytes, ctype: str) -> None:
    with pytest.raises(UploadRejectedError) as e:
        validate_upload(data, ctype, max_bytes=1000)
    assert e.value.status_code == 415


def test_upload_lying_content_type() -> None:
    with pytest.raises(UploadRejectedError) as e:
        validate_upload(b"<html>not an image</html>", "image/png", max_bytes=1000)
    assert e.value.status_code == 415
