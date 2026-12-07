"""Input validation: SSRF-safe URL checks and image upload checks.

NOTE: this is input validation only. CLAUDE.md design risk 3 still applies: the sandbox must
also enforce egress rules at the network level (DNS rebinding, redirects to private ranges).
"""

from __future__ import annotations

import hashlib
import ipaddress
import socket
from collections.abc import Callable
from urllib.parse import urlsplit, urlunsplit

ALLOWED_SCHEMES = frozenset({"http", "https"})
BLOCKED_HOSTNAMES = frozenset({"localhost", "localhost.localdomain", "metadata.google.internal"})
# Explicit cloud metadata endpoints (most are also non-global and blocked anyway).
METADATA_IPS = frozenset(
    ipaddress.ip_address(a) for a in ("169.254.169.254", "fd00:ec2::254", "100.100.100.200")
)

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
Resolver = Callable[[str], list[str]]


class UnsafeURLError(ValueError):
    """Raised when a URL is malformed or points at a non-public address."""


class UploadRejectedError(ValueError):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def resolve_host(host: str) -> list[str]:
    """Resolve a hostname to all of its IP addresses (A and AAAA)."""
    infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    return sorted({str(info[4][0]) for info in infos})


def is_public_ip(ip: IPAddress) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip in METADATA_IPS:
        return False
    # is_global is False for private, loopback, link-local, CGNAT, reserved, unspecified...
    return ip.is_global and not ip.is_multicast


def validate_url(raw: str, *, max_length: int = 2048, resolver: Resolver | None = None) -> str:
    """Return the normalised URL, or raise UnsafeURLError.

    Every address the host resolves to must be public; one private record is enough to reject
    (this defeats records that mix public and private addresses).
    """
    url = raw.strip()
    if not url:
        raise UnsafeURLError("URL is empty")
    if len(url) > max_length:
        raise UnsafeURLError(f"URL is longer than {max_length} characters")

    try:
        parts = urlsplit(url)
        _ = parts.port  # raises ValueError for an invalid port
    except ValueError as exc:
        raise UnsafeURLError("URL is malformed") from exc

    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise UnsafeURLError("only http and https URLs are allowed")

    host = (parts.hostname or "").rstrip(".")
    if not host:
        raise UnsafeURLError("URL has no host")
    try:
        ascii_host = host.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise UnsafeURLError("URL host is not a valid domain name") from exc
    if ascii_host in BLOCKED_HOSTNAMES or ascii_host.endswith(".localhost"):
        raise UnsafeURLError("URL points to a local or internal address")

    try:
        addresses = [ipaddress.ip_address(ascii_host)]
    except ValueError:
        resolve = resolver if resolver is not None else resolve_host
        try:
            addresses = [ipaddress.ip_address(a.split("%")[0]) for a in resolve(ascii_host)]
        except (OSError, UnicodeError, ValueError) as exc:
            raise UnsafeURLError("URL host could not be resolved") from exc

    if not addresses:
        raise UnsafeURLError("URL host could not be resolved")
    if not all(is_public_ip(a) for a in addresses):
        raise UnsafeURLError("URL points to a private, loopback, link-local or metadata address")

    # Rebuild netloc with the lower-cased ASCII host; keep userinfo (it is a phishing signal).
    userinfo = parts.netloc.rsplit("@", 1)[0] + "@" if "@" in parts.netloc else ""
    host_part = f"[{ascii_host}]" if ":" in ascii_host else ascii_host
    port_part = f":{parts.port}" if parts.port is not None else ""
    netloc = f"{userinfo}{host_part}{port_part}"
    return urlunsplit((scheme, netloc, parts.path, parts.query, parts.fragment))


def sha256_hex(data: bytes | str) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


# ---- uploads ------------------------------------------------------------------------------

ALLOWED_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/webp"})


def sniff_image_type(data: bytes) -> str | None:
    """Identify PNG / JPEG / WEBP from magic bytes. The declared Content-Type is not trusted."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def validate_upload(data: bytes, declared_type: str | None, *, max_bytes: int) -> str:
    """Return the sniffed MIME type, or raise UploadRejectedError (413 / 415 / 400)."""
    if len(data) > max_bytes:
        raise UploadRejectedError(413, f"file is larger than {max_bytes // (1024 * 1024)} MB")
    if not data:
        raise UploadRejectedError(400, "file is empty")
    declared = (declared_type or "").split(";")[0].strip().lower()
    if declared and declared != "application/octet-stream" and declared not in ALLOWED_IMAGE_TYPES:
        raise UploadRejectedError(415, "only PNG, JPG and WEBP images are accepted")
    sniffed = sniff_image_type(data)
    if sniffed is None:
        raise UploadRejectedError(415, "only PNG, JPG and WEBP images are accepted")
    return sniffed
