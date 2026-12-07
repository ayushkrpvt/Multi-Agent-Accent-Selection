import ipaddress
import socket
from urllib.parse import urlparse


class URLValidationError(ValueError):
    """Raised when a media URL is unsafe or invalid."""


def _is_forbidden_ip(ip_address: str) -> bool:
    ip = ipaddress.ip_address(ip_address)

    return any(
        [
            ip.is_private,
            ip.is_loopback,
            ip.is_link_local,
            ip.is_multicast,
            ip.is_reserved,
            ip.is_unspecified,
        ]
    )


def _resolve_hostname(hostname: str) -> set[str]:
    try:
        address_info = socket.getaddrinfo(
            hostname,
            None,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise URLValidationError(
            f"Unable to resolve hostname: {hostname}"
        ) from exc

    resolved_ips = {
        item[4][0]
        for item in address_info
    }

    if not resolved_ips:
        raise URLValidationError(
            f"No IP address was found for hostname: {hostname}"
        )

    return resolved_ips


def identify_source_type(hostname: str, path: str) -> str:
    hostname = hostname.lower()
    path = path.lower()

    if hostname in {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
    }:
        return "youtube"

    if hostname in {
        "loom.com",
        "www.loom.com",
    }:
        return "loom"

    media_extensions = (
        ".mp4",
        ".webm",
        ".mov",
        ".mkv",
        ".m4a",
        ".mp3",
        ".wav",
        ".ogg",
    )

    if path.endswith(media_extensions):
        return "direct_media"

    return "supported_web_url"


def validate_public_media_url(url: str) -> dict:
    if not isinstance(url, str):
        raise URLValidationError("The URL must be a string.")

    url = url.strip()

    if not url:
        raise URLValidationError("The URL cannot be empty.")

    if len(url) > 2048:
        raise URLValidationError(
            "The URL exceeds the maximum permitted length."
        )

    parsed = urlparse(url)

    if parsed.scheme not in {"http", "https"}:
        raise URLValidationError(
            "Only HTTP and HTTPS URLs are permitted."
        )

    if not parsed.hostname:
        raise URLValidationError(
            "The URL does not contain a valid hostname."
        )

    if parsed.username or parsed.password:
        raise URLValidationError(
            "URLs containing usernames or passwords are not permitted."
        )

    hostname = parsed.hostname.lower()

    if hostname in {
        "localhost",
        "localhost.localdomain",
    }:
        raise URLValidationError(
            "Localhost URLs are not permitted."
        )

    try:
        direct_ip = ipaddress.ip_address(hostname)
    except ValueError:
        direct_ip = None

    if direct_ip and _is_forbidden_ip(str(direct_ip)):
        raise URLValidationError(
            "Private or local IP addresses are not permitted."
        )

    resolved_ips = _resolve_hostname(hostname)

    for resolved_ip in resolved_ips:
        if _is_forbidden_ip(resolved_ip):
            raise URLValidationError(
                "The URL resolves to a private or local address."
            )

    source_type = identify_source_type(
        hostname=hostname,
        path=parsed.path,
    )

    return {
        "url": url,
        "hostname": hostname,
        "source_type": source_type,
        "resolved_ips": sorted(resolved_ips),
    }