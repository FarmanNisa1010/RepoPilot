"""GitHub REST client for public repositories, with caching and optional auth."""

from __future__ import annotations

import base64
import binascii
import copy
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import requests


GITHUB_API_ROOT = "https://api.github.com"
GITHUB_API_VERSION = "2026-03-10"

# Public repository data changes relatively slowly. A process-wide cache avoids
# spending the small anonymous quota when a user re-runs the same analysis or
# when CrewAI calls a tool after the dashboard has already fetched the data.
_CACHE_TTL_SECONDS = 15 * 60
_CACHE_MAX_ITEMS = 512
_RESPONSE_CACHE: dict[str, tuple[float, Any]] = {}
_CACHE_LOCK = threading.RLock()


class GitHubAPIError(RuntimeError):
    """Raised when GitHub cannot return the requested public repository data."""


def _read_cached(endpoint: str) -> Any | None:
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _RESPONSE_CACHE.get(endpoint)
        if entry is None:
            return None
        saved_at, payload = entry
        if now - saved_at > _CACHE_TTL_SECONDS:
            _RESPONSE_CACHE.pop(endpoint, None)
            return None
        return copy.deepcopy(payload)


def _write_cached(endpoint: str, payload: Any) -> None:
    now = time.monotonic()
    with _CACHE_LOCK:
        # Remove expired items first so the cache remains bounded.
        expired = [
            key for key, (saved_at, _) in _RESPONSE_CACHE.items()
            if now - saved_at > _CACHE_TTL_SECONDS
        ]
        for key in expired:
            _RESPONSE_CACHE.pop(key, None)
        if len(_RESPONSE_CACHE) >= _CACHE_MAX_ITEMS:
            oldest_key = min(_RESPONSE_CACHE, key=lambda key: _RESPONSE_CACHE[key][0])
            _RESPONSE_CACHE.pop(oldest_key, None)
        _RESPONSE_CACHE[endpoint] = (now, copy.deepcopy(payload))


class GitHubClient:
    """GitHub REST client; public repositories work without a token.

    Supplying an optional personal access token raises the standard REST API
    primary limit from 60 unauthenticated requests/hour/IP to 5,000/hour/user.
    The token is held only in this client instance and is never logged or saved.
    """

    def __init__(self, timeout: int = 18, token: str | None = None) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": GITHUB_API_VERSION,
                "User-Agent": "RepoPilot-AI-Repository-Analyst",
            }
        )
        clean_token = (token or "").strip()
        if clean_token:
            self.session.headers["Authorization"] = f"Bearer {clean_token}"

    @staticmethod
    def parse_repository_url(value: str) -> tuple[str, str]:
        """Accept a GitHub repository URL or owner/repo and return owner, repo."""
        candidate = (value or "").strip()
        if not candidate:
            raise ValueError(
                "Enter a GitHub repository URL, for example https://github.com/psf/requests."
            )
        if "://" not in candidate:
            candidate = f"https://{candidate}"
        parsed = urlparse(candidate)
        hostname = (parsed.hostname or "").lower()
        if hostname not in {"github.com", "www.github.com"}:
            raise ValueError("Please enter a repository hosted on github.com.")

        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) != 2:
            raise ValueError(
                "Use the repository root URL only, such as https://github.com/owner/repo."
            )
        owner, repo = parts
        repo = re.sub(r"\.git$", "", repo, flags=re.IGNORECASE)
        if not owner or not repo or owner in {".", ".."} or repo in {".", ".."}:
            raise ValueError("The GitHub repository URL is not valid.")
        return owner, repo

    @classmethod
    def canonical_url(cls, value: str) -> str:
        owner, repo = cls.parse_repository_url(value)
        return f"https://github.com/{owner}/{repo}"

    @staticmethod
    def _rate_limit_message(response: requests.Response) -> str:
        reset = response.headers.get("X-RateLimit-Reset")
        reset_text = ""
        if reset:
            try:
                reset_dt = datetime.fromtimestamp(int(reset), tz=timezone.utc)
                reset_text = f" The rate limit resets at {reset_dt:%Y-%m-%d %H:%M:%S UTC}."
            except (TypeError, ValueError, OSError, OverflowError):
                reset_text = f" The reset timestamp is {reset}."
        return (
            "GitHub API rate limit reached. Anonymous requests are limited to 60 per hour "
            "per public IP. Wait until the reset time or add an optional GitHub token in the sidebar."
            + reset_text
        )

    def _get(self, endpoint: str) -> Any:
        # Cached public data can safely be shared between authenticated and
        # unauthenticated clients because the app only requests public fields.
        cached = _read_cached(endpoint)
        if cached is not None:
            return cached

        url = f"{GITHUB_API_ROOT}{endpoint}"
        try:
            response = self.session.get(url, timeout=self.timeout)
        except requests.Timeout as exc:
            raise GitHubAPIError(
                "GitHub did not respond in time. Please try again."
            ) from exc
        except requests.RequestException as exc:
            raise GitHubAPIError(
                "Could not connect to GitHub. Check your internet connection and retry."
            ) from exc

        body_text = response.text or ""
        if response.status_code in {403, 429}:
            remaining = response.headers.get("X-RateLimit-Remaining")
            message_lower = body_text.lower()
            if remaining == "0" or "rate limit" in message_lower or response.status_code == 429:
                raise GitHubAPIError(self._rate_limit_message(response))
            raise GitHubAPIError(
                "GitHub denied this request. The repository may be unavailable or temporarily restricted."
            )
        if response.status_code == 401:
            raise GitHubAPIError(
                "GitHub rejected the optional token. Check that it is valid, or clear the token to use anonymous access."
            )
        if response.status_code == 404:
            raise GitHubAPIError(
                "Repository or README not found. Check that the repository is public and the URL is correct."
            )
        if response.status_code == 451:
            raise GitHubAPIError(
                "GitHub cannot provide this resource because of a legal restriction."
            )
        if response.status_code >= 500:
            raise GitHubAPIError(
                "GitHub is temporarily unavailable. Please try again shortly."
            )
        if not response.ok:
            raise GitHubAPIError(
                f"GitHub returned HTTP {response.status_code}: {body_text[:240]}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise GitHubAPIError(
                "GitHub returned a response that could not be read as JSON."
            ) from exc
        _write_cached(endpoint, payload)
        return payload

    def get_repository(self, repository_url: str) -> dict[str, Any]:
        owner, repo = self.parse_repository_url(repository_url)
        data = self._get(f"/repos/{owner}/{repo}")
        return {
            "name": data.get("full_name") or f"{owner}/{repo}",
            "description": data.get("description") or "No repository description provided.",
            "owner": (data.get("owner") or {}).get("login", owner),
            "owner_url": (data.get("owner") or {}).get("html_url", f"https://github.com/{owner}"),
            "url": data.get("html_url", self.canonical_url(repository_url)),
            "stars": int(data.get("stargazers_count") or 0),
            "forks": int(data.get("forks_count") or 0),
            "open_issues": int(data.get("open_issues_count") or 0),
            "watchers": int(data.get("watchers_count") or 0),
            "default_branch": data.get("default_branch") or "main",
            "created_at": data.get("created_at"),
            "updated_at": data.get("updated_at"),
            "license": ((data.get("license") or {}).get("spdx_id") or "Not specified"),
            "visibility": data.get("visibility", "public"),
        }

    def get_languages(self, repository_url: str) -> dict[str, Any]:
        owner, repo = self.parse_repository_url(repository_url)
        raw = self._get(f"/repos/{owner}/{repo}/languages")
        byte_counts = {
            str(name): int(size)
            for name, size in raw.items()
            if isinstance(size, (int, float))
        }
        total = sum(byte_counts.values())
        rows = [
            {
                "language": name,
                "bytes": size,
                "percentage": round((size / total) * 100, 2) if total else 0.0,
            }
            for name, size in sorted(
                byte_counts.items(), key=lambda item: item[1], reverse=True
            )
        ]
        return {"languages": rows, "total_bytes": total}

    def get_readme(self, repository_url: str, max_characters: int = 24_000) -> dict[str, Any]:
        owner, repo = self.parse_repository_url(repository_url)
        try:
            data = self._get(f"/repos/{owner}/{repo}/readme")
        except GitHubAPIError as exc:
            if "not found" in str(exc).lower():
                return {
                    "available": False,
                    "filename": None,
                    "content": "",
                    "message": "This repository does not have a README accessible through GitHub.",
                }
            raise

        encoded = data.get("content") or ""
        encoding = data.get("encoding") or "base64"
        if encoding == "base64":
            try:
                content = base64.b64decode(encoded.replace("\n", "")).decode(
                    "utf-8", errors="replace"
                )
            except (binascii.Error, ValueError) as exc:
                raise GitHubAPIError(
                    "GitHub returned README content that could not be decoded."
                ) from exc
        else:
            content = str(encoded)

        original_length = len(content)
        was_truncated = original_length > max_characters
        if was_truncated:
            content = content[:max_characters] + "\n\n[README truncated for analysis.]"
        return {
            "available": True,
            "filename": data.get("name") or "README",
            "path": data.get("path") or "README.md",
            "html_url": data.get("html_url") or f"https://github.com/{owner}/{repo}",
            "content": content,
            "original_characters": original_length,
            "truncated": was_truncated,
        }
