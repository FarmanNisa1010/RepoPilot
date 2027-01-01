"""Optional MongoDB Atlas persistence. The app works without this module's service."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any


class MongoMemoryError(RuntimeError):
    """Raised for optional long-term memory connectivity or storage problems."""


class MongoMemoryStore:
    """Store lightweight preferences and repository history per opaque profile ID."""

    def __init__(self, connection_uri: str, database_name: str = "repopilot_ai") -> None:
        if not connection_uri or not connection_uri.strip():
            raise MongoMemoryError("Enter a MongoDB Atlas connection URI first.")
        try:
            from pymongo import MongoClient
            from pymongo.errors import PyMongoError
        except ImportError as exc:
            raise MongoMemoryError("MongoDB support is not installed. Install requirements.txt and retry.") from exc

        self._pymongo_error = PyMongoError
        try:
            self.client = MongoClient(
                connection_uri.strip(),
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
                socketTimeoutMS=8000,
                appname="RepoPilot-AI",
            )
            self.client.admin.command("ping")
            self.collection = self.client[database_name]["profiles"]
        except PyMongoError as exc:
            raise MongoMemoryError("Could not connect to MongoDB Atlas. Check the URI, network access list and database user.") from exc

    @staticmethod
    def _profile_hash(profile_id: str) -> str:
        value = (profile_id or "").strip()
        if len(value) < 20:
            raise MongoMemoryError("Use a private profile ID of at least 20 characters. A generated UUID is recommended.")
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def load_profile(self, profile_id: str) -> dict[str, Any]:
        digest = self._profile_hash(profile_id)
        try:
            document = self.collection.find_one({"profile_hash": digest}, {"_id": 0})
        except self._pymongo_error as exc:
            raise MongoMemoryError("MongoDB could not read this profile.") from exc
        return document or {"preferences": {}, "repositories": []}

    def save_preferences(self, profile_id: str, preferences: dict[str, Any]) -> None:
        digest = self._profile_hash(profile_id)
        safe_preferences = {
            str(key): str(value)[:120]
            for key, value in preferences.items()
            if key in {"preferred_model", "response_style"}
        }
        try:
            self.collection.update_one(
                {"profile_hash": digest},
                {
                    "$set": {
                        "preferences": safe_preferences,
                        "updated_at": datetime.now(timezone.utc),
                    },
                    "$setOnInsert": {"created_at": datetime.now(timezone.utc)},
                },
                upsert=True,
            )
        except self._pymongo_error as exc:
            raise MongoMemoryError("MongoDB could not save profile preferences.") from exc

    def save_repository(self, profile_id: str, repository: dict[str, Any]) -> None:
        digest = self._profile_hash(profile_id)
        entry = {
            "url": str(repository.get("url", ""))[:400],
            "name": str(repository.get("name", ""))[:200],
            "stars": int(repository.get("stars", 0) or 0),
            "analyzed_at": datetime.now(timezone.utc),
        }
        if not entry["url"]:
            return
        try:
            self.collection.update_one(
                {"profile_hash": digest},
                {
                    "$addToSet": {"repositories": {"url": entry["url"], "name": entry["name"]}},
                    "$set": {"last_analyzed_at": entry["analyzed_at"], "updated_at": entry["analyzed_at"]},
                    "$setOnInsert": {"created_at": entry["analyzed_at"]},
                },
                upsert=True,
            )
            self.collection.update_one(
                {"profile_hash": digest, "repositories.url": entry["url"]},
                {"$set": {"repositories.$.stars": entry["stars"], "repositories.$.analyzed_at": entry["analyzed_at"]}},
            )
        except self._pymongo_error as exc:
            raise MongoMemoryError("MongoDB could not save this repository to long-term memory.") from exc

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass
