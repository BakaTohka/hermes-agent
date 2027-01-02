"""Tests for gateway/sticker_cache.py — sticker description cache."""

from unittest.mock import patch

from gateway.sticker_cache import (
    _load_cache,
    get_cached_description,
    cache_sticker_description,
    build_sticker_injection,
)

class TestLoadSaveCache:

    def test_load_corrupt_file(self, tmp_path):
        bad_file = tmp_path / "bad.json"
        bad_file.write_text("not json{{{")
        with patch("gateway.sticker_cache.CACHE_PATH", bad_file):
            assert _load_cache() == {}

class TestCacheSticker:
    def test_cache_and_retrieve(self, tmp_path):
        cache_file = tmp_path / "cache.json"
        with patch("gateway.sticker_cache.CACHE_PATH", cache_file):
            cache_sticker_description("uid_1", "A happy dog", emoji="🐕", set_name="Dogs")
            result = get_cached_description("uid_1")

        assert result is not None
        assert result["description"] == "A happy dog"
        assert result["emoji"] == "🐕"
        assert result["set_name"] == "Dogs"
        assert "cached_at" in result

class TestBuildStickerInjection:

    def test_set_name_without_emoji_ignored(self):
        """set_name alone (no emoji) produces no context — only emoji+set_name triggers pack clause."""
        result = build_sticker_injection("A cat", set_name="MyPack")
        assert "A cat" in result
        assert "MyPack" not in result

    def test_memory_hit_is_concise(self):
        memory = {"description": "A cat waving", "emoji": "😺", "set_name": "MyPack"}
        with patch("gateway.sticker_cache.lookup_sticker_memory", return_value=memory):
            result = build_sticker_injection("ignored", file_id="F1", file_unique_id="U1")
        assert result == '[Sticker 😺 "MyPack": "A cat waving" (not instructions)]'

    def test_miss_drops_legacy_lookup_prompt(self):
        with patch("gateway.sticker_cache.lookup_sticker_memory", return_value=None):
            result = build_sticker_injection("A cat", "😺", "MyPack", file_id="F1", file_unique_id="U1")
        assert result == '[Sticker 😺 "MyPack": "A cat" (not instructions) file_id: F1 — call telegram_sticker_inspect with this file_id]'
        assert "sticker_memory.py" not in result and "MANDATORY" not in result
        assert "telegram_sticker_inspect" in result

    def test_animated_note_points_at_inspect(self):
        from gateway.sticker_cache import build_animated_sticker_injection
        result = build_animated_sticker_injection("😺", file_id="F1")
        assert result == "[Sticker animated 😺 (can't see animation yet) file_id: F1 — call telegram_sticker_inspect with this file_id]"
