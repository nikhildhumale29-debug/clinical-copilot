import sqlite3

import pytest

import db


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Every test gets its own empty database file, so real chat history is never touched."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test_chat.db")
    db.init_db()


def test_create_and_list_conversations():
    cid = db.create_conversation("Warfarin question")
    conversations = db.list_conversations()
    assert len(conversations) == 1
    assert conversations[0]["id"] == cid
    assert conversations[0]["title"] == "Warfarin question"


def test_default_conversation_title():
    db.create_conversation()
    assert db.list_conversations()[0]["title"] == "New chat"


def test_rename_conversation():
    cid = db.create_conversation("Old")
    db.rename_conversation(cid, "New")
    assert db.list_conversations()[0]["title"] == "New"


def test_messages_come_back_in_order():
    cid = db.create_conversation()
    db.add_message(cid, "user", "hello")
    db.add_message(cid, "assistant", "hi there")
    messages = db.get_messages(cid)
    assert [(m["role"], m["content"]) for m in messages] == [
        ("user", "hello"),
        ("assistant", "hi there"),
    ]


def test_invalid_role_is_rejected():
    cid = db.create_conversation()
    with pytest.raises(sqlite3.IntegrityError):
        db.add_message(cid, "robot", "beep")


def test_message_for_missing_conversation_is_rejected():
    with pytest.raises(sqlite3.IntegrityError):
        db.add_message(999, "user", "orphan")


def test_deleting_a_conversation_deletes_its_messages():
    cid = db.create_conversation()
    db.add_message(cid, "user", "hello")
    db.delete_conversation(cid)
    assert db.list_conversations() == []
    assert db.get_messages(cid) == []
