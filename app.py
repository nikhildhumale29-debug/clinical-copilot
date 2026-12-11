"""ChatGPT-style Streamlit chatbot with SQLite conversation history.

Run:  streamlit run app.py

The LLM call lives in `stream_reply()`. It uses Groq if GROQ_API_KEY is set
(env var or .env file); otherwise it falls back to a placeholder reply so the
UI and database can be tested without any API key. Swap in your own model
(Gemini, OpenAI, your RAG agent, ...) by editing that one function.
"""

import os
import time

import streamlit as st

import db

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

MODEL = "openai/gpt-oss-120b"
SYSTEM_PROMPT = "You are a helpful assistant."

st.set_page_config(page_title="Chatbot", page_icon="💬", layout="centered")
db.init_db()

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None  # None = a new, not-yet-saved chat


# ---------------------------------------------------------------- LLM
def stream_reply(history: list[dict]):
    """Yield the assistant reply in chunks, given the saved message history."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        text = (
            "(Placeholder reply: set GROQ_API_KEY to talk to a real model.) "
            f"You said: {history[-1]['content']}"
        )
        for word in text.split(" "):
            yield word + " "
            time.sleep(0.02)
        return

    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + [
            {"role": m["role"], "content": m["content"]} for m in history
        ]
        stream = client.chat.completions.create(
            model=MODEL, messages=messages, stream=True
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except Exception as exc:  # show the error in the chat instead of crashing
        yield f"Sorry, the model call failed: {exc}"


# ------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("💬 Chats")
    if st.button("➕ New chat", use_container_width=True):
        st.session_state.conversation_id = None
        st.rerun()

    st.divider()
    for conv in db.list_conversations():
        is_active = conv["id"] == st.session_state.conversation_id
        col_title, col_del = st.columns([5, 1])
        if col_title.button(
            conv["title"],
            key=f"open_{conv['id']}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.conversation_id = conv["id"]
            st.rerun()
        if col_del.button("🗑", key=f"del_{conv['id']}", help="Delete chat"):
            db.delete_conversation(conv["id"])
            if is_active:
                st.session_state.conversation_id = None
            st.rerun()

# --------------------------------------------------------- chat area
conversation_id = st.session_state.conversation_id

if conversation_id is None:
    st.header("How can I help you today?")
else:
    for msg in db.get_messages(conversation_id):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

if prompt := st.chat_input("Message the chatbot..."):
    if conversation_id is None:
        title = prompt.strip().replace("\n", " ")[:40] or "New chat"
        conversation_id = db.create_conversation(title)
        st.session_state.conversation_id = conversation_id

    db.add_message(conversation_id, "user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    history = db.get_messages(conversation_id)
    with st.chat_message("assistant"):
        reply = st.write_stream(stream_reply(history))
    db.add_message(conversation_id, "assistant", reply)

    st.rerun()  # refresh the sidebar so the new chat shows up
