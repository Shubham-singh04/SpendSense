"""Ask SpendSense: a chat (typed or spoken) that answers questions about the logged-in user's own transactions."""
import streamlit as st

from src.assistant import HELP_TEXT, SUGGESTED_QUESTIONS, ask
from src.data_store import get_data
from src.ui import embed_html, empty_state, page_header, setup_page, source_banner
from src.voice import mic_html, speak_html

MAX_MESSAGES = 40

setup_page("Ask SpendSense", "💬")
page_header("Ask SpendSense", "Ask about your spending in plain English, by typing or speaking")
df = get_data()
source_banner()
if df.empty:
    empty_state("📂", "No data loaded", "Open the Transactions page to upload a CSV, then come back and ask questions.")
    st.stop()

st.caption("Answers come from your own transactions (all dates; the sidebar filters do not apply). This is a rule-based "
           "assistant, not a general AI: it understands the question types under 'What can I ask?' and says so when it can't help.")

history = st.session_state.setdefault("chat", [])
c1, c2 = st.columns([1, 1])
speak = c1.toggle("🔊 Read answers aloud", key="chat_speak")
if c2.button("Clear chat"):
    history.clear()
    st.rerun()

with st.expander("What can I ask?"):
    st.markdown(HELP_TEXT)

st.write("**Try one:**")
chips = st.columns(3)
for i, text in enumerate(SUGGESTED_QUESTIONS):
    if chips[i % 3].button(text, key=f"chip_{i}", width="stretch"):
        st.session_state["pending_q"] = text

embed_html(mic_html(), height=64)
st.caption("Voice input uses your browser's speech recognition (Chrome or Edge). In Chrome the audio is processed by Google's "
           "servers; typed questions never leave this app.")

question = st.session_state.pop("pending_q", None) or st.chat_input("Ask about your spending, for example: How much did I spend last month?")
spoken = None
if question:
    answer = ask(question, df)
    history.append({"role": "user", "text": question})
    history.append({"role": "assistant", "answer": answer})
    del history[:-MAX_MESSAGES]
    spoken = answer.text

for i, msg in enumerate(history):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["text"])
            continue
        a = msg["answer"]
        st.markdown(a.text)
        if a.table is not None and len(a.table):
            st.dataframe(a.table, hide_index=True, width="stretch")
        if a.chart is not None:
            st.plotly_chart(a.chart, key=f"chat_chart_{i}", width="stretch")

if spoken and speak:
    st.session_state["speak_nonce"] = st.session_state.get("speak_nonce", 0) + 1
    embed_html(speak_html(spoken, st.session_state["speak_nonce"]), height=1)
