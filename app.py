import streamlit as st
from chatbot import PersonalSLMAssistant

st.set_page_config(page_title="Hariharasudhan Personal SLM", page_icon="🤖", layout="centered")
st.title("Hariharasudhan Personal SLM Assistant")
st.caption("Grounded on your personal profile & Q&A dataset (v2.0)")

with st.sidebar:
    st.header("Settings")
    use_slm = st.checkbox("Use local Hugging Face SLM", value=False)
    model_name = st.text_input(
        "Hugging Face model ID",
        value="Qwen/Qwen2.5-0.5B-Instruct",
        disabled=not use_slm,
    )
    st.markdown("---")
    st.markdown("**Sample questions:**")
    st.markdown("- What is your name?\n- What are you studying?\n- Tell me about your projects\n- What is your GitHub?\n- What is your LinkedIn?")


@st.cache_resource
def get_assistant(slm_name: str | None) -> PersonalSLMAssistant:
    return PersonalSLMAssistant(slm_model_name=slm_name)


assistant = get_assistant(model_name if use_slm else None)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me anything about Hariharasudhan."}
    ]

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question about Hariharasudhan..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    result = assistant.answer(prompt, use_slm=use_slm)
    reply = result["answer"]
    with st.chat_message("assistant"):
        st.markdown(reply)
        st.caption(f"Mode: `{result['mode']}` | Confidence: `{result['score']:.2f}`")

    st.session_state.messages.append({"role": "assistant", "content": reply})
