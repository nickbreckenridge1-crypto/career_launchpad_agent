import streamlit as st
from pypdf import PdfReader
from career_agent import create_chat_history, ask_coach

company_logo = "images/launchpad_logo.svg"
coach_icon = "images/coach_icon.svg"

AVATARS = {
    "user": "🎓",
    "assistant": coach_icon,
}

st.set_page_config(page_title="Coach - Career Launchpad", page_icon=coach_icon)
st.image(company_logo)
st.caption("Your AI career coach")

# Streamlit reruns this whole script on every interaction,
# so the chat history must live in session_state to persist
if "chat_history" not in st.session_state:
    st.session_state.chat_history = create_chat_history()

# sidebar button to wipe memory and start over
with st.sidebar:
    st.image(coach_icon, width=80)
    st.markdown("### Meet Coach")
    st.markdown("Coach helps you find career paths, close skill gaps, fix resume bullets, and prepare for interviews.")

    # each student uploads their own resume; it is kept only in their session
    uploaded_resume = st.file_uploader("Upload your resume (PDF)", type="pdf")
    if uploaded_resume is not None:
        reader = PdfReader(uploaded_resume)
        st.session_state.resume_text = "\n".join([page.extract_text() for page in reader.pages])
        st.success("Resume loaded. Coach will use it in your answers.")
    if st.button("Clear chat"):
        st.session_state.chat_history = create_chat_history()
        st.rerun()

# display previous messages
for message in st.session_state.chat_history:
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])

# chat input replaces the while loop + input() from the terminal version
user_prompt = st.chat_input("Ask Coach a question...")

if user_prompt:
    # show the user's message
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(user_prompt)

    # get and show the agent's reply (ask_coach also adds both to short-term memory)
    with st.chat_message("assistant", avatar=coach_icon):
        with st.spinner("Coach is thinking..."):
            reply = ask_coach(st.session_state.chat_history, user_prompt,
                               st.session_state.get("resume_text", ""))
        st.markdown(reply)
