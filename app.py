import time
import streamlit as st
from groq import RateLimitError, APIConnectionError, APIStatusError

from agent import graph
from langchain_core.messages import HumanMessage


st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="📚",
    layout="centered"
)


# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Sidebar
with st.sidebar:
    st.title("📚 Knowledge Assistant")
    st.write("Ask questions about the employee handbook.")

    st.divider()

    st.subheader("Chat controls")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.divider()

    st.caption("Powered by RAG, LangGraph, ChromaDB and Groq.")


# Main page
st.title("📚 Enterprise Knowledge Assistant")

st.write(
    "Ask questions about employee policies using "
    "the uploaded employee handbook."
)

st.caption(
    "Answers are generated using information retrieved from the handbook."
)

st.divider()


# Display previous conversations
for chat in st.session_state.chat_history:

    with st.chat_message("user"):
        st.write(chat["question"])

    with st.chat_message("assistant"):
        st.write(chat["answer"])

        if chat["sources"]:
            st.caption("Sources: " + ", ".join(chat["sources"]))

        if chat["pages"]:
            st.caption("Pages: " + ", ".join(map(str, chat["pages"])))

        st.caption(f"Response time: {chat['time']:.2f} seconds")


# Chat input
question = st.chat_input("Ask about employee policies...")


if question:

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        start_time = time.time()

        try:
            with st.spinner("Searching the handbook..."):

                result = graph.invoke({
                    "messages": [
                        HumanMessage(content=question)
                    ]
                })

                answer = result["messages"][-1].content

                # Get sources from the same retrieval operation
                sources = result.get("sources", [])

                if "could not find this information" in answer.lower():
                    sources = []

                source_names = sorted({
                    item["source"] for item in sources
                })

                page_numbers = sorted({
                    item["page"] for item in sources
                })

            response_time = time.time() - start_time

            # Display answer
            st.write(answer)

            if source_names:
                st.caption("Sources: " + ", ".join(source_names))

            if page_numbers:
                st.caption(
                    "Pages: " + ", ".join(map(str, page_numbers))
                )

            st.caption(
                f"Response time: {response_time:.2f} seconds"
            )

            # Save conversation
            st.session_state.chat_history.append({
                "question": question,
                "answer": answer,
                "sources": source_names,
                "pages": page_numbers,
                "time": response_time
            })

        except RateLimitError:
            st.warning(
                "Groq API request limit reached. "
                "Please wait until your limit resets before trying again."
            )

        except APIConnectionError:
            st.error(
                "Unable to connect to Groq. "
                "Please check your internet connection and try again."
            )

        except APIStatusError as error:
            st.error(
                f"Groq API returned an error (HTTP {error.status_code}). "
                "Please try again later."
            )

        except Exception as error:
            st.error(
                "Something went wrong while processing your question."
            )
            st.caption(f"Error details: {error}")