from typing import Dict, List


MAX_HISTORY_TURNS = 3  # previous exchanges considered, keeps the condense prompt small


CONDENSE_PROMPT_TEMPLATE = """Given the conversation history and a follow-up question, \
rewrite the follow-up question as a standalone question that can be understood \
without the conversation history.

Rules:
- If the follow-up question is already standalone, return it unchanged.
- Do not answer the question, only rewrite it.
- Keep the rewritten question concise and factual.

Conversation History:
{history}

Follow-up Question:
{question}

Standalone Question:"""


def format_history(chat_history: List[Dict[str, str]]) -> str:
    """
    Turn a list of {"role": "user"/"assistant", "content": "..."} into a
    readable transcript, limited to the last MAX_HISTORY_TURNS exchanges.
    """

    trimmed = chat_history[-(MAX_HISTORY_TURNS * 2):]

    lines = []

    for turn in trimmed:
        speaker = "Human" if turn["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {turn['content']}")

    return "\n".join(lines)


def condense_question(llm, question: str, chat_history: List[Dict[str, str]]) -> str:
    """
    Rewrite a follow-up question into a standalone question using recent
    chat history, so retrieval finds the right chunks even for questions
    like "what about after that?".

    If there is no history yet, skip the extra LLM call entirely - the
    first question in any conversation is always already standalone.
    """

    if not chat_history:
        return question

    history_text = format_history(chat_history)

    prompt = CONDENSE_PROMPT_TEMPLATE.format(
        history=history_text,
        question=question
    )

    response = llm.invoke(prompt)

    if isinstance(response.content, list):
        standalone_question = "\n".join(
            item["text"]
            for item in response.content
            if isinstance(item, dict) and "text" in item
        )
    else:
        standalone_question = response.content

    return standalone_question.strip()