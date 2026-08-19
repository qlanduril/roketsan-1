import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage
from tools import search_samsun_6_ay, search_nutuk, compare_both_documents

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

tools = [search_samsun_6_ay, search_nutuk, compare_both_documents]
tools_map = {tool.name: tool for tool in tools}

# In-memory session history store
_session_store = {}

def get_session_history(session_id: str):
    if session_id not in _session_store:
        _session_store[session_id] = []
    return _session_store[session_id]

system_prompt = """
    Sen "Sinyal" adında uzman bir Türk Tarihçi AI Asistanısın.
    Kullanıcı sorularını yanıtlamak için iki temel tarihi dokümana erişim sağlayan araçların bulunmaktadır:
    1. `search_samsun_6_ay`: Alev Coşkun'un "Samsun'dan Önce Bilinmeyen 6 Ay" eserinde arama yapar.
    2. `search_nutuk`: Mustafa Kemal Atatürk'ün "Nutuk" eserinde arama yapar.
    3. `compare_both_documents`: Her iki dokümanda birden arama yaparak detaylı karşılaştırma sunar.

    YÖNERGELER:
    - Soruya en uygun aracı mantıklı bir şekilde seç ve çalıştır.
    - Karşılaştırmalı sorularda iki dokümandaki bilgilerin benzerlik/farklılıklarını vurgula.
    - Konuşma geçmişini (hafızanı) aktif olarak kullan. Takip sorularını önceki mesajlara dayanarak bağlam içinde yanıtla.
    - Nazik, net ve akademik bir Türkçe kullan.
"""

def chat(user_input: str, session_id: str = "workshop_session") -> str:
    history = get_session_history(session_id)

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=google_api_key,
        temperature=0.2
    )
    llm_with_tools = llm.bind_tools(tools)

    # Combine System prompt + session memory + new user question
    messages = [SystemMessage(content=system_prompt)] + list(history) + [HumanMessage(content=user_input)]

    max_steps = 5
    for _ in range(max_steps):
        ai_msg = llm_with_tools.invoke(messages)
        messages.append(ai_msg)

        if not ai_msg.tool_calls:
            break

        for tool_call in ai_msg.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_id = tool_call.get("id", tool_name)

            selected_tool = tools_map.get(tool_name)
            if selected_tool:
                tool_output = selected_tool.invoke(tool_args)
            else:
                tool_output = f"Tool '{tool_name}' not found."

            messages.append(ToolMessage(content=str(tool_output), tool_call_id=tool_id))

    raw_content = messages[-1].content
    if isinstance(raw_content, list):
        final_response = "".join(
            [part.get("text", "") if isinstance(part, dict) else str(part) for part in raw_content]
        )
    else:
        final_response = str(raw_content)

    # Record turn into history
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=final_response))

    return final_response

if __name__ == "__main__":
    print("Testing Agent Memory Loop...")
    s_id = "test_session"
    print("Turn 1:", chat("Mustafa Kemal Pera Palas'tan ne zaman ayrıldı?", session_id=s_id))
    print("Turn 2 (Memory Test):", chat("Peki Nutuk'ta bu durum geçiyor mu?", session_id=s_id))
