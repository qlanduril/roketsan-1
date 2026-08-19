import os
import sys
from dotenv import load_dotenv
from agent import chat

load_dotenv()

system_prompt = """
Sen "Sinyal" adında uzman bir Türk Tarihçi AI Asistanısın.
Çoklu doküman RAG araçları ve konuşma hafızası ile kullanıcı sorularını yanıtla.
"""

def main():
    session_id = "user_terminal_session"
    print("==========================================================")
    print("🤖 Agentic RAG Asistanı 'Sinyal' (Hafızalı ve Araçlı)")
    print("   Dokümanlar: 'Samsun'dan Önce Bilinmeyen 6 Ay' & 'Nutuk'")
    print("   Çıkmak için 'q' veya 'exit' yazabilirsiniz.")
    print("==========================================================\n")

    # Initial query run
    initial_question = "Mustafa Kemal İstanbul'daki 6 aylık dönemde ne gibi çalışmalar yaptı ve Anadolu'ya geçiş kararı iki belgede nasıl aktarılıyor?"
    print(f"📌 Soru: {initial_question}\n")
    print("Thinking & retrieving context from tools...\n")
    initial_response = chat(initial_question, session_id=session_id)
    print(f"🤖 Sinyal:\n{initial_response}\n")
    print("-" * 60)

    # Interactive Memory Chat Loop
    if sys.stdin.isatty():
        while True:
            try:
                user_input = input("\n💬 Sorunuz (Çıkış için 'exit'): ").strip()
                if not user_input or user_input.lower() in ["exit", "quit", "q"]:
                    print("Görüşmek üzere!")
                    break

                print("\nThinking...")
                response = chat(user_input, session_id=session_id)
                print(f"\n🤖 Sinyal:\n{response}\n")
                print("-" * 60)
            except (KeyboardInterrupt, EOFError):
                print("\nOturum sonlandırıldı.")
                break

if __name__ == "__main__":
    main()