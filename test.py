from langchain_ollama import ChatOllama

chat = ChatOllama(model="gpt-oss:20b", temperature=0, reasoning=True, verbose=True)

messages = [("system", "You are a helpful assistant."), ("user", "What is LangChain?")]

response = chat.invoke(messages)
print(response.content)
