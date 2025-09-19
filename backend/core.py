from dotenv import load_dotenv
from langchain.chains.retrieval import create_retrieval_chain
from langchain_ollama import ChatOllama  # ✅ Chat-based interface for Ollama models
from langchain_core.prompts import PromptTemplate

load_dotenv()

from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_pinecone import PineconeVectorStore, PineconeEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


INDEX_NAME = (
    "langchain-docs-2025"  # ✅ Name of the Pinecone index you have already set up
)


def run_llm(query: str):
    """
    Orchestrates the flow of:
    1. Use Pinecone embeddings to encode the query
    2. Retrieve the most relevant documents from Pinecone
    3. Pass those documents into ChatOllama for a grounded answer
    """

    # 1. Create an embedding function using PineconeEmbeddings
    # - This converts text into vectors for semantic search inside Pinecone.
    # - Replace "default" with the specific model configured in your Pinecone project (if necessary).
    embeddings = PineconeEmbeddings(model="llama-text-embed-v2")
    # embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # 2. Connect to Pinecone Vector Database
    # - `PineconeVectorStore` links to an existing Pinecone index.
    # - It handles storing and retrieving documents based on their embeddings.
    docsearch = PineconeVectorStore(index_name=INDEX_NAME, embedding=embeddings)

    # 3. Initialize the chat model (Ollama running locally)
    # - "llama3" must be available via your local Ollama instance.
    # - You can swap models here (e.g., "mistral", "phi3", etc.).
    chat = ChatOllama(
        model="gpt-oss:20b",
        temperature=0,
        reasoning=True,  # This enables explicit reasoning handling if supported
        verbose=True,
    )

    # chat = ChatOpenAI(verbose=True, temperature=0)

    # 4. Optionally, load a pre-defined retriever + QA prompt template from LangChain Hub
    # - This ensures retrieved documents are woven into the question-answer process.
    retrieval_qa_chat_prompt: PromptTemplate = hub.pull(
        "langchain-ai/retrieval-qa-chat",
    )

    # 5. Define a fallback custom retrieval QA template
    # - Places the retrieved "context" into a structured prompt.
    # - Forces the model to only answer from context and explicitly refuse if not found.
    template = """
    Answer any user questions based solely on the context below:

    <context>
    {context}
    </context>

    If the answer is not provided in the context say "Answer not in context"
    Question:
    {input}
    """
    # retrieval_qa_chat_prompt2 = PromptTemplate.from_template(template=template)

    # 6. Create a "stuff documents chain"
    # - This chain stitches together all retrieved documents and inserts them into the prompt.
    # - Uses ChatOllama as the underlying model.
    stuff_documents_chain = create_stuff_documents_chain(chat, retrieval_qa_chat_prompt)

    # 7. Build the final retrieval chain
    # - This connects Pinecone (retriever) with the language model (ChatOllama + prompt).
    # - Workflow:
    #   a. Convert query → embedding → retrieve docs from Pinecone
    #   b. Inject docs into QA prompt
    #   c. Pass full prompt into ChatOllama → get contextual answer
    qa = create_retrieval_chain(
        retriever=docsearch.as_retriever(), combine_docs_chain=stuff_documents_chain
    )

    # 8. Execute the chain with the user’s actual query
    # - Returns a dictionary with keys like "answer", "context", etc.
    result = qa.invoke(input={"input": query})

    new_result = {
        "query": result["input"],
        "result": result["answer"],
        "source_documents": result["context"],
    }
    return new_result


if __name__ == "__main__":
    ### Example test run ###
    # - Change the query below to test your setup.
    res = run_llm(query="What is LangChain?")
    # res = run_llm(query="How to make Pizza?")

    # Print only the model's grounded answer
    print(res["result"])
