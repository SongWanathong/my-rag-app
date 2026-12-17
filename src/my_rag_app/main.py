from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel


class RagAnswer(BaseModel):
    answer: str
    cited_chunk_ids: list[int]
    has_enough_context: bool


SYSTEM_PROMPT = (
    "Answer using only the context below. Cite the chunk ids you used. "
    "If the context is not enough, set has_enough_context to false.\n\n"
    "Context:\n{context}"
)


def load_pdf(file_path: str | Path) -> list[Document]:
    loader = PyPDFLoader(str(Path(file_path)))
    return loader.load()


def split_documents(
    documents: list[Document], chunk_size: int = 800, chunk_overlap: int = 150
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    for chunk_id, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = chunk_id
    return chunks


def build_vector_store(
    chunks: list[Document], embeddings: Embeddings | None = None
) -> InMemoryVectorStore:
    embedding_model = embeddings or OpenAIEmbeddings(model="text-embedding-3-small")
    return InMemoryVectorStore.from_documents(chunks, embedding_model)


def format_documents(documents: list[Document]) -> str:
    formatted_chunks: list[str] = []
    for index, document in enumerate(documents):
        chunk_id = document.metadata.get("chunk_id", index)
        page_label = document.metadata.get("page_label")
        header = (
            f"[chunk {chunk_id} | page {page_label}]"
            if page_label is not None
            else f"[chunk {chunk_id}]"
        )
        formatted_chunks.append(f"{header}\n{document.page_content}")
    return "\n\n".join(formatted_chunks)


def build_rag_chain(
    vector_store: InMemoryVectorStore,
    llm: BaseChatModel | None = None,
    top_k: int = 4,
) -> Runnable[str, RagAnswer]:
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{question}"),
        ]
    )
    chat_model = llm or ChatOpenAI(model="gpt-4o-mini")
    structured_llm = chat_model.with_structured_output(RagAnswer)

    return (
        {
            "context": retriever | RunnableLambda(format_documents),
            "question": RunnablePassthrough(),
        }
        | prompt
        | structured_llm
    )


def main() -> None:
    load_dotenv()

    documents = load_pdf("data/handbook.pdf")
    chunks = split_documents(documents)
    vector_store = build_vector_store(chunks)
    rag_chain = build_rag_chain(vector_store)

    while True:
        question = input("\nคำถาม (พิมพ์ exit เพื่อออก): ").strip()
        if question.lower() in {"exit", "quit", ""}:
            break
        result = rag_chain.invoke(question)
        print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
