from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableLambda

from my_rag_app.main import (
    RagAnswer,
    build_rag_chain,
    build_vector_store,
    format_documents,
    split_documents,
)


class KeywordEmbeddings(Embeddings):
    """Fake embeddings for deterministic offline vector-search tests."""

    keywords = ("ลาพักร้อน", "โบนัส", "เวลาทำงาน")

    def _encode(self, text: str) -> list[float]:
        return [1.0 if keyword in text else 0.0 for keyword in self.keywords]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class FakeStructuredChatModel:
    """Fake chat model returning a deterministic RagAnswer while capturing prompt input."""

    def __init__(self) -> None:
        self.last_prompt_text: str = ""

    def with_structured_output(self, schema: type[RagAnswer]) -> RunnableLambda:
        def _invoke(prompt_value: object) -> RagAnswer:
            self.last_prompt_text = str(prompt_value)
            return schema(
                answer="พนักงานมีสิทธิลาพักร้อน 10 วันต่อปี",
                cited_chunk_ids=[0],
                has_enough_context=True,
            )

        return RunnableLambda(_invoke)


def test_split_documents_assigns_chunk_ids_and_overlaps():
    text = "".join(str(index % 10) for index in range(1000))
    chunks = split_documents(
        [Document(page_content=text)], chunk_size=800, chunk_overlap=150
    )

    assert len(chunks) == 2
    assert [chunk.metadata["chunk_id"] for chunk in chunks] == [0, 1]
    assert chunks[0].page_content == text[0:800]
    assert chunks[1].page_content == text[650:1000]


def test_split_documents_short_and_empty():
    short_chunks = split_documents([Document(page_content="hello")])
    assert len(short_chunks) == 1
    assert short_chunks[0].page_content == "hello"
    assert short_chunks[0].metadata["chunk_id"] == 0

    assert split_documents([Document(page_content="")]) == []


def test_format_documents_includes_chunk_id_and_optional_page():
    documents = [
        Document(
            page_content="เนื้อหาหน้าแรก", metadata={"chunk_id": 0, "page_label": "1"}
        ),
        Document(page_content="เนื้อหาไม่มีเลขหน้า", metadata={"chunk_id": 1}),
    ]

    formatted = format_documents(documents)
    assert formatted == "[chunk 0 | page 1]\nเนื้อหาหน้าแรก\n\n[chunk 1]\nเนื้อหาไม่มีเลขหน้า"


def test_build_vector_store_and_rag_chain():
    chunks = [
        Document(
            page_content="พนักงานมีสิทธิลาพักร้อน 10 วันต่อปี",
            metadata={"chunk_id": 0, "page_label": "1"},
        ),
        Document(
            page_content="เวลาทำงานคือ 09:00 ถึง 18:00 น.",
            metadata={"chunk_id": 1, "page_label": "1"},
        ),
    ]
    vector_store = build_vector_store(chunks, embeddings=KeywordEmbeddings())
    fake_llm = FakeStructuredChatModel()
    rag_chain = build_rag_chain(vector_store, llm=fake_llm, top_k=1)

    result = rag_chain.invoke("ลาพักร้อนได้กี่วัน")

    assert isinstance(result, RagAnswer)
    assert result.has_enough_context is True
    assert result.cited_chunk_ids == [0]
    assert "[chunk 0 | page 1]" in fake_llm.last_prompt_text
    assert "พนักงานมีสิทธิลาพักร้อน 10 วันต่อปี" in fake_llm.last_prompt_text
