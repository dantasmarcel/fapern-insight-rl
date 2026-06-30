from langchain_huggingface import HuggingFaceEmbeddings

from rag.config import EMBEDDING_MODEL


def get_embeddings():
    """
    Retorna o modelo de embeddings utilizado pelo projeto.
    """

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )