# RAG PDF Chatbot

A question-answering app over PDF documents using Retrieval-Augmented Generation (RAG). Ask a question and it answers only from the document, or says it doesn't know. Built twice: in plain Python and with LangChain.

## Notebooks

| Notebook | What it shows |
|---|---|
| `01_rag_plain_python.ipynb` | The full pipeline written step by step, with no framework |
| `02_rag_langchain.ipynb` | The same pipeline using LangChain (text splitter, Chroma retriever, and a retriever → prompt → LLM chain) |

## How it works

**Indexing (once per document)**
1. Load the PDF text with `pypdf`
2. Split it into overlapping chunks
3. Embed each chunk with `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dimensional vectors)
4. Store the vectors and text in ChromaDB

**Query (every question)**
1. Embed the question with the same model
2. Retrieve the top-k most similar chunks
3. Put the chunks and the question into a prompt that says "answer only from the context"
4. The LLM generates a grounded answer

## Settings used

| Version | Chunking | Chunk size | Overlap | Top-k |
|---|---|---|---|---|
| Plain Python | Simple character splitter | 400 | 50 | 3 |
| LangChain | `RecursiveCharacterTextSplitter` | 500 | 75 | 3 |

## Tech stack

Python, sentence-transformers, ChromaDB, OpenAI API, LangChain, pypdf, Google Colab

## How to run

1. Open a notebook in Google Colab.
2. Add your OpenAI API key as a Colab secret named `OPENAI_API_KEY` (key icon in the left sidebar, with Notebook access on).
3. Run all cells and upload a text-based PDF when asked. Scanned PDFs won't work.
4. Chat in the last cell. Type `quit` to stop.

The notebooks use an OpenAI model name that may change over time. If you get a "model not found" error, replace it with a current one from OpenAI's models page.

## What I learned

- **Grounding works:** with an "answer only from the context" system prompt, the bot replies "I don't know based on the document" to questions the PDF doesn't cover, which reduces hallucination.
- **Chunk size matters:** very small chunks gave precise passages but sometimes lacked the context needed for a full answer. Very large chunks gave more context but mixed unrelated text, which made retrieval less focused. A moderate size worked best on my document.
- **Top-k matters:** a very low k sometimes missed information spread across several passages. A high k added irrelevant text and made the prompt longer and costlier. k=3 was a good balance.
- **Chunking strategy matters too:** the two versions used different splitters, and retrieval quality differed on my document even with the same embedding model.
- **Plain vs LangChain:** writing the plain version first helped me understand each step, which made the LangChain version easier to debug.

## Limitations and next steps

- Add hybrid search (keyword + vector) and reranking to improve retrieval
- Measure quality with retrieval metrics (recall@k) and checks that answers are grounded in the retrieved text
