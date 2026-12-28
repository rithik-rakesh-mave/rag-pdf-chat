# RAG PDF Chatbot

A question-answering app over PDF documents using Retrieval-Augmented Generation (RAG). Ask a question and it answers only from the document, or says it doesn't know. Built twice: in plain Python and with LangChain.

## Notebooks

| Notebook | What it shows |
|---|---|
| `01_rag_plain_python.ipynb` | The full pipeline written step by step, with no framework |
| `02_rag_langchain.ipynb` | The same pipeline using LangChain, a retriever → prompt → LLM chain, and page-number citations |

## How it works

**Indexing (once per document)**
1. Load the PDF text with `pypdf`
2. Split it into overlapping chunks
3. Embed each chunk with `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dimensional vectors)
4. Store the vectors and text in ChromaDB

**Query (every question)**
1. Embed the question with the same model
2. Retrieve the top-k most similar chunks by cosine similarity
3. Put the chunks and the question into a prompt that says "answer only from the context"
4. The LLM generates a grounded answer
5. (LangChain version) Print the source page numbers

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
- **Chunk size matters:** small chunks (300 characters) retrieved precise passages but sometimes cut off the context needed for a full answer. Large chunks (2000 characters) gave more context but pulled in unrelated text, which made retrieval less focused. 800 characters with 150 overlap worked best on my document.
- **Top-k matters:** with k=1 the bot sometimes missed information spread across several passages. With k=8 it had more context but included more irrelevant text, and the prompt got longer and costlier. k=4 was a good balance.
- **Plain vs LangChain:** LangChain's text splitter, retriever, and chain made the code shorter, but writing the plain version first helped me understand what each step does.

## Limitations and next steps

- Add hybrid search (keyword + vector) and reranking to improve retrieval
- Measure quality with retrieval metrics (recall@k) and checks that answers are grounded in the retrieved text
- Handle scanned PDFs with OCR
