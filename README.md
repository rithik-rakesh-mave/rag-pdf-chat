# RAG PDF Chatbot

A question-answering app over PDF documents using Retrieval-Augmented Generation (RAG). Ask a question and it answers only from the document, or says it doesn't know. Built twice, in plain Python and with LangChain, both with hybrid search and cross-encoder reranking.

## Notebooks

| Notebook | What it shows |
|---|---|
| `01_rag_plain_python.ipynb` | The full pipeline written step by step, with no framework |
| `02_rag_langchain.ipynb` | The same pipeline using LangChain (text splitter, Chroma vector store, and a retriever → prompt → LLM chain) |

## How it works

**Indexing (once per document)**
1. Load the PDF text with `pypdf`
2. Split it into overlapping chunks
3. Embed each chunk with `sentence-transformers` (`all-MiniLM-L6-v2`, 384-dimensional vectors)
4. Store the vectors and text in ChromaDB, and build a BM25 keyword index over the same chunks

**Query (every question)**
1. Run vector search (6 chunks) and BM25 keyword search (6 chunks)
2. Merge the two ranked lists with reciprocal rank fusion (RRF)
3. Rerank the top 6 merged chunks with a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and keep the best few
4. Put those chunks and the question into a prompt that says "answer only from the context"
5. The LLM generates a grounded answer

Vector search finds chunks by meaning, and BM25 finds exact terms such as names and numbers. RRF merges the lists using ranks instead of raw scores, so BM25 scores and vector distances don't need to be compared. The cross-encoder reads the question and each chunk together, so it ranks them more precisely than vector search alone.

## Settings used

| Version | Chunking | Chunk size | Overlap | Retrieval |
|---|---|---|---|---|
| Plain Python (baseline) | Simple character splitter | 400 | 50 | vector top 3 |
| Plain Python (final) | Simple character splitter | 400 | 50 | vector + BM25, RRF, rerank 6, keep 2 |
| LangChain (baseline) | `RecursiveCharacterTextSplitter` | 500 | 75 | vector top 3 |
| LangChain (final) | `RecursiveCharacterTextSplitter` | 500 | 75 | vector + BM25, RRF, rerank 6, keep 4 |

## Tech stack

Python, sentence-transformers, ChromaDB, rank_bm25, OpenAI API, LangChain, pypdf, Google Colab

## How to run

1. Open a notebook in Google Colab.
2. Add your OpenAI API key as a Colab secret named `OPENAI_API_KEY` (key icon in the left sidebar, with Notebook access on).
3. Run all cells and upload a text-based PDF when asked. Scanned PDFs won't work.
4. Chat in the last cell. Type `quit` to stop.

The notebooks use an OpenAI model name that may change over time. If you get a "model not found" error, replace it with a current one from OpenAI's models page.

## What I learned

- **Grounding works:** with an "answer only from the context" system prompt, the bot replies "I don't know based on the document" to questions the PDF doesn't cover, which reduces hallucination.
- **Chunk size matters:** I tested 100, 400, and 1000 characters. Very small chunks (100) gave precise passages but sometimes lacked the context needed for a full answer. Large chunks (1000) gave more context but mixed unrelated text, which made retrieval less focused. 400 worked best on my document in the plain version.
- **Top-k matters:** a very low k sometimes missed information spread across several passages. A high k added irrelevant text and made the prompt longer and costlier. k=3 was a good balance for the baseline.
- **Chunking settings can break retrieval:** the LangChain version first retrieved irrelevant chunks on my document with 400-character chunks. Increasing the chunk size to 500 with 75 overlap fixed it, and it then worked like the plain version.
- **Reranking helps retrieval:** retrieving candidates and reranking them with a cross-encoder changed the order of the top chunks for my test question, putting the more relevant chunk first. Sending fewer chunks to the LLM also made the prompt smaller, which uses fewer tokens.
- **How many chunks to send:** after reranking, sending only the best chunk worked for questions answered in one passage, but got worse for questions that needed facts from two different parts of the PDF. The plain version keeps 2. The LangChain version works best with 4, because its splitter cuts the text differently, so the best number of chunks depends on the chunking.
- **Plain vs LangChain:** writing the plain version first helped me understand each step, which made the LangChain version easier to debug.

## Limitations and next steps

- Tune chunk size and the number of retrieved chunks on a larger test set of questions with known answers, instead of a few hand-checked ones
- Measure quality with retrieval metrics (recall@k) and checks that answers are grounded in the retrieved text
