# Data sources

- `company_policy.txt`: unchanged from the instructor's supplied ZIP. Four nonempty lines.
- `frankenstein.txt`: Mary Wollstonecraft Shelley, *Frankenstein; or, The Modern Prometheus*, Project Gutenberg eBook 84. Fixed UTF-8 download from https://www.gutenberg.org/cache/epub/84/pg84.txt on 2026-12-11, the same URL used in the instructor's ingestion script. The Gutenberg notices and license remain inside the text.
- Downloaded file SHA-256: `2b97b7f8aad508649481d8dd4f6b54f9b965ddb3ba634e9151c815f537b49e42`.
- Both embedding indexes use the identical local file and identical 1000-character/50-character-overlap chunking. Source hashes are checked at query time.
- The supplied prebuilt databases are rebuilt locally. The original advanced database had 976 entries but only 488 distinct chunks. Fresh deterministic IDs and rebuilding prevent duplicates from repeated ingestion.

Model documentation:

- MiniLM: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Nomic: https://ollama.com/library/nomic-embed-text
- Nomic task prefixes: https://huggingface.co/nomic-ai/nomic-embed-text-v1
- Ollama thinking API: https://docs.ollama.com/capabilities/thinking
- Chroma cosine configuration: https://docs.trychroma.com/docs/collections/configure
