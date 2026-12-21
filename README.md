<a href="https://engineeredbytop-g.github.io/regulabot/">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (max-width: 940px)" srcset="https://raw.githubusercontent.com/EngineeredByTop-G/EngineeredByTop-G/main/work/regulabot-small-still.webp">
    <source media="(prefers-reduced-motion: reduce)" srcset="https://raw.githubusercontent.com/EngineeredByTop-G/EngineeredByTop-G/main/work/regulabot-wide-still.webp">
    <source media="(max-width: 940px)" srcset="https://raw.githubusercontent.com/EngineeredByTop-G/EngineeredByTop-G/main/work/regulabot-small.webp">
    <img src="https://raw.githubusercontent.com/EngineeredByTop-G/EngineeredByTop-G/main/work/regulabot-wide.webp" width="100%" alt="RegulaBot. What does the text support?">
  </picture>
</a>

# RegulaBot

[**Compare the clauses**](https://engineeredbytop-g.github.io/regulabot/) · [Try this call](https://engineeredbytop-g.github.io/on-call/#regulabot) · [All projects](https://engineeredbytop-g.github.io/) · [Gowtham Gowda Nagaraju](https://github.com/EngineeredByTop-G)

I built RegulaBot to put the retrieved passages next to a draft policy review. The useful question is whether the passage actually supports the conclusion.

## Try the example

A fictional policy says the operations lead reviews staff access and keeps a dated record. It never says how often. [Compare the wording](https://engineeredbytop-g.github.io/regulabot/) with separate clauses for ownership, timing and record keeping. Two have textual support. The schedule still needs evidence.

The browser example uses fixed passages. The Python application performs retrieval and generation.

## Trace an answer

1. [Ingestion](ingestion.py) extracts PDF text page by page and splits it into chunks of up to 500 characters with up to 50 characters of overlap. Each keeps its source and page.
2. [Indexing](vectorstore.py) embeds the passages and saves a local FAISS index with the corresponding document records.
3. [Retrieval](query_engine.py) embeds the question, selects up to five excerpts and supplies them with the question and policy to the model.
4. [Review](app.py) displays the draft alongside the underlying passages. Incomplete responses are surfaced for manual review.

## Verify locally

Run `python -B -m unittest discover -v` with Python 3.13. The five standard-library tests cover temporary file cleanup, extraction failure, empty documents, truncation and safe text display. They do not make API requests.

## Run the Streamlit application

Use a virtual environment and install `python -m pip install -r requirements.txt`. Copy `.env.example` to a local `.env` and supply your own OpenAI key. Keep it outside version control. Put an approved, text-readable reference in `regulations/sample.pdf`.

```sh
python vectorstore.py sample
python -m streamlit run app.py
```

No reference corpus or prebuilt index is bundled. Indexing and analysis call external APIs and can incur charges. Use only documents approved for that purpose. The policy upload path includes up to 30 extracted chunks and displays a warning when it truncates longer text. Temporary copies are removed after extraction, including on errors.

An excerpt can be relevant without proving compliance. A reviewer must check the source text, its version and the surrounding context before relying on the output.
