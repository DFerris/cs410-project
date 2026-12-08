"""Command line interface: ``python -m locallens <command>`` (or ``locallens <command>``)."""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

from . import config


def cmd_collect(a):
    """``collect``: import the manual manifest and/or crawl the seed URLs.

    Args:
        a: Parsed command-line arguments.

    Returns:
        None.
    """
    from .collect import crawl, import_manual, read_seeds
    if a.manual:
        import_manual()
    if not a.manual or a.crawl:
        seeds = read_seeds(Path(a.seeds))
        if not seeds:
            print(f"no seeds in {a.seeds}")
        else:
            print(crawl(seeds, follow_pdfs=a.follow_pdfs, max_pdfs_per_page=a.max_pdfs,
                        max_pdfs_total=a.max_pdfs_total))


def cmd_extract(a):
    """``extract``: raw files -> ``documents.jsonl``.

    Args:
        a: Parsed command-line arguments.

    Returns:
        None.
    """
    from .extract import extract_all
    extract_all()


def cmd_chunk(a):
    """``chunk``: ``documents.jsonl`` -> ``passages.jsonl``.

    Args:
        a: Parsed command-line arguments.

    Returns:
        None.
    """
    from .chunk import chunk_all
    chunk_all(size=a.size, overlap=a.overlap)


def cmd_index(a):
    """``index``: build the BM25 and dense indexes.

    Args:
        a: Parsed command-line arguments.

    Returns:
        None.
    """
    from .search import build_indexes
    build_indexes(model_name=a.model, dense=not a.no_dense)


def cmd_build(a):
    """``build``: run extract, chunk, and index in sequence.

    If nothing has been collected (no ``data/raw/meta.jsonl``), extract and
    chunk are skipped and the committed ``data/processed/passages.jsonl`` is
    indexed as is.

    Args:
        a: Parsed command-line arguments.

    Returns:
        None.
    """
    from . import config
    from .chunk import chunk_all
    from .extract import extract_all
    from .search import build_indexes
    if (config.RAW_DIR / "meta.jsonl").exists():
        extract_all()
        chunk_all(size=a.size, overlap=a.overlap)
    else:
        print("no data/raw/meta.jsonl; indexing the existing data/processed/passages.jsonl")
    build_indexes(model_name=a.model, dense=not a.no_dense)


def cmd_search(a):
    """``search``: print ranked passages for a query.

    Args:
        a: Parsed command-line arguments.

    Returns:
        None.
    """
    from .search import Searcher
    s = Searcher(alpha=a.alpha)
    for hit in s.search(a.query, a.method, a.k, towns=a.town):
        p = hit.passage
        where = " > ".join(x for x in (p.get("town"), p["title"], p.get("section")) if x)
        print(f"\n[{hit.rank}] {hit.score:.4f}  {where}\n    {hit.link}")
        print(textwrap.indent(textwrap.fill(p["text"][:a.chars], 96), "    "))


def cmd_pool(a):
    """``pool``: write ``eval/pool.csv`` for relevance labeling.

    Args:
        a: Parsed command-line arguments.

    Returns:
        None.
    """
    from .evaluate import build_pool, load_queries
    from .search import Searcher
    n = build_pool(Searcher(), load_queries(), depth=a.depth)
    print(f"wrote {n} rows to eval/pool.csv — fill the relevance column with 0/1/2")


def cmd_labels(a):
    """``labels``: merge labeled ``eval/pool.csv`` into ``eval/qrels.tsv``.

    Args:
        a: Parsed command-line arguments.

    Returns:
        None.
    """
    from .evaluate import import_labels
    labeled, blank = import_labels()
    print(f"imported {labeled} judgments into eval/qrels.tsv ({blank} rows still blank)")


def cmd_evaluate(a):
    """``evaluate``: print a metrics table and write CSVs to ``results/``.

    Args:
        a: Parsed command-line arguments.

    Returns:
        None.
    """
    from .evaluate import evaluate, format_table, load_qrels, load_queries
    from .search import Searcher
    summary = evaluate(Searcher(alpha=a.alpha), load_queries(), load_qrels(),
                       ks=tuple(a.k), methods=a.methods)
    print(format_table(summary))
    print(f"\nwrote {config.RESULTS_DIR / 'summary.csv'} and per_query.csv")


def main(argv=None):
    """Parse arguments and dispatch to a subcommand.

    Args:
        argv: Argument list; ``sys.argv[1:]`` when None.

    Returns:
        None.
    """
    ap = argparse.ArgumentParser(prog="locallens", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("collect", help="crawl seed URLs and/or import hand-saved documents")
    p.add_argument("--seeds", default=str(config.SEEDS_FILE))
    p.add_argument("--manual", action="store_true", help="import data/manual/manifest.csv")
    p.add_argument("--crawl", action="store_true", help="with --manual, also crawl seeds")
    p.add_argument("--follow-pdfs", action="store_true", help="also fetch PDFs linked from seed pages")
    p.add_argument("--max-pdfs", type=int, default=10, help="linked documents per seed page")
    p.add_argument("--max-pdfs-total", type=int, default=None, help="linked documents overall")
    p.set_defaults(func=cmd_collect)

    sub.add_parser("extract", help="raw files -> data/processed/documents.jsonl").set_defaults(func=cmd_extract)

    def chunk_args(p):
        """Add the ``--size``/``--overlap`` options to a subparser.

        Args:
            p: The subparser.

        Returns:
            None.
        """
        p.add_argument("--size", type=int, default=config.PASSAGE_WORDS)
        p.add_argument("--overlap", type=int, default=config.PASSAGE_OVERLAP)

    def index_args(p):
        """Add the ``--model``/``--no-dense`` options to a subparser.

        Args:
            p: The subparser.

        Returns:
            None.
        """
        p.add_argument("--model", default=config.DENSE_MODEL)
        p.add_argument("--no-dense", action="store_true", help="BM25 only (no model download)")

    p = sub.add_parser("chunk", help="documents -> passages.jsonl"); chunk_args(p); p.set_defaults(func=cmd_chunk)
    p = sub.add_parser("index", help="build BM25 + dense indexes"); index_args(p); p.set_defaults(func=cmd_index)
    p = sub.add_parser("build", help="extract + chunk + index"); chunk_args(p); index_args(p)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("search", help="query the index")
    p.add_argument("query")
    p.add_argument("-m", "--method", default="hybrid-rrf",
                   choices=["bm25", "dense", "hybrid-rrf", "hybrid-linear"])
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.5, help="dense weight for hybrid-linear")
    p.add_argument("--chars", type=int, default=400)
    p.add_argument("--town", action="append", help="restrict to a town (repeatable)")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("pool", help="write eval/pool.csv for relevance labeling")
    p.add_argument("--depth", type=int, default=10)
    p.set_defaults(func=cmd_pool)

    sub.add_parser("labels", help="import labeled eval/pool.csv into eval/qrels.tsv").set_defaults(func=cmd_labels)

    p = sub.add_parser("evaluate", help="compute metrics for every method")
    p.add_argument("-k", type=int, nargs="+", default=[5, 10])
    p.add_argument("--methods", nargs="+")
    p.add_argument("--alpha", type=float, default=0.5)
    p.set_defaults(func=cmd_evaluate)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
