"""Chunking strategies with deterministic ids.

Each strategy maps one ParsedDoc to a list of Chunks whose ids have the form
`<doc>#c<n>`. Chunking never crosses a document boundary: the counter `n`
restarts at 0 for every document, and a chunk's id and text depend only on
that document's text and the strategy parameters. Adding, removing or editing
*other* files cannot change a document's chunks.

Ids are positional. If a document is edited, chunks before the edit keep both
id and text; chunks at or after the edit keep their id but may hold different
text, and the document may gain or lose trailing chunks. Golden entries that
reference those ids must then be re-labelled (CLAUDE.md rule 7). `text_hash`
exists so that drift can be detected rather than silently accepted.

CLI:
    python -m ingest.chunk --strategy fixed512 --show doc3
    python -m ingest.chunk --list
    python -m ingest.chunk --grep "NOWAIT"        # find chunk ids containing a phrase
"""

from __future__ import annotations

import argparse
import hashlib
import re
import signal
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ingest.parse import DEFAULT_CORPUS, ParsedDoc, load_corpus, load_doc


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    n: int
    start: int  # char offset into the normalized document text, inclusive
    end: int  # exclusive
    text: str

    @property
    def text_hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def make_chunk_id(doc_id: str, n: int) -> str:
    return f"{doc_id}#c{n}"


class ChunkStrategy(Protocol):
    @property
    def name(self) -> str: ...

    def chunk(self, doc: ParsedDoc) -> list[Chunk]: ...


@dataclass(frozen=True)
class FixedSizeStrategy:
    """Fixed character windows. Window n covers [n*(size-overlap), that + size)."""

    name: str
    size: int
    overlap: int

    def __post_init__(self) -> None:
        if not 0 <= self.overlap < self.size:
            raise ValueError("overlap must satisfy 0 <= overlap < size")

    @property
    def stride(self) -> int:
        return self.size - self.overlap

    def chunk(self, doc: ParsedDoc) -> list[Chunk]:
        text = doc.text
        length = len(text)
        chunks: list[Chunk] = []
        for n, start in enumerate(range(0, length, self.stride)):
            end = min(start + self.size, length)
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(doc.doc_id, n),
                    doc_id=doc.doc_id,
                    n=n,
                    start=start,
                    end=end,
                    text=text[start:end],
                )
            )
            if end == length:
                break  # the remaining tail is already covered; no extra overlap-only chunk
        return chunks


_SENTENCE_END = re.compile(r"(?<=[.!?:;])\s+")


@dataclass(frozen=True)
class SectionStrategy:
    """Section- and paragraph-aware windows with the same size budget as fixed512.

    A document is cut at every heading the parser recorded (ParsedDoc.sections);
    no chunk ever spans two sections. Inside a section, whole paragraphs (blank
    line separated) are packed greedily into a chunk of at most `max_chars`. A
    paragraph longer than that is split at sentence ends, and a sentence longer
    than that is cut hard at `max_chars`. Chunks are contiguous slices of the
    document text (text == doc.text[start:end]) with no overlap, so adjacent
    chunks never share a sentence and the whole document is covered.

    Ids are positional, `<doc>#c<n>`, exactly as for fixed strategies, so the
    same stability and re-labelling rules apply (CLAUDE.md rule 7). Documents
    without heading information (plain text, markdown fixtures) are one section.
    """

    name: str
    max_chars: int

    def __post_init__(self) -> None:
        if self.max_chars < 1:
            raise ValueError("max_chars must be positive")

    def chunk(self, doc: ParsedDoc) -> list[Chunk]:
        spans: list[tuple[int, int]] = []
        for sec_start, sec_end in self._sections(doc):
            spans.extend(self._pack(doc.text, sec_start, sec_end))
        return [
            Chunk(
                chunk_id=make_chunk_id(doc.doc_id, n),
                doc_id=doc.doc_id,
                n=n,
                start=s,
                end=e,
                text=doc.text[s:e],
            )
            for n, (s, e) in enumerate(spans)
        ]

    @staticmethod
    def _sections(doc: ParsedDoc) -> list[tuple[int, int]]:
        length = len(doc.text)
        cuts = sorted({0, length, *(o for o, _ in doc.sections if 0 < o < length)})
        return [(a, b) for a, b in zip(cuts, cuts[1:], strict=False) if a < b]

    def _pack(self, text: str, start: int, end: int) -> list[tuple[int, int]]:
        """Greedy paragraph packing within [start, end); returns contiguous spans. The
        separator whitespace between units stays with the earlier chunk."""
        units = self._units(text, start, end)
        if not units:
            return []
        spans: list[tuple[int, int]] = []
        cur_start = units[0][0]
        for u_start, u_end in units[1:]:
            if u_end - cur_start > self.max_chars:
                spans.append((cur_start, u_start))
                cur_start = u_start
        spans.append((cur_start, end))
        return spans

    def _units(self, text: str, start: int, end: int) -> list[tuple[int, int]]:
        """Paragraphs within the span, each split further if longer than max_chars."""
        units: list[tuple[int, int]] = []
        pos = start
        for m in re.finditer(r"\n\s*\n", text[start:end]):
            p_end = start + m.start()
            if pos < p_end:
                units.extend(self._split_long(text, pos, p_end))
            pos = start + m.end()
        if pos < end:
            units.extend(self._split_long(text, pos, end))
        # drop leading whitespace-only unit at the section start (cannot happen after strip, safe)
        return [(a, b) for a, b in units if text[a:b].strip()]

    def _split_long(self, text: str, start: int, end: int) -> list[tuple[int, int]]:
        if end - start <= self.max_chars:
            return [(start, end)]
        out: list[tuple[int, int]] = []
        pos = start
        for m in _SENTENCE_END.finditer(text[start:end]):
            s_end = start + m.start()
            if s_end > pos:
                out.extend(self._hard_split(pos, s_end))
            pos = start + m.end()
        if pos < end:
            out.extend(self._hard_split(pos, end))
        # re-pack sentences up to max_chars so a long paragraph becomes few chunks, not many
        packed: list[tuple[int, int]] = []
        for a, b in out:
            if packed and b - packed[-1][0] <= self.max_chars:
                packed[-1] = (packed[-1][0], b)
            else:
                packed.append((a, b))
        return packed

    def _hard_split(self, start: int, end: int) -> list[tuple[int, int]]:
        return [(a, min(a + self.max_chars, end)) for a in range(start, end, self.max_chars)]


STRATEGIES: dict[str, ChunkStrategy] = {
    "fixed512": FixedSizeStrategy(name="fixed512", size=512, overlap=64),
    "sections512": SectionStrategy(name="sections512", max_chars=512),
}


def chunk_corpus(docs: Iterable[ParsedDoc], strategy: ChunkStrategy) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(strategy.chunk(doc))
    return out


# ---------------------------------------------------------------- CLI


def format_chunk(chunk: Chunk, ids_only: bool = False) -> str:
    header = f"== {chunk.chunk_id}  [{chunk.start}:{chunk.end})  sha256:{chunk.text_hash[:12]}"
    if ids_only:
        return header
    return f"{header}\n{chunk.text}\n"


def show_doc(doc_id: str, strategy: ChunkStrategy, corpus: Path, ids_only: bool) -> int:
    doc = load_doc(doc_id, corpus)
    chunks = strategy.chunk(doc)
    print(
        f"# {doc.doc_id}: {len(doc.text)} chars -> {len(chunks)} chunks "
        f"(strategy={strategy.name}, file={doc.path.relative_to(corpus.resolve())})"
    )
    for c in chunks:
        print(format_chunk(c, ids_only))
    return 0


def list_docs(strategy: ChunkStrategy, corpus: Path) -> int:
    docs = load_corpus(corpus)
    if not docs:
        print(f"no documents under {corpus}", file=sys.stderr)
        return 1
    for doc in docs:
        print(f"{doc.doc_id}\t{len(doc.text)} chars\t{len(strategy.chunk(doc))} chunks")
    return 0


def grep_chunks(pattern: str, strategy: ChunkStrategy, corpus: Path, context: int = 60) -> int:
    """Print every chunk whose text matches `pattern` (case-insensitive regex) with a snippet."""
    rx = re.compile(pattern, re.IGNORECASE)
    hits = 0
    for chunk in chunk_corpus(load_corpus(corpus), strategy):
        m = rx.search(chunk.text)
        if not m:
            continue
        hits += 1
        lo, hi = max(0, m.start() - context), min(len(chunk.text), m.end() + context)
        snippet = " ".join(chunk.text[lo:hi].split())
        print(f"{chunk.chunk_id}\t...{snippet}...")
    print(f"# {hits} chunks match {pattern!r}", file=sys.stderr)
    return 0 if hits else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ingest.chunk", description=__doc__.splitlines()[0])
    ap.add_argument("--strategy", choices=sorted(STRATEGIES), default="fixed512")
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="corpus root directory")
    ap.add_argument("--ids-only", action="store_true", help="print chunk headers without text")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--show", metavar="DOC", help="print one document's chunks with ids")
    mode.add_argument("--list", action="store_true", help="list doc ids with chunk counts")
    mode.add_argument("--grep", metavar="REGEX", help="print chunk ids whose text matches")
    args = ap.parse_args(argv)

    strategy = STRATEGIES[args.strategy]
    try:
        if args.list:
            return list_docs(strategy, args.corpus)
        if args.grep:
            return grep_chunks(args.grep, strategy, args.corpus)
        return show_doc(args.show, strategy, args.corpus, args.ids_only)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    # Let `python -m ingest.chunk --show x | head` exit quietly instead of tracing BrokenPipeError.
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    sys.exit(main())
