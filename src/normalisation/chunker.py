import re
from dataclasses import dataclass

@dataclass
class Passage:
    passage_id: str
    doc_id: str
    page: int
    position: int
    text: str
    section: str = None

HEADING_RE = re.compile(r'^(?:\d+(?:\.\d+)*)\s+[A-ZÀ-Ÿ][^\n]{2,80}$')

def normalize_text(text: str) -> str:
    text = re.sub(r'-\n', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def chunk_document(doc_meta: dict, max_chars: int = 1200, overlap: int = 150) -> list:
    passages = []
    buf, buf_page, section = '', 0, None
    counter = 0

    def flush():
        nonlocal buf, counter
        if len(buf.strip()) < 50:
            buf = ''
            return
        passages.append(Passage(
            passage_id=f"{doc_meta['doc_id']}_pass{counter:04d}",
            doc_id=doc_meta['doc_id'],
            page=buf_page,
            position=counter,
            text=buf.strip(),
            section=section
        ))
        counter += 1
        buf = buf[-overlap:] if overlap else ''

    for block in doc_meta['text_blocks']:
        txt = normalize_text(block['text'])
        if not txt:
            continue
        if HEADING_RE.match(txt) and len(buf) > 0:
            flush()
            section = txt
        buf_page = block['page']
        if len(buf) + len(txt) > max_chars and buf:
            flush()
        buf += txt + '\n'

    flush()
    return passages
