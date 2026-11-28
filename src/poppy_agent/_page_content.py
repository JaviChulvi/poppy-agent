"""Extract bounded static text without loading or executing page content."""

from html.parser import HTMLParser
import re
import unicodedata

MAX_PAGE_BYTES = 262144
MAX_PAGE_TEXT = 16000
MAX_PAGE_TITLE = 300


def _clean(value):
    value = ''.join(' ' if c.isspace() else c for c in value if c.isspace() or not unicodedata.category(c).startswith('C'))
    return re.sub(r'\s+', ' ', value).strip()


class _VisibleText(HTMLParser):
    _ignored = frozenset({'script', 'style', 'template', 'noscript', 'svg', 'canvas', 'head'})
    _block = frozenset({'address', 'article', 'aside', 'blockquote', 'br', 'div', 'dl', 'dt', 'dd', 'footer', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'header', 'hr', 'li', 'main', 'nav', 'p', 'pre', 'section', 'table', 'td', 'th', 'tr'})
    _void = frozenset({'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'param', 'source', 'track', 'wbr'})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden = []
        self.in_title = False
        self.titles = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == 'body' and self.hidden == ['head']:
            self.hidden.clear()
        if tag == 'title' and (not self.hidden or self.hidden == ['head']):
            self.in_title = True
            return
        hidden_attr = any(
            k == 'hidden' or (k == 'aria-hidden' and (v or '').strip().lower() == 'true')
            or (k == 'style' and re.search(r'(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\s*(?:!important\s*)?(?:;|$)', (v or ''), re.I))
            for k, v in attrs
        )
        if self.hidden or tag in self._ignored or hidden_attr:
            if tag not in self._void:
                self.hidden.append(tag)
            return
        if tag in self._block:
            self.parts.append(' ')

    def handle_endtag(self, tag):
        if tag == 'title' and self.in_title:
            self.in_title = False
            return
        if self.hidden:
            if tag == self.hidden[-1]:
                self.hidden.pop()
            return
        if tag in self._block:
            self.parts.append(' ')

    def handle_data(self, data):
        if self.in_title:
            self.titles.append(data)
        elif not self.hidden:
            self.parts.append(data)


def extract_page_content(content: bytes, content_type: str) -> dict:
    """Return sanitized static text; do not infer missing JavaScript-rendered content."""
    if not isinstance(content, bytes) or len(content) > MAX_PAGE_BYTES:
        raise ValueError('Invalid or oversized page')
    if not isinstance(content_type, str):
        raise ValueError('Unsupported page content type')
    pieces = [p.strip() for p in content_type.split(';')]
    kind = pieces[0].lower()
    if kind not in {'text/html', 'text/plain'}:
        raise ValueError('Unsupported page content type')
    for parameter in pieces[1:]:
        name, sep, value = parameter.partition('=')
        if name.strip().lower() == 'charset' and (not sep or value.strip().strip('"').lower() not in {'utf-8', 'utf8'}):
            raise ValueError('Unsupported page charset')
    try:
        decoded = content.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        raise ValueError('Invalid page encoding') from exc
    if kind == 'text/html':
        parser = _VisibleText()
        parser.feed(decoded)
        parser.close()
        title = _clean(''.join(parser.titles))
        text = _clean(''.join(parser.parts))
    else:
        title, text = '', _clean(decoded)
    return {'title': title[:MAX_PAGE_TITLE], 'text': text[:MAX_PAGE_TEXT], 'truncated': len(title) > MAX_PAGE_TITLE or len(text) > MAX_PAGE_TEXT}
