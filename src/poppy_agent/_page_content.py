"""Extract bounded static text without loading or executing page content."""
from __future__ import annotations

import re
import unicodedata
from html.parser import HTMLParser
from typing import Any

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
    _optional_end = frozenset({'p', 'li', 'dt', 'dd', 'option', 'optgroup', 'tr', 'td', 'th', 'thead', 'tbody', 'tfoot', 'colgroup', 'rt', 'rp', 'rb', 'rtc'})
    _p_close = frozenset({
        'address', 'article', 'aside', 'blockquote', 'dd', 'details', 'dialog', 'div', 'dl',
        'dt', 'fieldset', 'figcaption', 'figure', 'footer', 'form', 'h1', 'h2', 'h3', 'h4',
        'h5', 'h6', 'header', 'hgroup', 'hr', 'li', 'main', 'menu', 'nav', 'ol', 'p', 'pre',
        'search', 'section', 'table', 'tbody', 'td', 'tfoot', 'th', 'thead', 'tr', 'ul',
    })
    _implied_start_close = {
        'p': _p_close,
        'li': frozenset({'li'}),
        'dt': frozenset({'dt', 'dd'}),
        'dd': frozenset({'dt', 'dd'}),
        'option': frozenset({'option', 'optgroup'}),
        'optgroup': frozenset({'optgroup'}),
        'td': frozenset({'td', 'th', 'tr', 'thead', 'tbody', 'tfoot'}),
        'th': frozenset({'td', 'th', 'tr', 'thead', 'tbody', 'tfoot'}),
        'tr': frozenset({'tr', 'thead', 'tbody', 'tfoot'}),
        'thead': frozenset({'thead', 'tbody', 'tfoot'}),
        'tbody': frozenset({'thead', 'tbody', 'tfoot'}),
        'tfoot': frozenset({'thead', 'tbody', 'tfoot'}),
        'rb': frozenset({'rb', 'rtc'}),
        'rtc': frozenset({'rb', 'rtc'}),
        'rt': frozenset({'rb', 'rt', 'rp', 'rtc'}),
        'rp': frozenset({'rb', 'rt', 'rp', 'rtc'}),
    }
    _parent_closes = {
        'ul': frozenset({'li'}),
        'ol': frozenset({'li'}),
        'menu': frozenset({'li'}),
        'dl': frozenset({'dt', 'dd'}),
        'optgroup': frozenset({'option'}),
        'select': frozenset({'option', 'optgroup'}),
        'tr': frozenset({'td', 'th'}),
        'thead': frozenset({'td', 'th', 'tr'}),
        'tbody': frozenset({'td', 'th', 'tr'}),
        'tfoot': frozenset({'td', 'th', 'tr'}),
        'table': frozenset({'td', 'th', 'tr', 'thead', 'tbody', 'tfoot', 'colgroup'}),
        'ruby': frozenset({'rb', 'rt', 'rp', 'rtc'}),
    }
    _p_parent_end = (_p_close - {'hr', 'p'}) | frozenset({'body', 'html', 'li', 'dd', 'dt', 'td', 'th'})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden = []
        self._hidden_counts: dict[str, int] = {}
        self.in_title = False
        self.titles = []
        self.parts = []

    def _push_hidden(self, tag):
        self.hidden.append(tag)
        self._hidden_counts[tag] = self._hidden_counts.get(tag, 0) + 1

    def _pop_hidden(self):
        popped = self.hidden.pop()
        remaining = self._hidden_counts.get(popped, 1) - 1
        if remaining > 0:
            self._hidden_counts[popped] = remaining
        else:
            self._hidden_counts.pop(popped, None)

    def _close_implied_by_start(self, tag):
        while self.hidden:
            top = self.hidden[-1]
            if top == 'colgroup':
                if tag in ('col', 'template'):
                    break
                self._pop_hidden()
                continue
            closers = self._implied_start_close.get(top)
            if closers is not None and tag in closers:
                self._pop_hidden()
                continue
            break

    def handle_starttag(self, tag, attrs):
        if tag == 'body' and self.hidden == ['head']:
            self.hidden.clear()
            self._hidden_counts.clear()
        self._close_implied_by_start(tag)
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
                self._push_hidden(tag)
            return
        if tag in self._block:
            self.parts.append(' ')

    def handle_endtag(self, tag):
        if tag == 'title' and self.in_title:
            self.in_title = False
            return
        if self.hidden:
            if self._hidden_counts.get(tag):
                if tag == self.hidden[-1]:
                    self._pop_hidden()
                    return
                for i in range(len(self.hidden) - 1, -1, -1):
                    if self.hidden[i] == tag:
                        for _ in range(len(self.hidden) - i):
                            self._pop_hidden()
                        return
                    if self.hidden[i] not in self._optional_end:
                        return
                return
            closable = self._parent_closes.get(tag, frozenset())
            if tag in self._p_parent_end:
                closable = closable | frozenset({'p'})
            while self.hidden and self.hidden[-1] in closable:
                self._pop_hidden()
            return
        if tag in self._block:
            self.parts.append(' ')

    def handle_data(self, data):
        if self.in_title:
            self.titles.append(data)
        elif not self.hidden:
            self.parts.append(data)


def extract_page_content(content: bytes, content_type: str) -> dict[str, Any]:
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
