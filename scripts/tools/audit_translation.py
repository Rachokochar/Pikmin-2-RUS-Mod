def tokens(raw):
    """Split game text into ('text', bytes) and ('control', bytes) parts."""
    pos = 0
    start = 0
    while pos < len(raw):
        if raw[pos] == 26:
            if start < pos:
                yield 'text', raw[start:pos]
            if pos + 2 > len(raw):
                raise ValueError(f'Truncated control code at offset {pos}')
            size = raw[pos + 1]
            if size < 2 or pos + size > len(raw):
                raise ValueError(f'Invalid control code length {size} at offset {pos}')
            yield 'control', raw[pos:pos + size]
            pos += size
            start = pos
        else:
            pos += 1
    if start < pos:
        yield 'text', raw[start:pos]


def readable(raw, encoding):
    return ''.join(v.decode(encoding) if k == 'text' else '{' + v.hex() + '}' for k, v in tokens(raw))
