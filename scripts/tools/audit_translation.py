def tokens(raw):
    p = 0;
    text = bytearray()
    while p < len(raw):
        if raw[p] == 26:
            if text: yield 'text', bytes(text)
            text.clear()
            n = raw[p + 1];
            yield ('control', raw[p:p + n]);
            p += n
        else:
            text.append(raw[p]);p += 1
    if text: yield ('text', bytes(text))


def readable(raw, encoding):
    return ''.join(v.decode(encoding) if k == 'text' else '{' + v.hex() + '}' for k, v in tokens(raw))
