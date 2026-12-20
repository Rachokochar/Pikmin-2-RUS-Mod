"""Update BFN metrics and both copies of the HD font, keeping the original IA4 sheets."""
import io

import numpy as np
from build_mod import glyph_box, replace_archive, yaz_encode
from font_renderer import (
    CELL,
    EM,
    FACE,
    HD,
    TRACK,
    glyph_rgba,
    read_pack,
    render_fill,
    sheet_map,
    write_pack,
)
from inspect_assets import ROMFS, font_sections, rarc, yaz_decode
from PIL import Image, ImageFont

PACKS = ['EUFont', 'CommonFont']


def build_sheets(wid):
    face = ImageFont.truetype(str(FACE), EM*4)
    L_sheets = [np.zeros((768, 768), np.uint8) for _ in range(3)]
    A_sheets = [np.zeros((768, 768), np.uint8) for _ in range(3)]
    for code in range(32, 256):
        try:
            ch = bytes([code]).decode('cp1251')
        except UnicodeDecodeError:
            ch = ''
        sheet, box = glyph_box(code - 32)
        if ch in ('', '\xad'):
            left, adv = 0, 0 if ch == '\xad' else wid[12+(code-32)*2+1]
        elif ch in (' ', '\xa0'):
            left, adv = 0, round((face.getlength(' ')/4 + TRACK)/HD)
        else:
            cov, left, adv = render_fill(face, ch)
            L, A = glyph_rgba(cov)
            y, x = box[1]*HD, box[0]*HD
            L_sheets[sheet][y:y+CELL, x:x+CELL] = L
            A_sheets[sheet][y:y+CELL, x:x+CELL] = A
        wid[12+(code-32)*2:14+(code-32)*2] = bytes((left, adv))
    pngs = []
    for k in range(3):
        im = Image.merge('LA', (Image.fromarray(L_sheets[k]), Image.fromarray(A_sheets[k])))
        buf = io.BytesIO()
        im.save(buf, 'PNG', optimize=True)
        pngs.append(buf.getvalue())
    return pngs


def build():
    archive = yaz_decode((ROMFS / 'pikmin2/message/font_foreign.szs').read_bytes())
    font = rarc(archive)[0][1]
    blocks = font_sections(font)
    wid = bytearray(blocks[b'WID1'][0])
    pngs = build_sheets(wid)
    newfont = font[:32] + blocks[b'INF1'][0] + blocks[b'GLY1'][0] + blocks[b'MAP1'][0] + bytes(wid)
    assert len(newfont) == len(font)
    assert font_sections(newfont)[b'GLY1'][0] == blocks[b'GLY1'][0]
    szs = yaz_encode(replace_archive(archive, {'pikmin2main.bfn': newfont}))

    # Both texture packs: keep hash order/flags, replace only the 3 font-sheet PNGs.
    # The HD entry for low-res sheet k is found by matching the original sheet pixels.
    meta = {}
    for name in PACKS:
        ents = read_pack(name)
        mapping = sheet_map(ents, blocks[b'GLY1'][0])
        new = [list(e) for e in ents]
        for sheet, idx in mapping.items():
            assert new[idx][2].startswith(b'\x89PNG')
            new[idx][2] = pngs[sheet]
        meta[name] = write_pack([(e[0], e[1], e[2]) for e in new])
    return {'szs': szs, 'meta': meta}
