"""Update BFN metrics and both copies of the HD font, keeping the original IA4 sheets."""
import io
import numpy as np
from PIL import Image, ImageFont
from inspect_assets import ROMFS, font_sections, yaz_decode, rarc
from build_mod import glyph_box, replace_archive, yaz_encode
from font_renderer import (
    read_pack, write_pack, render_fill, glyph_rgba, sheet_map,
    FACE, HD, CELL, EM, TRACK,
)

PACKS = ['EUFont', 'CommonFont']

def build_sheets(wid):
    face = ImageFont.truetype(str(FACE), EM*4)
    L_sheets = [np.zeros((768, 768), np.uint8) for _ in range(3)]
    A_sheets = [np.zeros((768, 768), np.uint8) for _ in range(3)]
    info = []
    for code in range(32, 256):
        try: ch = bytes([code]).decode('cp1251')
        except UnicodeDecodeError: ch = ''
        sheet, box = glyph_box(code - 32)
        if ch in ('', '\xad'):
            left, adv, notes = 0, 0 if ch == '\xad' else wid[12+(code-32)*2+1], ['empty']
        elif ch in (' ', '\xa0'):
            left, adv = 0, round((face.getlength(' ')/4 + TRACK)/HD); notes = ['space']
        else:
            cov, left, adv, notes = render_fill(face, ch)
            L, A = glyph_rgba(cov)
            y, x = box[1]*HD, box[0]*HD
            L_sheets[sheet][y:y+CELL, x:x+CELL] = L
            A_sheets[sheet][y:y+CELL, x:x+CELL] = A
        wid[12+(code-32)*2:14+(code-32)*2] = bytes((left, adv))
        info.append({'byte': code, 'char': ch, 'left': left, 'advance': adv, 'notes': notes})
    pngs = []
    for k in range(3):
        im = Image.merge('LA', (Image.fromarray(L_sheets[k]), Image.fromarray(A_sheets[k])))
        buf = io.BytesIO(); im.save(buf, 'PNG', optimize=True); pngs.append(buf.getvalue())
    return pngs, info

def build():
    archive = yaz_decode((ROMFS / 'pikmin2/message/font_foreign.szs').read_bytes())
    font = rarc(archive)[0][1]
    blocks = font_sections(font)
    wid = bytearray(blocks[b'WID1'][0])
    pngs, info = build_sheets(wid)
    newfont = font[:32] + blocks[b'INF1'][0] + blocks[b'GLY1'][0] + blocks[b'MAP1'][0] + bytes(wid)
    assert len(newfont) == len(font)
    assert font_sections(newfont)[b'GLY1'][0] == blocks[b'GLY1'][0]
    szs = yaz_encode(replace_archive(archive, {'pikmin2main.bfn': newfont}))

    # Both texture packs: keep hash order/flags, replace only the 3 font-sheet PNGs.
    # The HD entry for low-res sheet k is found by matching the original sheet pixels.
    packs, mapping = {}, {}
    for name in PACKS:
        ents = read_pack(name)
        m = sheet_map(ents, blocks[b'GLY1'][0])
        mapping[name] = m
        new = [list(e) for e in ents]
        for sheet, idx in m.items():
            assert new[idx][2].startswith(b'\x89PNG')
            new[idx][2] = pngs[sheet]
        packs[name] = dict(old=ents, new=new)
    return dict(font=font, szs=szs, packs=packs, pngs=pngs, info=info, wid=wid, mapping=mapping,
                meta={n: write_pack([(e[0], e[1], e[2]) for e in v['new']]) for n, v in packs.items()})
