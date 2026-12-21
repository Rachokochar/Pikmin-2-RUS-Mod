"""Localize the animated letter panes and the fixed title textures."""

import struct
from collections import Counter
from functools import partial

import numpy as np
from PIL import Image, ImageOps

from scripts.tools.build_mod import align, yaz_encode
from scripts.tools.inspect_assets import rarc, yaz_decode


def u16(data, offset):
    return struct.unpack_from('<H', data, offset)[0]


def chunks(data):
    assert data[:8] == b'NRCS2olb'
    offset = 32
    while True:
        tag, size = struct.unpack_from('<4sI', data, offset)
        assert size >= 8 and offset + size <= len(data)
        if tag == b'1TXE':
            break
        yield tag, offset, size
        offset += size


def texture(image, original):
    """Encode a single-level Switch BTI (I4, IA4, or IA8)."""
    fmt = original[0]
    width, height = image.size
    tile_width, tile_height = {0: (8, 8), 2: (8, 4), 3: (4, 4)}[fmt]
    padded = Image.new('LA', (align(width, tile_width), align(height, tile_height)))
    padded.paste(image)
    pixels = np.asarray(padded, dtype=np.uint16)
    if fmt == 0:
        values = (pixels[:, :, 1] + 8) // 17
        pixels = ((values[:, ::2] << 4) | values[:, 1::2])[:, :, None]
        tile_width //= 2
    elif fmt == 2:
        pixels = (((pixels[:, :, 1] + 8) // 17 << 4) | ((pixels[:, :, 0] + 8) // 17))[:, :, None]
    data = pixels.reshape(padded.height // tile_height, tile_height, -1, tile_width, pixels.shape[-1])
    header = bytearray(original[:32])
    struct.pack_into('<HH', header, 2, width, height)
    assert header[24] == 1 and struct.unpack_from('<I', header, 28)[0] == 32
    return bytes(header) + data.transpose(0, 2, 1, 3, 4).astype('u1').tobytes()


def repack(archive, files):
    """Rebuild the four-directory CRAR used by these screens; new files go in timg."""
    base = 32
    count, nodes, entry_count, entries, str_size, strings = struct.unpack_from('<6I', archive, base)
    directory = bytearray(archive[base + nodes:base + nodes + count * 16])
    table = bytearray(archive[base + entries:base + entries + entry_count * 24])
    names = bytearray(archive[base + strings:base + strings + str_size])
    originals = {name: (offset - base - entries) // 24 for name, _, offset, _ in rarc(archive)}
    if files.keys() - originals.keys():
        timg = next(i for i in range(0, len(directory), 16) if directory[i:i + 4] == b'GMIT')
        children, first = struct.unpack_from('<HI', directory, timg + 10)
        insert = first + children
        new_names = sorted(files.keys() - originals.keys())
        added = len(new_names)
        assert insert <= entry_count
        originals = {name: index + added if index >= insert else index for name, index in originals.items()}
        new_entries = bytearray()
        for i, name in enumerate(new_names):
            offset = len(names)
            names.extend(name.encode('ascii') + b'\0')
            name_hash = 0
            for char in name.encode('ascii'):
                name_hash = (name_hash * 3 + char) & 0xffff
            originals[name] = insert + i
            new_entries.extend(struct.pack('<HHHBBIIII', entry_count + i, name_hash, offset, 0, 0x11, 0, 0, 0, 0))
        table[insert * 24:insert * 24] = new_entries
        struct.pack_into('<H', directory, timg + 10, children + added)
        for i in range(0, len(directory), 16):
            start = struct.unpack_from('<I', directory, i + 12)[0]
            if i != timg and start >= insert:
                struct.pack_into('<I', directory, i + 12, start + added)
        entry_count += added

    payload = bytearray()
    for name, index in sorted(originals.items(), key=lambda item: item[1]):
        assert table[index * 24 + 7] & 0x10
        data = files[name]
        struct.pack_into('<II', table, index * 24 + 8, len(payload), len(data))
        payload.extend(data)
        payload.extend(bytes(-len(payload) % 32))
    header = bytearray(archive[:base + nodes])
    header.extend(directory)
    header.extend(bytes(-len(header) % 32))
    entry_offset = len(header) - base
    header.extend(table)
    header.extend(bytes(-len(header) % 32))
    string_offset = len(header) - base
    header.extend(names)
    header.extend(bytes(-len(header) % 32))
    data_offset = len(header) - base
    struct.pack_into('<I', header, 4, len(header) + len(payload))
    struct.pack_into('<III', header, 12, data_offset, len(payload), len(payload))
    struct.pack_into('<5I', header, 40, entry_count, entry_offset, data_offset - string_offset, string_offset,
                     (struct.unpack_from('<I', archive, 56)[0] & 0xffff0000) | entry_count)
    result = bytes(header + payload)
    assert {name: data for name, data, _, _ in rarc(result)} == files
    return yaz_encode(result)


class Layout:
    def __init__(self, data):
        self.data = bytearray(data)
        sections = list(chunks(data))
        self.tex, self.tex_size = next((p, n) for tag, p, n in sections if tag == b'1XET')
        self.mat, self.mat_size = next((p, n) for tag, p, n in sections if tag == b'1TAM')
        table = self.tex + struct.unpack_from('<I', data, self.tex + 12)[0]
        self.refs = []
        for i in range(u16(data, table)):
            start = table + u16(data, table + 2 + i * 2)
            self.refs.append(data[start:start + 2 + data[start + 1]])
        self.offsets = list(struct.unpack_from('<23I', data, self.mat + 12))
        self.slots = {}
        for tag, p, _ in sections:
            if tag != b'2CIP':
                continue
            name = data[p + 24:p + 32][::-1].strip(b'\0').decode('ascii')
            material = u16(data, p + 84)
            index = u16(data, self.mat + self.offsets[1] + material * 2)
            field = self.mat + self.offsets[0] + index * 232 + 56
            self.slots[name] = (p, field)
        self.users = Counter(field for _, field in self.slots.values())
        self.count = len(self.refs)
        mapping = self.mat + self.offsets[11]
        assert [u16(data, mapping + 2 * i) for i in range(self.count)] == list(range(self.count))

    def name(self, pane):
        return self.refs[u16(self.data, self.slots[pane][1])][2:].decode('ascii').lower()

    def set(self, pane, name, width=None, x=None):
        p, field = self.slots[pane]
        assert self.users[field] == 1, pane
        ref = bytes((2, len(name))) + name.encode('ascii')
        if ref not in self.refs:
            self.refs.append(ref)
        struct.pack_into('<H', self.data, field, self.refs.index(ref))
        if width is not None:
            struct.pack_into('<f', self.data, p + 40, width)
        if x is not None:
            struct.pack_into('<f', self.data, p + 68, x)

    def finish(self):
        relative = self.offsets[11] + 2 * self.count
        insertion = self.mat + relative
        extra = b''.join(struct.pack('<H', i) for i in range(self.count, len(self.refs)))
        extra += bytes(-len(extra) % 32)
        self.data[insertion:insertion] = extra
        struct.pack_into('<23I', self.data, self.mat + 12,
                         *(off + len(extra) if off >= relative else off for off in self.offsets))
        struct.pack_into('<I', self.data, self.mat + 4, self.mat_size + len(extra))
        texture_table = bytearray(struct.pack('<H', len(self.refs)))
        cursor = 2 + 2 * len(self.refs)
        for ref in self.refs:
            texture_table.extend(struct.pack('<H', cursor))
            cursor += len(ref)
        texture_table.extend(b''.join(self.refs))
        block = bytearray(self.data[self.tex:self.tex + 16]) + texture_table
        block.extend(bytes(-len(block) % 32))
        struct.pack_into('<IH', block, 4, len(block), len(self.refs))
        self.data[self.tex:self.tex + self.tex_size] = block
        struct.pack_into('<I', self.data, 8, len(self.data))
        return bytes(self.data)


class Motion:
    def __init__(self, data):
        assert data[:8] == b'1D3J1kcb' and data[32:36] == b'1KNA'
        self.data = bytearray(data)
        keys, _, _, translations = struct.unpack_from('<4I', data, 52)
        self.keys = 32 + keys
        self.translations = 32 + translations
        self.count = u16(data, 50)
        self.extra = bytearray()

    def move(self, pane_id, target, key=-1):
        offset = self.keys + (pane_id * 9 + 2) * 6
        count, index, mode = struct.unpack_from('<3H', self.data, offset)
        assert count and mode in (0, 1)
        stride = 1 if count == 1 else 3 + mode
        start = self.translations + index * 4
        vals = list(struct.unpack_from(f'<{count * stride}f', self.data, start))
        positions = range(0 if count == 1 else 1, len(vals), stride)
        delta = target - vals[positions[key if len(positions) > 1 else 0]]
        for pos in positions:
            vals[pos] += delta
        struct.pack_into('<H', self.data, offset + 2, self.count + len(self.extra) // 4)
        self.extra.extend(struct.pack(f'<{len(vals)}f', *vals))

    def finish(self):
        end = self.translations + 4 * self.count
        struct.pack_into('<H', self.data, 50, self.count + len(self.extra) // 4)
        self.data[end:] = self.extra
        self.data.extend(bytes(-len(self.data) % 32))
        struct.pack_into('<I', self.data, 8, len(self.data))
        struct.pack_into('<I', self.data, 36, len(self.data) - 32)
        return bytes(self.data)


MENU = (
    ('Pga', range(5), 'НАЧАТЬ', 0, 150),
    ('Pvs', (0, 8, *range(1, 8)), 'БОЙ ВДВОЁМ', 0, 259),
    ('Pch', range(13), 'РЕЖИМ ИСПЫТАНИЙ', 0, 375),
    ('Pop', range(7), 'НАСТРОЙКИ', 0, 211),
    ('Phs', range(10), 'РЕКОРДЫ', 0, 260),
    ('Pom', range(7), 'БОНУСЫ', 0, 199),
)
COURSES = (
    ('Лес пробуждения', [f'PET{i:02d}' for i in (0, 1, 2, 3, 4, 12, 6, 5, 7, 8, 9, 10, 11)]),
    ('Загадочный водоём', [f'PICT_{i:03d}' for i in range(3, 17)]),
    ('Дикие пустоши', [f'PICT_{i:03d}' for i in range(17, 28)]),
)


def screen_labels(files, name, labels, glass, alternate=None, aliases=None):
    layout = Layout(files[name + '.blo'])
    motions = [Motion(files[n + '.bck']) for n in (name, alternate) if n]
    assigned = {}
    for panes, text, center, width, *reference in labels:
        first = layout.slots[panes[0]][0]
        height = struct.unpack_from('<f', layout.data, first + 44)[0]
        display = glass(text, (round(width * 4), round(height * 4)), fill_width=True)
        # Split only at empty columns so a letter stays attached to one animated pane.
        active = np.any(np.asarray(display.getchannel('A')) > 16, axis=0)
        edges = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
        assert len(edges) > 0
        cuts = [0, *((r + l) // 2 for r, l in zip(edges[:-1, 1], edges[1:, 0])), display.width]
        if len(cuts) > len(panes) + 1:
            cuts = [cuts[round(i * (len(cuts) - 1) / len(panes))] for i in range(len(panes) + 1)]
        for j, pane in enumerate(panes):
            p, _ = layout.slots[pane]
            header = files[layout.name(pane)]
            if j < len(cuts) - 1:
                left, right = cuts[j:j + 2]
                unit = display.crop((left, 0, right, display.height))
            else:
                left, right = display.width, display.width + 4
                unit = Image.new('LA', (4, display.height))
            piece_width = (right - left) / 4
            if not name.startswith('course_name'):
                unit = unit.resize((max(2, round(piece_width * 2)), round(height * 2)), Image.Resampling.LANCZOS)
            tex = f'ru_{name}_{pane.lower()}.bti'
            assert tex not in files
            files[tex] = texture(unit, header)
            anchor = layout.data[p + 21] % 3
            x = center - width / 2 + left / 4 + piece_width * anchor / 2
            for motion in motions:
                motion.move(u16(layout.data, p + 18), x, reference[0] if reference else -1)
            layout.set(pane, tex, piece_width, x)
            assigned[pane] = tex
            for alias in (aliases or {}).get(pane, ()):
                layout.set(alias, tex, piece_width)
                assigned[alias] = tex
    files[name + '.blo'] = layout.finish()
    rebuilt = Layout(files[name + '.blo'])
    assert set(rebuilt.slots) == set(layout.slots)
    assert all(rebuilt.name(pane) == tex for pane, tex in assigned.items())
    for n, motion in zip((n for n in (name, alternate) if n), motions):
        files[n + '.bck'] = motion.finish()


def press_start(files, name, glass):
    layout_path, motion_path = name + '.blo', name + '.bck'
    layout = Layout(files[layout_path])
    motion = Motion(files[motion_path])
    panes = ('Pps00', 'Pps01', 'Pps02', 'Pps03', 'Pps09')
    left = -217
    # The game drives the original five letter panes during the title sequence.
    for pane, text in zip(panes, ('НА', 'Ж', 'М', 'И', 'ТЕ'), strict=True):
        pos, _ = layout.slots[pane]
        height = struct.unpack_from('<f', layout.data, pos + 44)[0]
        assert layout.data[pos + 21] % 3 == 1
        width = 28 * len(text)
        x = left + width / 2
        glyph = glass(text, (width * 4, 192))
        tex = f'ru_{name}_{pane.lower()}.bti'
        files[tex] = texture(glyph.resize((width * 2, round(height * 2)), Image.Resampling.LANCZOS), files[layout.name(pane)])
        layout.set(pane, tex, width, x)
        motion.move(u16(layout.data, pos + 18), x)
        left += width
    files[layout_path] = layout.finish()
    files[motion_path] = motion.finish()


def icon_image(data):
    """Untile IA4 or IA8 icons into luminance and alpha channels."""
    width, height = struct.unpack_from('<HH', data, 2)
    tile = {2: 8, 3: 4}[data[0]]
    pixels = np.frombuffer(data, dtype=np.uint8, offset=32)
    tiles = pixels.reshape(height // 4, width // tile, 4, tile, -1)
    pixels = tiles.transpose(0, 2, 1, 3, 4).reshape(height, width, -1)
    if data[0] == 2:
        pixels = np.concatenate(((pixels & 15) * 17, (pixels >> 4) * 17), axis=-1)
    image = Image.fromarray(pixels)
    assert texture(image, data) == data
    return image


def screens(romfs, glass, bubble):
    # Course 00 needs its original BTI hashes for the CommonTexture HD title and mask.
    archives = ['title', 'file_select', *(f'res_course_name{i:02d}' for i in range(1, 4))]
    for name in archives:
        for language in ('engUS', 'engEU'):
            path = f'pikmin2/new_screen/{language}/{name}.szs'
            archive = yaz_decode((romfs / path).read_bytes())
            files = {n: d for n, d, _, _ in rarc(archive)}
            if name == 'title':
                labels = [([f'{tag}{i:02d}' for i in order], text, center, width) for tag, order, text, center, width in MENU]
                screen_labels(files, 'title_menu_6', labels, partial(glass, fill_height=True), 'title_menu_5')
                for variant in 'abcd':
                    press_start(files, f'push_start_{variant}', glass)
            elif name == 'file_select':
                # Leave dicon_icon intact: both the HUD and saves use the HD Day bubble.
                original = files['new_icon.bti']
                icon = icon_image(original).resize((384, 448), Image.Resampling.LANCZOS)
                icon = bubble(icon, 'Новое', 112, 168, bold_glass=True, menu_label=True)
                files['new_icon.bti'] = texture(icon, original)
            else:
                index = int(name[-2:])
                text, panes = COURSES[index - 1]
                screen_labels(files, f'course_name{index:02d}', [(panes, text, 320, 466)], glass)
            yield path, repack(archive, files)


def numbered(prefix, order):
    return [f'{prefix}{i:02d}' for i in order]


def extra_labels(archive):
    if archive in ('hensai_demo_parsent', 'hensai_demo_kanryo'):
        if archive == 'hensai_demo_parsent':
            # The first three panes are the game's dynamic percentage counter.
            rows = [((3, 4, 5, 10, 11, 12), 'ДОЛГА', 169, 245),
                    ((6, 7, 8, 9, *range(13, 19)), 'ПОГАШЕНО!', 104, 410)]
        else:
            # Leave the raised apostrophe slot blank at the end of the pane list.
            rows = [((0, 1, 2, 4, 5, 6, *range(10, 15), 3), 'ВЫ ПОГАСИЛИ', 196, 563),
                    ((7, 8, 9, *range(15, 26)), 'ВЕСЬ ДОЛГ!', 361, 540)]
        labels = [(numbered('Pfont', ids), text, center, width) for ids, text, center, width in rows]
        aliases = {f'Pfont{i:02d}': [f'Pfonto{i:02d}', f'Pfonty{i:02d}'] for ids, *_ in rows for i in ids}
        yield archive, labels, aliases
    results = {
        'result_title_new': ('PEtext', 12, 'Итоги дня', 320, 435),
        'result_item': ('Ptit', 11, 'Выручка', 448, 320),
        'result_doukutu': ('Ptit', 17, 'Найденные сокровища', 150, 338),
        'result_mail': ('Ptit', 4, 'Почта', 425, 126),
        'result_fuetaheta': ('Ptit', 6, 'Пикмины', 456, 178),
    }
    if archive in results:
        prefix, count, text, center, width = results[archive]
        yield archive, [(numbered(prefix, range(count)), text, center, width)], None
    if archive == 'result_doukutu':
        order = (0, 1, 2, 3, 4, 10, 14, 15, 5, 18, 19, 20, 21)
        shadow = (9, 8, 7, 6, 11, 16, 13, 17, 12, 22, 23, 24, 25)
        # These two layers exit the frame at the end of the animation.
        yield 'doukutu_complete', [(numbered('Pready', order), 'ПЕЩЕРА ПРОЙДЕНА!', 170, 550, 0),
                                   (numbered('Pready', shadow), 'ПЕЩЕРА ПРОЙДЕНА!', 170, 550, 6)], None
    if archive == 'final_floor':
        panes = numbered('Pfont', range(11))
        aliases = {pane: [f'Pfonto{i:02d}', f'Pfonty{i:02d}'] for i, pane in enumerate(panes)}
        yield 'final_floor', [(panes[:5], 'ПОСЛЕДНИЙ', 0, 300), (panes[5:], 'ЭТАЖ!', 0, 342)], aliases
    if archive == 'ready_go':
        for layout in ('ready_go', 'ready_go_reverse'):
            yield layout, [(numbered('Pgo', range(3)), 'ВПЕРЁД!', 80, 144),
                           ([f'Pgo{i:02d}M' for i in range(3)], 'ВПЕРЁД!', 4, 144),
                           (numbered('Pready', (0, 1, 2, 3, 4, 10)), 'ГОТОВЫ?', -12, 308),
                           (numbered('Pready', (9, 8, 7, 6, 5, 11)), 'ГОТОВЫ?', 22, 308)], None
    if archive == 'win_lose':
        for layout, title, size in (('draw', 'НИЧЬЯ!', 5), ('win', 'ПОБЕДА!', 4), ('win_wait', 'ПОБЕДА!', 4),
                                    ('lose', 'ПОРАЖЕНИЕ!', 5), ('lose_wait', 'ПОРАЖЕНИЕ!', 5),
                                    ('time_up', 'ВРЕМЯ ВЫШЛО!', 7), ('time_up_wait', 'ВРЕМЯ ВЫШЛО!', 7)):
            order = (0, 1, 2, 3, 4, 5, 10)[:size]
            shadow = (9, 8, 7, 6) + ((11, 12, 13) if size == 7 else (5,) if size == 5 else ())
            positions = {
                'draw': (-7, -896), 'win': (-22, -24), 'win_wait': (-22, -24),
                'lose': (-7, -2), 'lose_wait': (-7, -896), 'time_up': (58, 52), 'time_up_wait': (58, 400),
            }
            center, shadow_center = positions[layout]
            width = size * 50
            shadow_key = 8 if layout == 'time_up' else 2 if layout in ('win', 'lose') else 0
            yield layout, [(numbered('Pready', order), title, center, width, 0),
                           (numbered('Pready', shadow), 'ПОРАЖЕНИЕ!' if layout == 'draw' else title,
                            shadow_center, width, shadow_key)], None


def final_floor_hud(files, glass):
    layout = Layout(files['cave_pikmin.blo'])
    # Both languages have six usable letter textures, including in challenge mode.
    letters = [r[2:].decode() for r in layout.refs if r.endswith(b'_48.bti') and r[2:].decode() in files]
    pieces = [('ПОС', 8, 112, 12, 31, 12), ('ЛЕД', 10, 143, 8, 31, 0),
              ('НИЙ', 14, 174, 12, 31, -12), ('ЭТ', 4, 130, 29, 26, 7),
              ('АЖ', 6, 156, 29, 26, -7), ('', 1, 0, 0, 1, 0)]
    for tex, (text, index, x, y, width, angle) in zip(letters[:6], pieces, strict=True):
        image = Image.new('LA', (48, 48))
        if text:
            label = glass(text, (width * 6, 96), fill_width=True, fill_height=True)
            image = label.resize(image.size, Image.Resampling.LANCZOS)
        files[tex] = texture(image, files[tex])
        pane = f'PICT_{index:03d}'
        pos, _ = layout.slots[pane]
        layout.set(pane, tex, width, x - width / 2 if layout.data[pos + 21] == 0 else x)
        struct.pack_into('<f', layout.data, pos + 44, 16)
        struct.pack_into('<f', layout.data, pos + 64, angle % 360)
        struct.pack_into('<f', layout.data, pos + 72, y - 8 if layout.data[pos + 21] == 0 else y)
        if not text:
            for unused in (5, 7, 9, 11, 12, 15):
                layout.set(f'PICT_{unused:03d}', tex)
    assert len(layout.refs) == layout.count
    files['cave_pikmin.blo'] = bytes(layout.data)


def cave_width(char):
    return 24 if char in 'лгтсз' else 42 if char.lower() in 'жшщюмфы' else 34


def cave_glyphs(files, glass):
    name = 'new_font_0_eng_pal.blo'
    layout = Layout(files[name])
    fmt = 'xFF{:02X}' if 'xFFC0' in layout.slots else 'xff{:02x}'
    # Reuse the 62 accented letters and two spare panes without growing the scene heap.
    donors = [fmt.format(i) for i in range(0xc0, 0x100) if fmt.format(i) in layout.slots]
    donors.extend(['PICT_098', fmt.format(0xbf)])
    if 'um_s_n2_0.bti' in files:
        layout.set(donors[-1], 'um_s_n2_0.bti')
        assert len(layout.refs) == layout.count
    expected = {}
    for byte, donor in zip(range(0xc0, 0x100), donors, strict=True):
        target = fmt.format(byte - 0xbf)
        pos, _ = layout.slots[donor]
        if target in layout.slots:
            other, _ = layout.slots[target]
            layout.data[other+24:other+32] = layout.data[pos+24:pos+32]
        layout.data[pos+24:pos+32] = target.encode()[::-1].ljust(8, b'\0')
        char = bytes([byte]).decode('cp1251')
        width = cave_width(char)
        struct.pack_into('<f', layout.data, pos + 40, width)
        # The last donor is an inverted question mark; use upright texture coordinates.
        if byte == 0xff:
            upright = layout.slots['x8281'][0]
            layout.data[pos + 96:pos + 112] = layout.data[upright + 96:upright + 112]
        tex = layout.name(donor)
        # Keep the original BTIs for HD lookup. The legacy layout lacks a spare ñ.
        if tex == 'um_hatena_0.bti':
            original = files[tex]
            size = struct.unpack_from('<HH', original, 2)
            glyph = glass(char, (width * 4, 160))
            files[tex] = texture(glyph.resize(size, Image.Resampling.LANCZOS), original)
        expected[target] = tex
    files[name] = bytes(layout.data)
    rebuilt = Layout(files[name])
    assert len(rebuilt.slots) == len(layout.slots) and len(set(expected.values())) == 64
    ya = rebuilt.slots[fmt.format(0x40)][0]
    assert rebuilt.data[ya + 96:ya + 112] == rebuilt.data[upright + 96:upright + 112]
    assert all(rebuilt.name(tag) == tex for tag, tex in expected.items())
    for code, char in zip((0x1e, 0x33, 0x21, 0x27), 'Этаж'):
        assert rebuilt.name(fmt.format(code)) == layout.name(donors[ord(char) - ord('А')])


def extra_screens(romfs, glass, cave_glass):
    archives = ('result_title_new', 'result_item', 'result_doukutu', 'result_mail', 'result_fuetaheta',
                'final_floor', 'ready_go', 'win_lose', 'res_floor_name', 'res_floor_name_eng_pal',
                'res_cave', 'res_challenge_1p',
                'hensai_demo_parsent', 'hensai_demo_kanryo')
    for name in archives:
        for language in ('engUS', 'engEU'):
            path = f'pikmin2/new_screen/{language}/{name}.szs'
            archive = yaz_decode((romfs / path).read_bytes())
            files = {n: d for n, d, _, _ in rarc(archive)}
            if name.startswith('res_floor_name') or name in ('res_cave', 'res_challenge_1p'):
                if name.startswith('res_floor_name'):
                    cave_glyphs(files, cave_glass)
                else:
                    final_floor_hud(files, glass)
                # Preserve the original directory, offsets and padding in the gameplay archive.
                patched = bytearray(archive)
                base = sum(struct.unpack_from('<II', archive, 8))
                for key, old, _, offset in rarc(archive):
                    assert len(files[key]) == len(old)
                    start = base + offset
                    patched[start:start + len(old)] = files[key]
                assert {k: v for k, v, _, _ in rarc(patched)} == files
                yield path, yaz_encode(patched)
                continue
            for layout, labels, aliases in extra_labels(name):
                screen_labels(files, layout, labels, glass, aliases=aliases)
            if name == 'result_title_new':
                # Today's Report has an independent animated apostrophe.
                apostrophe = Layout(files['result_title_new.blo']).name('PICT_003')
                assert apostrophe == 'al_l_kanma_0.bti'
                original = files[apostrophe]
                files[apostrophe] = original[:32] + bytes(len(original) - 32)
            yield path, repack(archive, files)


# Each pair is the visible image and the inverted silhouette used in the transition.
WARNINGS = {
    'gameover': ('Конец игры', 'NotClassificated', 342, 159),
    'orima': ('Олимар без сил!', 'CommonTexture', 94, 202),
    'luji': ('Луи без сил!', 'NotClassificated', 116, 299),
    'louie': ('Луи без сил!', 'CommonTexture', 12, 147),
    'pre': ('Президент без сил!', 'CommonTexture', 80, 97),
    'pikmin': ('Все пикмины погибли!', 'CommonTexture', 308, 206),
}


def warning_image(size, title, mask, glass):
    width, height = size
    label = glass(title, (int(width * .86), int(height * .85)))
    canvas = Image.new('LA', size)
    canvas.paste(label, ((width - label.width) // 2, (height - label.height) // 2))
    if mask:
        return Image.merge('LA', (Image.new('L', size), ImageOps.invert(canvas.getchannel('A'))))
    return canvas


def warning_screens(romfs, glass):
    for language in ('engUS', 'engEU'):
        for name in ('res_gameover', 'res_orimadown', 'res_lujidown', 'res_presidentdown',
                     'res_pikmindown', 'gameover_louie', 'win_lose_reason'):
            path = f'pikmin2/new_screen/{language}/{name}.szs'
            archive = yaz_decode((romfs / path).read_bytes())
            files = {n: d for n, d, _, _ in rarc(archive)}
            edited = 0
            for key, original in files.items():
                if key.endswith('.bti') and 'gameover_' in key:
                    ending = key[:-4].rsplit('_', 1)[-1]
                    title = WARNINGS[ending][0]
                    size = struct.unpack_from('<HH', original, 2)
                    files[key] = texture(warning_image(size, title, '_nuki_' in key, glass), original)
                    edited += 1
            assert edited == (6 if name == 'win_lose_reason' else 2)
            yield path, repack(archive, files)
