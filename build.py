"""Build the Pikmin 2 Switch localization from translation/mesRes_engUS.txt."""

import json
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

if not __debug__:
    raise SystemExit('Do not run with python -O: build validation relies on assert')

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'scripts' / name) for name in ('tools', 'graphics')]

from audit_translation import readable, tokens
from build_font import build as build_font
from build_mod import make_bmg, replace_archive, yaz_encode
from build_textures import build as build_graphics
from inspect_assets import ROMFS, messages, rarc, sections, yaz_decode

MOD_NAME = 'Pikmin 2 RUS Mod'
PREFIX = MOD_NAME + '/romfs/'
ZIP = ROOT / f'release/{MOD_NAME}.zip'
TXT = ROOT / 'translation/mesRes_engUS.txt'


def dump_messages(bmg, encoding):
    endian, blocks = sections(bmg)
    header = {
        'Attribute Length': struct.unpack_from(endian + 'H', blocks[b'INF1'], 10)[0],
        'Unknown MID1 Value': blocks[b'MID1'][10:12].hex(),
    }
    return [header] + [
        {'ID': f'{mid >> 16}, {mid & 0xffff}', 'index': hex(index),
         'attributes': attrs.hex(), 'text': readable(raw, encoding).split('\n')}
        for index, (mid, raw, attrs) in enumerate(messages(bmg))
    ]


def original_archive(lang):
    return yaz_decode((ROMFS / f'pikmin2/message/mesRes_{lang}.szs').read_bytes())


def archive_files(archive):
    return {name: data for name, data, _, _ in rarc(archive)}


def load_translation():
    rows = json.loads(TXT.read_text(encoding='utf-8-sig'))
    original = archive_files(original_archive('engUS'))['pikmin2.bmg']
    expected = dump_messages(original, 'cp1252')
    if len(rows) != len(expected) or rows[0] != expected[0]:
        raise ValueError('Translation header or message count differs from the original')
    texts = []
    for row, source in zip(rows[1:], expected[1:]):
        for key in ('ID', 'index', 'attributes'):
            if row[key] != source[key]:
                raise ValueError(f'Translation {key} mismatch at index {source["index"]}')
        if not isinstance(row['text'], list) or not all(isinstance(line, str) for line in row['text']):
            raise ValueError(f'Expected a list of text lines at index {source["index"]}')
        texts.append('\n'.join(row['text']))
    return texts


def controls(raw):
    return [value for kind, value in tokens(raw) if kind == 'control']


def verify_messages(original, translated, texts, lang):
    source, result = messages(original), messages(translated)
    if len(source) != len(result) or len(result) != len(texts):
        raise ValueError(f'{lang}: message count changed')
    for index, ((mid, raw, attrs), (new_mid, new_raw, new_attrs), text) in enumerate(zip(source, result, texts)):
        if ((mid, attrs, controls(raw)) != (new_mid, new_attrs, controls(new_raw))
                or bool(raw) != bool(new_raw) or readable(new_raw, 'cp1251') != text):
            raise ValueError(f'{lang}: ID, attributes, control codes or text mismatch at index {index:#x}')


def main():
    texts = load_translation()
    entries = {}
    for lang in ('engUS', 'engEU'):
        arc = original_archive(lang)
        files = archive_files(arc)
        original = files['pikmin2.bmg']
        translated = make_bmg(original, texts)
        verify_messages(original, translated, texts, lang)
        rebuilt = replace_archive(arc, {'pikmin2.bmg': translated})
        if archive_files(rebuilt) != {**files, 'pikmin2.bmg': translated}:
            raise ValueError(f'{lang}: unexpected RARC changes')
        packed = yaz_encode(rebuilt)
        entries[f'pikmin2/message/mesRes_{lang}.szs'] = packed

    font = build_font()
    entries['pikmin2/message/font_foreign.szs'] = font['szs']
    for name, (hix, har) in font['meta'].items():
        entries[f'data/texture_replace/{name}.hix'] = hix
        entries[f'data/texture_replace/{name}.har'] = har
    entries.update(build_graphics())

    ZIP.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as folder:
        temporary = Path(folder)
        package = temporary / ZIP.name
        with ZipFile(package, 'w', ZIP_DEFLATED, compresslevel=9) as output:
            for name, data in entries.items():
                output.writestr(PREFIX + name, data)
            output.write(ROOT / 'scripts/README_RU.md', 'README_RU.md')
        with ZipFile(package) as output:
            if output.testzip() is not None:
                raise RuntimeError('Generated ZIP failed its CRC check')
        package.replace(ZIP)
    print(ZIP)


if __name__ == '__main__':
    main()
