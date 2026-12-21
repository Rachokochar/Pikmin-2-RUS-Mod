"""Build Russian bubble-text screens and HD texture packs for Pikmin 2."""

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from scripts.graphics import font_renderer as hd
from scripts.graphics.build_screens import (
	WARNINGS,
	cave_width,
	extra_screens,
	screens,
	warning_image,
	warning_screens,
)
from scripts.tools.inspect_assets import ROMFS


def text_mask(text, size, fill_width, fill_height):
	width, height = size
	font = ImageFont.truetype(r'C:\Windows\Fonts\comicbd.ttf', height * 2)
	bounds = font.getbbox(text)
	mask = Image.new('L', (bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 8))
	ImageDraw.Draw(mask).text((4 - bounds[0], 4 - bounds[1]), text, font=font,
		fill=255)
	mask = mask.crop(mask.getbbox())
	mask.thumbnail((width - 6, height - 6), Image.Resampling.LANCZOS)
	if fill_width or fill_height:
		mask = mask.resize((width - 6 if fill_width else mask.width,
			height - 6 if fill_height else mask.height), Image.Resampling.LANCZOS)
	coverage = Image.new('L', size)
	coverage.paste(mask, ((width - mask.width) // 2, (height - mask.height) // 2))
	return coverage


def glass(text, size, fill_width=False, bold_glass=False, *, fill_height=False):
	coverage = text_mask(text, size, fill_width, fill_height)
	inner = coverage.filter(ImageFilter.MinFilter(5)).filter(
		ImageFilter.GaussianBlur(2),
	)
	shifted = Image.new('L', size)
	shifted.paste(inner, (2, 2))
	base = np.asarray(coverage, dtype=float) / 255
	rim = np.clip(base - np.asarray(shifted, dtype=float) / 255, 0, 1)
	glow = coverage.filter(ImageFilter.MaxFilter(5)).filter(
		ImageFilter.GaussianBlur(1))
	opacity, brightness = (.88, 185) if bold_glass else (.54, 100)
	alpha = np.maximum(base * (opacity + (1 - opacity) * rim), np.asarray(glow) / 255 * .65)
	light = (brightness + (255 - brightness) * rim) * np.clip(base * 2, 0, 1)
	return Image.fromarray(np.uint8(np.stack((light, alpha * 255), axis=2))).convert(
		'LA',
	)


def bubble(original, text, cutoff, reflection_end, bold_glass=False, *, menu_label=False):
	width = original.width
	result = original.convert('RGBA')
	# Keep the original bubble below the reflection; reconstruct just its shoulder.
	shoulder = result.crop((0, reflection_end, width, reflection_end + 1))
	result.paste(0, (0, 0, width, cutoff))
	for y in range(cutoff, reflection_end):
		opacity = (y - cutoff) / (reflection_end - cutoff)
		strip = shoulder.copy()
		strip.putalpha(
			strip.getchannel('A').point(lambda a, opacity=opacity: round(a * opacity)),
		)
		result.paste(strip, (0, y))
	label_width = round(width * (.92 if bold_glass else .86))
	if menu_label:
		label = glass(text, (label_width, cutoff), fill_width=True, fill_height=True).convert('RGBA')
	else:
		label = glass(text, (label_width, cutoff), bold_glass=bold_glass).convert('RGBA')
	left = (width - label.width) // 2
	result.alpha_composite(label, (left, 0))
	reflection = ImageOps.flip(label).resize((label.width, reflection_end - cutoff))
	a = np.array(reflection.getchannel('A'))
	fade = np.linspace(.22, 0, reflection.height)[:, None]
	reflection.putalpha(Image.fromarray(np.uint8(a * fade)))
	result.alpha_composite(reflection, (left, cutoff))
	return result.convert(original.mode)


# HD indices in the order of cave_glyphs donors, CP1251 А through я.
CAVE_HD = (
	189, 81, 292, 228, 309, 201, 318, 282, 297, 160, 148, 11, 153, 138, 58, 98,
	50, 62, 156, 88, 154, 240, 77, 111, 271, 36, 196, 18, 105, 84, 21, 61,
	257, 5, 262, 284, None, 144, 72, 274, 314, 152, 222, 175, 83, 304, 330, 184,
	181, 269, 164, 218, 259, 149, 312, 117, 35, 86, 90, 263, 249, 71, 260, 55,
)


def cave_glass(char, size):
	mask = text_mask(char, size, False, False)
	# Match the cave numerals: white rim, clear center, no gray fill.
	inner = mask.filter(ImageFilter.MinFilter(7)).filter(ImageFilter.GaussianBlur(4))
	alpha = np.asarray(mask) * (1 - .82 * np.asarray(inner) / 255)
	return Image.merge('LA', (Image.new('L', size, 255), Image.fromarray(np.uint8(alpha))))


def cave_textures(common, other):
	assert len(set(CAVE_HD)) == len(CAVE_HD) == 64
	# Preserve PNG dimensions and keep each pack within its original glyph budget.
	levels = [round(i / 17) * 17 for i in range(256)] * 2
	for pack, slots in ((common, list(enumerate(CAVE_HD)) + list(enumerate((38, 112, 167, 213), 44))),
	                    (other, [(36, 314)])):
		budget = sum(len(pack[i][2]) for _, i in slots if i is not None)
		for offset, index in slots:
			if index is None:
				continue
			char = chr(ord('А') + offset)
			image = Image.open(io.BytesIO(pack[index][2]))
			assert image.mode == 'LA' and 160 <= image.height <= 165
			glyph = cave_glass(char, (cave_width(char) * 4, 160))
			encoded = io.BytesIO()
			glyph.resize(image.size, Image.Resampling.LANCZOS).point(levels).save(encoded, 'PNG', optimize=True)
			pack[index][2] = encoded.getvalue()
		assert sum(len(pack[i][2]) for _, i in slots if i is not None) <= budget


def build_textures():
	original = hd.read_pack('CommonTexture')
	modified = [entry.copy() for entry in original]
	for index, text, top, end in [
		(96, 'День', 109, 157),
		(319, 'День', 109, 157),
		(241, 'Новое', 110, 169),
		(159, 'Этаж', 55, 89),
		(209, 'Долина покоя', 0, 0),
		(60, 'Долина покоя', 0, 0),
	]:
		image = Image.open(io.BytesIO(original[index][2]))
		if top:
			replacement = bubble(image, text, top, end, bold_glass=index == 241)
		else:
			label = glass(text, (image.width, round(image.height * .76)))
			replacement = Image.new('LA', image.size)
			replacement.paste(label, (0, (image.height - label.height) // 2))
			if index == 60:
				replacement = Image.merge(
					'LA',
					(
						Image.new('L', image.size),
						ImageOps.invert(replacement.getchannel('A')),
					),
				)
		assert replacement.size == image.size and replacement.mode == image.mode
		encoded = io.BytesIO()
		replacement.save(encoded, format='PNG')
		modified[index][2] = encoded.getvalue()

	other = hd.read_pack('NotClassificated')
	cave_textures(modified, other)
	for title, pack, visible, mask in WARNINGS.values():
		entries = modified if pack == 'CommonTexture' else other
		for index in (visible, mask):
			original_image = Image.open(io.BytesIO(entries[index][2]))
			image = warning_image(original_image.size, title, index == mask, glass)
			buffer = io.BytesIO()
			image.save(buffer, 'PNG')
			entries[index][2] = buffer.getvalue()

	return {
		name: hd.write_pack(entries)
		for name, entries in (('CommonTexture', modified), ('NotClassificated', other))
	}


def build_screens():
	result = {}
	result.update(screens(ROMFS, glass, bubble))
	result.update(extra_screens(ROMFS, glass, cave_glass))
	result.update(warning_screens(ROMFS, glass))
	return result


def build():
	entries = {}
	for name, (hix, har) in build_textures().items():
		entries[f'data/texture_replace/{name}.hix'] = hix
		entries[f'data/texture_replace/{name}.har'] = har
	entries.update(build_screens())
	return entries
