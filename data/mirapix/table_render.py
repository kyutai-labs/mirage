"""Styled numeric tables, drawn the way a scoreboard or a standings page shows them.

A table run is the frames of one table whose values change. Every frame of a run is drawn with one
layout, fitted once against the widest values the run reaches: fitting each frame would make the
font size follow the magnitude of the values on show, which is the quantity the question is about.
"""

import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

CANVAS = 448
# Smallest ink height, in pixels at the input resolution of the model, that still reads as text.
MIN_GLYPH_PX = 16

# The DejaVu fonts that ship with matplotlib, so a table looks the same on every machine.
_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT_PATHS = tuple(
    str(_FONT_DIR / f"{name}.ttf")
    for name in (
        "DejaVuSans",
        "DejaVuSans-Bold",
        "DejaVuSerif",
        "DejaVuSerif-Bold",
        "DejaVuSansMono",
        "DejaVuSansMono-Bold",
        "DejaVuSans-Oblique",
        "DejaVuSerif-Italic",
    )
)


@dataclass(frozen=True)
class Column:
    """A displayed table column."""

    name: str
    numeric: bool
    align: str


@dataclass(frozen=True)
class Table:
    """The content of one table."""

    title: str | None
    columns: tuple[Column, ...]
    row_labels: tuple[str, ...]
    values: tuple[tuple[int | str, ...], ...]


@dataclass(frozen=True)
class Palette:
    """Colours used to draw a table."""

    name: str
    background: tuple[int, int, int]
    text: tuple[int, int, int]
    header_text: tuple[int, int, int]
    header_fill: tuple[int, int, int]
    stripe: tuple[int, int, int]
    rule: tuple[int, int, int]
    highlight: tuple[int, int, int]


@dataclass(frozen=True)
class TableStyle:
    """A sampled set of table rendering choices."""

    font_path: str
    font_size: int
    palette: Palette
    borders: str
    striping: bool
    header: str
    title_case: str
    pad_x: int
    pad_y: int
    highlight: tuple[int, int] | None


PALETTES = (
    Palette(
        "paper",
        (250, 250, 247),
        (20, 20, 20),
        (0, 0, 0),
        (220, 224, 226),
        (238, 239, 236),
        (65, 65, 65),
        (255, 224, 128),
    ),
    Palette(
        "newsprint",
        (244, 235, 211),
        (38, 30, 21),
        (25, 19, 13),
        (205, 190, 154),
        (231, 218, 185),
        (77, 62, 42),
        (244, 190, 92),
    ),
    Palette(
        "stadium",
        (16, 55, 39),
        (244, 248, 235),
        (255, 255, 255),
        (32, 91, 61),
        (25, 72, 51),
        (152, 190, 158),
        (128, 82, 28),
    ),
    Palette(
        "terminal",
        (13, 14, 13),
        (255, 190, 51),
        (255, 214, 102),
        (52, 42, 16),
        (29, 29, 25),
        (151, 113, 30),
        (70, 59, 24),
    ),
    Palette(
        "broadcast",
        (12, 30, 62),
        (244, 247, 255),
        (255, 255, 255),
        (30, 75, 132),
        (21, 48, 88),
        (123, 159, 205),
        (128, 61, 46),
    ),
    Palette(
        "pale-blue",
        (227, 240, 248),
        (16, 35, 50),
        (5, 24, 40),
        (171, 207, 229),
        (207, 227, 239),
        (65, 105, 130),
        (255, 203, 105),
    ),
)


def _glyph_height(font_path: str, font_size: float) -> int:
    # Pillow types both the requested size and the returned bbox as float, and `FreeTypeFont.size`
    # comes back as one. Coerced here rather than at each of the four call sites.
    font = ImageFont.truetype(font_path, font_size)
    bbox = font.getbbox("0123456789")
    return int(bbox[3] - bbox[1])


def sample_style(rng: random.Random, table: Table, *, height: int = CANVAS) -> TableStyle:
    """Sample independent visual axes for a table.

    :param rng: the random source used for every style choice.
    :param table: table whose rows the style must accommodate.
    :param height: the band the table will be drawn into; the row count has to suit it.
    """
    n_rows = len(table.values)
    n_columns = len(table.columns)
    if not 2 <= n_rows <= 7:
        raise ValueError(f"supported data row count is 2..7, got {n_rows}")
    font_path = rng.choice(FONT_PATHS)
    pad_x = rng.choice((6, 8, 10, 12))
    pad_y = rng.choice((8, 10, 12, 14))
    # Glyph size comes from the room each row gets, so a table drawn into a shorter band keeps its
    # legibility by carrying fewer rows rather than by shrinking its text: half the height with three
    # rows instead of seven leaves each row the space it had.
    row_height = (height - 2 * pad_y) // (n_rows + 2)
    font_size = row_height
    # Digit-only fitting misses descenders in row labels and allowed ink to cross row boundaries.
    while font_size > 0 and _row_ink_height(font_path, font_size, table) > row_height:
        font_size -= 1
    glyph_height = _glyph_height(font_path, font_size)
    if glyph_height < MIN_GLYPH_PX:
        raise ValueError(
            f"{n_rows} rows leave {row_height}px per row; maximum digit height is "
            f"{glyph_height}px, below {MIN_GLYPH_PX}px"
        )
    cells = [(row, column) for row in range(n_rows) for column in range(n_columns)]
    highlight = rng.choice([None, *cells])
    return TableStyle(
        font_path=font_path,
        font_size=font_size,
        palette=rng.choice(PALETTES),
        borders=rng.choice(("none", "grid", "rules", "box")),
        striping=rng.choice((False, True)),
        header=rng.choice(("bold", "filled", "underlined", "plain")),
        title_case=rng.choice(("upper", "title")),
        pad_x=pad_x,
        pad_y=pad_y,
        highlight=highlight,
    )


def _bold_path(font_path: str) -> str:
    path = Path(font_path)
    if "Bold" in path.stem:
        return font_path
    stem = path.stem.replace("-Oblique", "").replace("-Italic", "")
    candidate = path.with_name(f"{stem}-Bold{path.suffix}")
    return str(candidate) if candidate.is_file() else font_path


def _text_width(font: ImageFont.FreeTypeFont, text: str) -> int:
    bbox = font.getbbox(text)
    return int(bbox[2] - bbox[0])


def fit_font(
    table: Table, style: TableStyle, size: int
) -> tuple[ImageFont.FreeTypeFont, list[int]]:
    font_size = style.font_size
    font = ImageFont.truetype(style.font_path, font_size)
    widths: list[int] = []
    strings = [["", *table.row_labels]]
    strings.extend(
        [column.name, *(str(row[index]) for row in table.values)]
        for index, column in enumerate(table.columns)
    )
    while font_size > 0:
        font = ImageFont.truetype(style.font_path, font_size)
        widths = [
            max(_text_width(font, text) for text in group) + 2 * style.pad_x for group in strings
        ]
        title = table.title or ""
        if (
            sum(widths) <= size - 2 * style.pad_x
            and _text_width(font, title) <= size - 4 * style.pad_x
        ):
            break
        font_size -= 1
    glyph_height = _glyph_height(style.font_path, font_size)
    if glyph_height < MIN_GLYPH_PX:
        raise ValueError(
            f"table needs font size {font_size} with {glyph_height}px digits to fit {size}px width; "
            f"minimum is {MIN_GLYPH_PX}px"
        )
    return font, widths


def _draw_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    align: str,
) -> None:
    left, top, right, bottom = xy
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    if align == "right":
        x = right - width
    elif align == "center":
        x = left + (right - left - width) // 2
    else:
        x = left
    y = top + (bottom - top - height) // 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=fill)


def _render_table_fitted(
    table: Table,
    style: TableStyle,
    size: int,
    font: ImageFont.FreeTypeFont,
    minimum_widths: list[int],
    height: int | None = None,
) -> Image.Image:
    glyph_bbox = font.getbbox("0123456789")
    assert glyph_bbox[3] - glyph_bbox[1] >= MIN_GLYPH_PX
    header_font = ImageFont.truetype(_bold_path(style.font_path), font.size)
    palette = style.palette
    height = size if height is None else height
    image = Image.new("RGB", (size, height), palette.background)
    draw = ImageDraw.Draw(image)
    row_count = len(table.values) + 1 + (table.title is not None)
    top = style.pad_y
    bottom = height - style.pad_y
    row_height = (bottom - top) / row_count
    usable_width = size - 2 * style.pad_x
    spare = usable_width - sum(minimum_widths)
    widths = [width + int(spare * width / sum(minimum_widths)) for width in minimum_widths]
    widths[-1] += int(usable_width - sum(widths))
    xs = [style.pad_x]
    for width in widths:
        xs.append(xs[-1] + width)
    row_offset = 0
    if table.title is not None:
        title = table.title.upper() if style.title_case == "upper" else table.title.title()
        rect = (xs[0], int(top), xs[-1], int(top + row_height))
        _draw_text(draw, rect, title, header_font, palette.header_text, "center")
        row_offset = 1
    header_top = int(top + row_offset * row_height)
    header_bottom = int(top + (row_offset + 1) * row_height)
    if style.header == "filled":
        draw.rectangle((xs[0], header_top, xs[-1], header_bottom), fill=palette.header_fill)
    labels = ("", *(column.name for column in table.columns))
    for column_index, label in enumerate(labels):
        rect = (
            xs[column_index] + style.pad_x,
            header_top,
            xs[column_index + 1] - style.pad_x,
            header_bottom,
        )
        _draw_text(
            draw,
            rect,
            label,
            header_font if style.header == "bold" else font,
            palette.header_text,
            "center",
        )
    if style.header == "underlined":
        draw.line((xs[0], header_bottom, xs[-1], header_bottom), fill=palette.rule, width=2)
    data_top = header_bottom
    for row_index, (row_label, values) in enumerate(
        zip(table.row_labels, table.values, strict=True)
    ):
        y0 = int(data_top + row_index * row_height)
        y1 = int(data_top + (row_index + 1) * row_height)
        if style.striping and row_index % 2 == 1:
            draw.rectangle((xs[0], y0, xs[-1], y1), fill=palette.stripe)
        for column_index in range(len(table.columns)):
            if style.highlight == (row_index, column_index):
                draw.rectangle(
                    (xs[column_index + 1], y0, xs[column_index + 2], y1), fill=palette.highlight
                )
        _draw_text(
            draw,
            (xs[0] + style.pad_x, y0, xs[1] - style.pad_x, y1),
            row_label,
            font,
            palette.text,
            "left",
        )
        for column_index, (column, value) in enumerate(zip(table.columns, values, strict=True)):
            rect = (xs[column_index + 1] + style.pad_x, y0, xs[column_index + 2] - style.pad_x, y1)
            _draw_text(draw, rect, str(value), font, palette.text, column.align)
    table_bottom = int(data_top + len(table.values) * row_height)
    if style.borders == "grid":
        row_lines = [int(top + index * row_height) for index in range(row_count + 1)]
        for x in xs:
            draw.line((x, top, x, table_bottom), fill=palette.rule)
        for y in row_lines:
            draw.line((xs[0], y, xs[-1], y), fill=palette.rule)
    elif style.borders == "rules":
        for index in range(1, row_count):
            y = int(top + index * row_height)
            draw.line((xs[0], y, xs[-1], y), fill=palette.rule)
    elif style.borders == "box":
        draw.rectangle((xs[0], int(top), xs[-1], table_bottom), outline=palette.rule, width=2)
    return image


@dataclass(frozen=True)
class Domain:
    """Numeric table-generation parameters for one subject area."""

    name: str
    title: str
    columns: tuple[tuple[str, str, int, int, tuple[int, ...]], ...]
    row_labels: tuple[str, ...]


DOMAINS: tuple[Domain, ...] = (
    Domain(
        "football league table",
        "LEAGUE TABLE",
        (
            ("Played", "right", 8, 22, (1,)),
            ("Won", "right", 1, 12, (1,)),
            ("Points", "right", 8, 38, (1, 3)),
        ),
        ("Rangers", "Athletic", "United", "City", "Albion", "County", "Rovers"),
    ),
    Domain(
        "live scoreboard",
        "LIVE SCORES",
        (
            ("Home", "right", 20, 95, (1, 2, 3)),
            ("Away", "right", 20, 95, (1, 2, 3)),
            ("Period", "right", 1, 3, (1,)),
        ),
        ("Falcons", "Tigers", "Bears", "Hawks", "Comets", "Wolves", "Otters"),
    ),
    Domain(
        "leaderboard",
        "LEADERBOARD",
        (
            ("Round", "right", 1, 4, (1,)),
            ("Today", "right", -8, 3, (-1, 1, 1, 2)),
            ("Total", "right", -18, 2, (-2, -1, 1, 1, 2)),
        ),
        ("Aster", "Birch", "Cedar", "Dune", "Elm", "Flint", "Grove"),
    ),
    Domain(
        "race standings",
        "RACE STANDINGS",
        (
            ("Laps", "right", 8, 45, (1,)),
            ("Points", "right", 10, 80, (1, 2, 3, 5)),
            ("Stops", "right", 0, 3, (1,)),
        ),
        ("Arrow", "Beacon", "Cinder", "Drift", "Ember", "Fjord", "Glint"),
    ),
    Domain(
        "departure board",
        "DEPARTURES",
        (
            ("Delay", "right", 0, 12, (-2, -1, 1, 2, 2, 3)),
            ("Platform", "center", 1, 12, (-1, 1, 1)),
            ("Updates", "right", 0, 5, (1,)),
        ),
        ("Bayview", "Hillford", "Lakeside", "Northgate", "Oakfield", "Redwick", "Westmere"),
    ),
    Domain(
        "election tally",
        "ELECT TALLY",
        (
            ("Votes", "right", 5000, 42000, (50, 100, 250, 500)),
            ("Pct", "right", 5, 60, (1, 2, 3)),
            ("Rpt", "right", 2, 40, (1, 2)),
        ),
        ("Harbor", "Juniper", "Keystone", "Lantern", "Meadow", "Pioneer", "Summit"),
    ),
    Domain(
        "stock ticker",
        "MARKET WATCH",
        (
            ("Price", "right", 20, 180, (-3, -2, -1, 1, 1, 2, 2, 3)),
            ("Volume", "right", 10, 900, (5, 10, 25, 50)),
            ("Trades", "right", 5, 250, (1, 2, 5, 10)),
        ),
        ("ORBX", "NOVA", "KSTL", "APEX", "VOLT", "MESA", "RUNE"),
    ),
)


def max_step(domain: Domain, column_name: str) -> int:
    """Largest single-frame move a column can make, as declared by the domain.

    :param domain: the domain whose column step sizes are consulted.
    :param column_name: name of the column.
    """
    return max(
        (max(abs(step) for step in spec[4]) for spec in domain.columns if spec[0] == column_name),
        default=1,
    )


def _row_ink_height(font_path: str, font_size: float, table: Table) -> int:
    """Tallest ink of any string the table draws in a data row, descenders included.

    :param font_path: font the run is drawn in.
    :param font_size: candidate size.
    :param table: the table whose row labels and cells are measured.
    """
    font = ImageFont.truetype(font_path, font_size)
    strings = [*table.row_labels, *(str(value) for row in table.values for value in row)]
    return max(int(font.getbbox(text)[3] - font.getbbox(text)[1]) for text in strings)


@dataclass(frozen=True)
class RunLayout:
    """Geometry shared by every frame of one table run.

    Fitting per frame instead would make the layout a function of the values on show: a cell that
    gains a digit shrinks the font for that frame alone, so font size would track value magnitude --
    which is exactly the quantity the question is about. Fit once against the widest values the run
    will ever hold, and every frame is drawn identically.
    """

    font: ImageFont.FreeTypeFont
    widths: list[int]


def plan_run_layout(fit_table: Table, style: TableStyle, size: int) -> RunLayout:
    """Fit one layout for a whole run, against a table holding its widest values.

    :param fit_table: a table whose every cell is the widest value that column reaches in the run.
    :param style: the run's visual style.
    :param size: frame width in pixels.
    """
    font, widths = fit_font(fit_table, style, size)
    return RunLayout(font, widths)


def render_run_frame(
    table: Table, style: TableStyle, layout: RunLayout, *, height: int = CANVAS
) -> Image.Image:
    """Draw one frame of a run using the run's fixed layout.

    :param table: this frame's values.
    :param style: the run's style, with this frame's highlight applied.
    :param layout: geometry shared by every frame of the run.
    :param height: the band to draw into; the full canvas unless the table shares the frame.
    """
    return _render_table_fitted(table, style, CANVAS, layout.font, layout.widths, height)
