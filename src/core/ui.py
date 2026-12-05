"""
Thành phần giao diện terminal dùng chung (rich) cho menu.py, menu_bien_tap.py, menu_nguon_gv.py.

Module chỉ phụ thuộc `rich` và thư viện chuẩn, không import gì khác trong repo,
nên menu nào cũng dùng lại được:

    from src.core import ui

    ui.clear()
    ui.render_menu(
        "PDF → MARKDOWN",
        [ui.Section("Chạy", [ui.Item("1", "Chạy thử"), ui.Item("6", "Chia file", state="BẬT")])],
        status=[("Key", "có"), ("Model", "mặc định")],
    )
    ch = ui.choice()

Các nhóm thành phần:
    Nhận diện    logo(), STAR, APP_NAME
    Dữ liệu      Item, Section, menu_actions()
    Khối menu    render_menu(), hero_panel(), status_grid(), items_grid(), sections_layout()
    Bậc bố cục   Tier, TIERS, choose_tier()  (T0 thoáng → T3 tối thiểu, tự chọn theo chiều cao)
    Màn hình     heading(), checklist(), kv_panel(), notes_panel(), side_by_side(), stack(), divider(), steps()
    Thông báo    say(), ok(), error(), warn(), hint(), command()
    Nhập liệu    ask(), yes(), choice(), choose(), run_action()
    Tương thích  draw_legacy()  (định dạng entries cũ: 'phím|nhãn', SEP, MID, INFO:, CTR:)

Quy ước quan trọng: mọi chuỗi hiển thị đều đi qua rich.text.Text, không qua markup,
nên nhãn có dấu ngoặc vuông như "[SGK]", "[1]", "[y/N]" luôn in nguyên văn.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from itertools import combinations
from typing import Callable, Iterable, Sequence

from rich import box
from rich.console import Console, Group, RenderableType
from rich.padding import Padding
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

# ------------------------------------------------------------------ nhận diện
APP_NAME = "SCRIPTA"
APP_TAGLINE = "From Documents to Knowledge."

THEME = Theme(
    {
        "brand": "bold bright_blue",
        "star": "bold gold1",
        "key": "bold cyan",
        "label": "bold cyan",
        "val": "cyan",
        "on": "bold green",
        "off": "dim",
        "ok": "bold green",
        "err": "bold red",
        "warn": "bold yellow",
        "muted": "dim",
    }
)

console = Console(theme=THEME, highlight=False)

# Ký hiệu có phương án thay thế cho terminal không hỗ trợ UTF-8.
UNICODE = (console.encoding or "").lower().replace("-", "").startswith("utf")
STAR = "✦" if UNICODE else "*"
MARK_OK = "✔" if UNICODE else "OK"
MARK_BAD = "✘" if UNICODE else "x"
DOT = "●" if UNICODE else "o"
ARROW = "→" if UNICODE else "->"
MID_DOT = "·" if UNICODE else "-"
CRUMB = "›" if UNICODE else ">"
# Logo chữ khối SCRIPTA; mỗi dòng tô một màu để tạo gradient dọc.
LOGO_LINES = (
    "███████╗ ██████╗██████╗ ██╗██████╗ ████████╗ █████╗",
    "██╔════╝██╔════╝██╔══██╗██║██╔══██╗╚══██╔══╝██╔══██╗",
    "███████╗██║     ██████╔╝██║██████╔╝   ██║   ███████║",
    "╚════██║██║     ██╔══██╗██║██╔═══╝    ██║   ██╔══██║",
    "███████║╚██████╗██║  ██║██║██║        ██║   ██║  ██║",
    "╚══════╝ ╚═════╝╚═╝  ╚═╝╚═╝╚═╝        ╚═╝   ╚═╝  ╚═╝",
)
_LOGO_STYLES = ("bright_cyan", "cyan", "bright_blue", "blue", "bright_blue", "cyan")
# Logo 3 dòng cho bậc gọn; cùng bảng màu gradient với logo đầy đủ.
LOGO_COMPACT_LINES = (
    "╔═╗╔═╗╦═╗╦╔═╗╔╦╗╔═╗",
    "╚═╗║  ╠╦╝║╠═╝ ║ ╠═╣",
    "╚═╝╚═╝╩╚═╩╩   ╩ ╩ ╩",
)
_LOGO_COMPACT_STYLES = ("bright_cyan", "cyan", "bright_blue")
LOGO_MIN_WIDTH = 60
SIDE_INFO_MIN_WIDTH = 110


def logo(size: str = "full") -> Text:
    """Logo SCRIPTA: 'full' 6 dòng, 'compact' 3 dòng, 'none' một dòng.

    Terminal hẹp hoặc không UTF-8 luôn dùng một dòng thay thế.
    """
    if size == "none" or console.width < LOGO_MIN_WIDTH or not UNICODE:
        return Text.assemble((f"{STAR} ", "star"), (APP_NAME, "brand"))
    lines, styles = (
        (LOGO_COMPACT_LINES, _LOGO_COMPACT_STYLES)
        if size == "compact"
        else (LOGO_LINES, _LOGO_STYLES)
    )
    width = max(len(line) for line in lines)
    text = Text(no_wrap=True)
    for index, (line, style) in enumerate(zip(lines, styles)):
        if index:
            text.append("\n")
        text.append(line.ljust(width), style=style)
    return text


def path_status(message: str):
    """Tạo trạng thái kiểm tra đường dẫn với spinner chuẩn của giao diện."""
    return console.status(Text(message), spinner="arc")


def path_result(path, *, valid: bool, detail: str | None = None) -> None:
    """In kết quả kiểm tra đường dẫn an toàn với mọi ký tự trong tên path."""
    marker = "✔" if valid else "✘"
    line = Text(f"{marker} {path}", style="ok" if valid else "err", no_wrap=True)
    if detail:
        line.append(f"  ({detail})", style="err")
    console.print(line, soft_wrap=True)


# ------------------------------------------------------------------ dữ liệu menu
@dataclass
class Item:
    """Một dòng trong menu. `state` hiện ở bên phải (BẬT/TẮT, giá trị đang chọn...).

    `submenu=True`: mục mở một menu con; thoát bình thường thì về menu chính
    ngay, không cần bấm thêm Enter.
    """

    key: str
    label: str
    state: str | None = None
    note: str | None = None
    action: Callable[[], object] | None = None
    submenu: bool = False


@dataclass
class Section:
    """Một khu vực gồm các Item. `title` có thể để trống."""

    title: str | None
    items: list[Item] = field(default_factory=list)

@dataclass
class StatusBlock:
    """Khối trạng thái ở cuối cột phải: Rule + lưới nhãn/giá trị."""

    title: str
    rows: list[tuple[str, str]] = field(default_factory=list)
    columns: int = 2


def menu_actions(
    sections: Iterable[Section | StatusBlock],
) -> dict[str, Callable[[], object]]:
    """Gom {phím: hàm} từ các Item có `action`, để một nơi duy nhất khai báo cả nhãn lẫn hành vi."""
    return {
        item.key: item.action
        for section in sections
        if isinstance(section, Section)
        for item in section.items
        if item.action is not None
    }


def state_style(value: object) -> str:
    """Màu theo ý nghĩa của giá trị trạng thái; chuỗi khác trả về '' (không tô)."""
    v = str(value).strip()
    if v in ("BẬT", "có"):
        return "on"
    if v == "TẮT":
        return "off"
    if v == "chưa" or v.startswith("(chưa"):
        return "warn"
    return ""


# ------------------------------------------------------------------ màn hình
def clear() -> None:
    if console.is_terminal:
        console.clear()


# ------------------------------------------------------------------ bậc thoáng/gọn
@dataclass(frozen=True)
class Tier:
    """Một bậc bố cục menu: càng thoáng càng nhiều khoảng trống.

    `padding`: (trên, phải, dưới, trái) của Panel ngoài.
    `spacer_hero`: dòng trống giữa logo và tagline; `spacer_menu`: trước phần menu;
    `spacer_sections`: giữa các khu vực xếp dọc; `spacer_footer`: trước Rule chân khung.
    `divider_padding`: khoảng cách hai bên vạch dọc giữa hai cột.
    `logo_size`: "full" | "compact" | "none".
    """

    name: str
    padding: tuple[int, int, int, int]
    spacer_hero: bool
    spacer_menu: bool
    spacer_sections: bool
    spacer_footer: bool
    divider_padding: int
    logo_size: str


TIERS = (
    Tier("T0", (2, 2, 1, 2), True, True, True, True, 2, "full"),
    Tier("T1", (1, 2, 0, 2), False, True, False, False, 1, "full"),
    Tier("T2", (0, 1, 0, 1), False, False, False, False, 1, "compact"),
    Tier("T3", (0, 1, 0, 1), False, False, False, False, 1, "none"),
)
TIERS_BY_NAME = {tier.name: tier for tier in TIERS}
DEFAULT_TIER = TIERS_BY_NAME["T1"]


def choose_tier(heights: dict[str, int], available: int | None) -> str:
    """Bậc thoáng nhất có (số dòng + 2) vừa `available`; không có chiều cao thì T1.

    `heights` là số dòng đo được của từng bậc, `available` là chiều cao terminal.
    Hai dòng dự phòng dành cho dòng trống và ô nhập lựa chọn in bên dưới khung.
    """
    if not available or available <= 0:
        return DEFAULT_TIER.name
    for tier in TIERS:
        height = heights.get(tier.name)
        if height is not None and height + 2 <= available:
            return tier.name
    return TIERS[-1].name


def _spacer() -> Text:
    """Một dòng trống trong Group."""
    return Text("")


# ------------------------------------------------------------------ khối dựng menu
def status_grid(items: Sequence[tuple[str, str]], columns: int | None = None) -> Table:
    """Lưới 'nhãn: giá trị'. Số cột tự chọn theo độ rộng terminal."""
    if columns is None:
        columns = 3 if console.width >= 120 else 2 if console.width >= 70 else 1
    columns = max(1, min(columns, len(items) or 1))
    grid = Table.grid(expand=True, padding=(0, 2))
    for _ in range(columns):
        grid.add_column(ratio=1)
    for start in range(0, len(items), columns):
        cells = []
        for label, value in items[start : start + columns]:
            cell = Text()
            if label:
                cell.append(f"{label}: ", style="label")
            cell.append(str(value), style=state_style(value))
            cells.append(cell)
        grid.add_row(*cells)
    return grid


def hero_panel(
    title: str,
    *,
    state: str = "Sẵn sàng",
    env: str | None = None,
    side_info: Sequence[tuple[str, str]] | None = None,
    tier: Tier = DEFAULT_TIER,
) -> RenderableType:
    """Hàng đầu menu chính trong khung duy nhất: logo + 3 dòng, ID/tên notebook bên phải."""
    ready = Text.assemble((f"{DOT} ", "on"), (state, "on"))
    if env:
        ready.append(f" {MID_DOT} {env}", style="muted")
    left_parts: list[RenderableType] = []
    if tier.logo_size == "none":
        left_parts.append(
            Text.assemble(
                (f"{STAR} ", "star"),
                (APP_NAME, "brand"),
                (f" {MID_DOT} ", "muted"),
                (APP_TAGLINE, "dim italic"),
            )
        )
    else:
        left_parts.append(logo(tier.logo_size))
        if tier.spacer_hero:
            left_parts.append(_spacer())
        left_parts.append(Text(APP_TAGLINE, style="dim italic"))
    left_parts += [Text(title, style="bold"), ready]
    left: RenderableType = Group(*left_parts)
    info = [
        Text.assemble((f"{label}: ", "muted"), (str(value), "val"))
        for label, value in (side_info or ())
    ]
    if info and console.width >= SIDE_INFO_MIN_WIDTH:
        top = Table.grid(expand=True, padding=(0, 1))
        top.add_column(no_wrap=True, vertical="top")
        top.add_column(ratio=1, justify="right", vertical="top")
        top.add_row(left, Group(*info))
        return top
    return Group(left, *info)


def items_grid(section: Section, key_width: int | None = None) -> Table:
    """Lưới phím + nhãn (+ trạng thái ở bên phải nếu có) của một khu vực.

    `key_width` là độ rộng cột phím dùng chung cho cả menu để các số thẳng hàng.
    """
    has_state = any(item.state is not None for item in section.items)
    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(justify="right", no_wrap=True, style="key", min_width=key_width or 1)
    grid.add_column(ratio=1, overflow="fold")
    if has_state:
        grid.add_column(justify="right", no_wrap=True)
    for item in section.items:
        label = Text(item.label)
        if item.note:
            label.append(f"  {item.note}", style="muted")
        row: list[Text] = [Text(item.key), label]
        if has_state:
            row.append(
                Text(item.state, style=state_style(item.state) or "val")
                if item.state is not None
                else Text("")
            )
        grid.add_row(*row)
    return grid


def _block_height(block: Section | StatusBlock) -> int:
    """Ước lượng số dòng để cân bằng hai cột."""
    if isinstance(block, StatusBlock):
        columns = max(1, block.columns)
        return (len(block.rows) + columns - 1) // columns + 1
    return len(block.items) + 1  # 1 dòng Rule + các Item (dòng trống do `gap` tính riêng)


def _block(block: Section | StatusBlock, key_width: int | None = None) -> RenderableType:
    """Một khu vực: Rule tiêu đề + lưới (Section) hoặc Rule + status_grid (StatusBlock)."""
    if isinstance(block, StatusBlock):
        return Group(
            Rule(Text(block.title, style="bold"), style="blue", align="left"),
            status_grid(block.rows, block.columns),
        )
    parts: list[RenderableType] = []
    if block.title:
        parts.append(Rule(Text(block.title, style="bold"), style="blue", align="left"))
    parts.append(items_grid(block, key_width))
    return Group(*parts)


def _column_count(max_columns: int) -> int:
    width = console.width
    wanted = 2 if width >= 96 else 1
    return max(1, min(wanted, max_columns))


def _split_columns(
    blocks: list[Section | StatusBlock], count: int, gap: int = 0
) -> list[list[Section | StatusBlock]]:
    """Chia các khối thành `count` cột; `gap` là số dòng trống chèn giữa các khối."""
    count = min(count, len(blocks))
    if count <= 1:
        return [list(blocks)]
    heights = [_block_height(block) for block in blocks]
    best: tuple[int, list[list[Section | StatusBlock]]] | None = None
    for cuts in combinations(range(1, len(blocks)), count - 1):
        bounds = (0, *cuts, len(blocks))
        spans = list(zip(bounds, bounds[1:]))
        tallest = max(sum(heights[a:b]) + gap * (b - a - 1) for a, b in spans)
        if best is None or tallest < best[0]:
            best = (tallest, [blocks[a:b] for a, b in spans])
    assert best is not None
    return best[1]


def _key_width(blocks: Sequence[Section | StatusBlock]) -> int:
    """Độ rộng cột phím chung cho cả menu (số dài nhất, ví dụ "20")."""
    return max(
        (len(item.key) for block in blocks if isinstance(block, Section) for item in block.items),
        default=1,
    )


def sections_layout(
    blocks: list[Section | StatusBlock], max_columns: int = 2, tier: Tier = DEFAULT_TIER
) -> RenderableType:
    """Xếp các khu vực thành 1-2 cột; đủ rộng thì có vạch dọc giữa hai cột."""
    columns = _split_columns(
        blocks, _column_count(max_columns), 1 if tier.spacer_sections else 0
    )
    key_width = _key_width(blocks)

    def column_render(column: list[Section | StatusBlock]) -> RenderableType:
        parts: list[RenderableType] = []
        for index, block in enumerate(column):
            if index and tier.spacer_sections:
                parts.append(_spacer())
            parts.append(_block(block, key_width))
        return Group(*parts)

    if len(columns) == 1:
        return column_render(columns[0])
    grid = Table(
        box=box.SQUARE,
        show_edge=False,
        show_header=False,
        show_lines=False,
        padding=(0, tier.divider_padding),
        expand=True,
    )
    for _ in columns:
        grid.add_column(ratio=1)
    grid.add_row(*[column_render(column) for column in columns])
    return grid


def notes_panel(lines: Sequence[str], title: str | None = "Ghi chú") -> Panel:
    return Panel(
        Text("\n".join(lines), style="muted"),
        title=Text(title, style="muted") if title else None,
        title_align="left",
        border_style="dim",
        padding=(0, 1),
    )


def _footer_block(back: str, tier: Tier = DEFAULT_TIER) -> RenderableType:
    """Chân khung: (dòng trống) + Rule không tiêu đề + dòng thoát/quay lại, trong khung."""
    parts: list[RenderableType] = []
    if tier.spacer_footer:
        parts.append(_spacer())
    parts += [
        Rule(style="blue"),
        Text.assemble(
            ("0", "key"),
            (f" {MID_DOT} ", "muted"),
            (f"{back} (hoặc nhấn q)", "bold"),
        ),
    ]
    return Group(*parts)


def _rendered_height(renderable: RenderableType) -> int:
    """Số dòng thực tế `renderable` sẽ in ra ở console hiện tại."""
    return len(console.render_lines(renderable, console.options, pad=False))


def _available_height() -> int | None:
    """Chiều cao terminal; None khi không biết (không phải TTY và không đặt height)."""
    height = getattr(console, "_height", None)
    if height:
        return int(height)
    return console.height if console.is_terminal else None


def _menu_panel(
    tier: Tier,
    *,
    title: str,
    blocks: list[Section | StatusBlock],
    status: Sequence[tuple[str, str]] | None,
    notes: Sequence[str] | None,
    hero: bool,
    env: str | None,
    state: str,
    back: str,
    max_columns: int | None,
    side_info: Sequence[tuple[str, str]] | None,
) -> Panel:
    """Dựng Panel cho một bậc bố cục để đo chiều cao trước khi in."""
    parts: list[RenderableType] = []
    panel_title: RenderableType | None = None
    header: RenderableType | None = None
    if hero:
        header = hero_panel(title, state=state, env=env, side_info=side_info, tier=tier)
    else:
        panel_title = Text.assemble(
            (f"{STAR} ", "star"),
            (APP_NAME, "brand"),
            (f" {CRUMB} ", "muted"),
            (title, "bold"),
        )
        if status:
            header = status_grid(status)
    if header is not None:
        parts.append(header)
    if blocks:
        if header is not None and tier.spacer_menu:
            parts.append(_spacer())
        parts.append(sections_layout(blocks, max_columns or 2, tier))
    if notes:
        if tier.spacer_sections:
            parts.append(_spacer())
        parts += [
            Rule(Text("Ghi chú", style="bold"), style="blue", align="left"),
            Text("\n".join(notes), style="muted"),
        ]
    parts.append(_footer_block(back, tier))
    return Panel(
        Group(*parts),
        title=panel_title,
        title_align="left",
        border_style="bright_blue",
        padding=tier.padding,
    )


def render_menu(
    title: str,
    sections: Sequence[Section | StatusBlock],
    *,
    status: Sequence[tuple[str, str]] | None = None,
    notes: Sequence[str] | None = None,
    hero: bool = False,
    env: str | None = None,
    state: str = "Sẵn sàng",
    back: str = "Quay lại menu chính",
    quit_word: str = "quay lại",
    max_columns: int | None = None,
    side_info: Sequence[tuple[str, str]] | None = None,
) -> str:
    """Vẽ một màn hình trong MỘT khung duy nhất: đầu trang, các khu vực, ghi chú, chân khung.

    hero=True dùng logo + side_info (menu chính); mặc định là tiêu đề gọn cho menu phụ.
    `status` chỉ dùng cho menu phụ; menu chính đặt StatusBlock trong `sections`.
    Tự chọn bậc T0..T3 thoáng nhất vừa chiều cao terminal (không có chiều cao thì T1)
    và trả về tên bậc đã chọn.
    """
    blocks = [s for s in sections if isinstance(s, StatusBlock) or s.items]
    panels = {
        tier.name: _menu_panel(
            tier,
            title=title,
            blocks=blocks,
            status=status,
            notes=notes,
            hero=hero,
            env=env,
            state=state,
            back=back,
            max_columns=max_columns,
            side_info=side_info,
        )
        for tier in TIERS
    }
    chosen = choose_tier(
        {name: _rendered_height(panel) for name, panel in panels.items()},
        _available_height(),
    )
    console.print(panels[chosen])
    return chosen


# ------------------------------------------------------------------ màn hình hành động
def heading(text: str, *, gap: bool = True) -> None:
    """Tiêu đề của một màn hình chức năng (thay cho '== Tên ==')."""
    console.print(
        Rule(
            Text.assemble((f"{STAR} ", "star"), (text, "bold")),
            style="bright_blue",
            align="left",
        )
    )
    if gap:
        console.print()


def kv_panel(
    title: str,
    rows: Sequence[tuple[str, object]],
    *,
    border_style: str = "blue",
) -> Panel:
    """Bảng 'nhãn  giá trị' có khung."""
    grid = Table.grid(expand=True, padding=(0, 2))
    grid.add_column(style="label", no_wrap=True)
    grid.add_column(ratio=1, overflow="fold")
    for label, value in rows:
        grid.add_row(Text(str(label)), Text(str(value), style=state_style(value)))
    return Panel(
        grid,
        title=Text(title, style="bold"),
        title_align="left",
        border_style=border_style,
        padding=(0, 1),
    )


def checklist(
    title: str,
    rows: Sequence[tuple[bool, str, str]],
    *,
    border_style: str = "blue",
) -> Panel:
    """Danh sách kiểm tra ✔/✘. rows: (đạt?, nội dung, gợi ý sửa khi không đạt)."""
    grid = Table.grid(expand=True, padding=(0, 1))
    grid.add_column(no_wrap=True)
    grid.add_column(ratio=1)
    for passed, text, fix in rows:
        line = Text(text)
        if not passed and fix:
            line.append(f"  {ARROW} {fix}", style="warn")
        grid.add_row(
            Text(MARK_OK, style="ok") if passed else Text(MARK_BAD, style="err"),
            line,
        )
    return Panel(
        grid,
        title=Text(title, style="bold"),
        title_align="left",
        border_style=border_style,
        padding=(0, 1),
    )


def stack(*blocks: RenderableType) -> RenderableType:
    """Xếp các khối theo chiều dọc (để đặt chung một ô của side_by_side)."""
    return Group(*blocks)


def side_by_side(*blocks: RenderableType, min_width: int = 96) -> RenderableType:
    """Đặt các khối cạnh nhau khi terminal đủ rộng, ngược lại xếp dọc."""
    if len(blocks) < 2 or console.width < min_width:
        return Group(*blocks)
    grid = Table.grid(expand=True, padding=(0, 1))
    for _ in blocks:
        grid.add_column(ratio=1)
    grid.add_row(*blocks)
    return grid


def divider(text: str = "", style: str = "muted") -> None:
    """Đường kẻ ngang có chữ ở giữa, dùng đánh dấu đầu/cuối khối văn bản cần sao chép."""
    console.print(Rule(Text(text, style="bold"), style=style))


def steps(items: Sequence[str], start: int = 1) -> None:
    """Danh sách bước đánh số, thụt lề 2 ký tự."""
    grid = Table.grid(padding=(0, 1))
    grid.add_column(justify="right", no_wrap=True, style="key")
    grid.add_column()
    for number, step in enumerate(items, start):
        grid.add_row(Text(f"{number}."), Text(step))
    console.print(Padding(grid, (0, 0, 0, 2)))


# ------------------------------------------------------------------ thông báo
def say(text: str = "", style: str = "", indent: int = 2) -> None:
    console.print(Text(" " * indent + text, style=style))


def hint(text: str, indent: int = 2) -> None:
    say(text, "muted", indent)


def _message(mark: str, mark_style: str, title: str, detail: str, lead: bool) -> None:
    if lead:
        console.print()
    line = Text("  ")
    line.append(f"{mark} " if mark else "", style=mark_style)
    line.append(title, style=mark_style)
    if detail:
        line.append(f" {detail}")
    console.print(line)


def error(title: str, detail: str = "", *, lead: bool = False) -> None:
    """Dòng lỗi: phần `title` in đỏ, `detail` (hướng dẫn xử lý) in thường."""
    _message("[LỖI]", "err", title, detail, lead)


def warn(title: str, detail: str = "", *, lead: bool = False) -> None:
    _message("[CẢNH BÁO]", "warn", title, detail, lead)


def ok(title: str, detail: str = "", *, lead: bool = False) -> None:
    _message(MARK_OK, "ok", title, detail, lead)


def command(cmd: str) -> None:
    """Dòng 'Lệnh: ...' mờ, kẹp giữa hai dòng trống."""
    console.print()
    console.print(Text(f"Lệnh: {cmd}", style="muted"))
    console.print()


# ------------------------------------------------------------------ nhập liệu
def _clean(value: str) -> str:
    value = "".join(
        character
        for character in value
        if not (
            0xD800 <= ord(character) <= 0xDFFF
            and not 0xDC80 <= ord(character) <= 0xDCFF
        )
    )
    value = value.encode("utf-8", "surrogateescape").decode("utf-8", "ignore")
    return unicodedata.normalize("NFC", value)


def ask(prompt: str = "") -> str:
    """Hỏi một dòng. Ctrl+C / Ctrl+D trả về chuỗi rỗng thay vì ném lỗi.

    `prompt` được truyền thẳng cho input() để readline biết độ dài prompt:
    Backspace/xoá dòng chỉ xoá phần đã gõ, không xoá nhầm prompt.
    """
    try:
        return _clean(input(prompt)).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return ""


def yes(prompt: str, default: bool = False) -> bool:
    """Câu hỏi có/không. Enter = `default`."""
    answer = ask(f"  {prompt} [{'Y/n' if default else 'y/N'}] ").lower()
    if not answer:
        return default
    return answer in {"y", "yes", "c", "co"}


def choice(hint_text: str = "") -> str:
    """Ô nhập lựa chọn ở cuối mỗi menu; trả về chữ thường."""
    suffix = f" [{hint_text}]" if hint_text else ""
    return ask(f"  Nhập lựa chọn của bạn{suffix} : ").lower()


def choose(title: str, options: dict[str, tuple[str, object]]) -> object | None:
    """Hộp chọn nhanh. options: {'1': ('nhãn', giá_trị)}. Trả về giá trị hoặc None nếu bỏ qua."""
    grid = Table.grid(padding=(0, 1))
    grid.add_column(justify="right", no_wrap=True, style="key")
    grid.add_column()
    for key, (label, _) in options.items():
        grid.add_row(Text(key), Text(label))
    console.print()
    console.print(
        Panel(
            grid,
            title=Text(title, style="bold"),
            title_align="left",
            border_style="bright_blue",
            padding=(0, 1),
            expand=False,
        )
    )
    picked = ask("  Chọn: ")
    return options[picked][1] if picked in options else None


def run_action(
    action: Callable[[], object],
    after: Callable[[], object] | None = None,
    *,
    pause_on_success: bool = True,
) -> None:
    """Chạy một chức năng: lỗi bất ngờ được báo gọn, `after` thường là chờ Enter.

    `pause_on_success=False` dành cho mục mở menu con: thoát bình thường (None/0)
    thì về menu chính ngay, chỉ dừng lại khi có lỗi.
    """
    try:
        result = action()
    except KeyboardInterrupt:
        if after is not None:
            after()
        raise
    except Exception as exc:  # noqa: BLE001
        error(f"Chức năng gặp lỗi: {type(exc).__name__}: {exc}", lead=True)
        if after is not None:
            after()
        return
    if after is not None and (pause_on_success or result not in (None, 0)):
        after()


# ------------------------------------------------------------------ tương thích cũ
def draw_legacy(title: str, entries: Sequence[str]) -> None:
    """Vẽ theo định dạng entries cũ của draw_menu: 'phím|nhãn', 'SEP', 'MID', 'INFO:', 'CTR:'.

    Giữ lại để mã bên ngoài còn gọi menu.draw_menu() vẫn chạy; mã mới nên dùng render_menu().
    """
    sections: list[Section] = []
    status: list[tuple[str, str]] = []
    notes: list[str] = []
    back = "Quay lại menu chính"
    current = Section(None)

    def flush() -> None:
        nonlocal current
        if current.items:
            sections.append(current)
        current = Section(None)

    for entry in entries:
        if entry in ("SEP", "MID"):
            flush()
        elif entry.startswith("INFO:"):
            for part in entry[5:].split(" | "):
                label, sep, value = part.partition(": ")
                if sep and label.strip():
                    status.append((label.strip(), value.strip()))
                elif part.strip():
                    notes.append(part.strip())
        elif entry.startswith("CTR:"):
            flush()
            current = Section(entry[4:].strip("─ ") or None)
        else:
            key, _, label = entry.partition("|")
            if key == "0":
                back = label
            else:
                current.items.append(Item(key, label))
    flush()
    render_menu(title, sections, status=status, notes=notes, back=back)
