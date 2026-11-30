"""Decode FireRed's in-game text encoding (pret: charmap.txt), the subset names and dialogue use."""

END = 0xFF
# 0xFA, 0xFB scroll or start a new box; 0xFE is a line break. All read as a space.
_TABLE = {0xFA: " ", 0xFB: " ", 0xFE: " ", 0x00: " ", 0xAB: "!", 0xAC: "?", 0xAD: ".", 0xAE: "-", 0xB0: "…", 0xB4: "'", 0xB8: ",", 0xBA: "/", 0xF0: ":", 0x1B: "é"}
_TABLE.update({0xA1 + i: str(i) for i in range(10)})
_TABLE.update({0xBB + i: chr(ord("A") + i) for i in range(26)})
_TABLE.update({0xD5 + i: chr(ord("a") + i) for i in range(26)})


ESCAPE = 0xFC  # a control code (colour, font, pause...): this byte, a code, then its arguments
# argument bytes after each escape code (pret charmap.txt); an unknown code is taken to have one
_ESCAPE_ARGS = {0x04: 3, 0x07: 0, 0x09: 0, 0x0A: 0, 0x0B: 2, 0x0F: 0, 0x10: 2, 0x15: 0, 0x16: 0}
_TABLE.update({0xB1: "“", 0xB2: "”", 0xB3: "‘", 0xB5: "♂", 0xB6: "♀"})


def decode(raw: bytes) -> str:
    out = []
    index = 0
    while index < len(raw):
        byte = raw[index]
        if byte == END:
            break
        if byte == ESCAPE and index + 1 < len(raw):
            index += 2 + _ESCAPE_ARGS.get(raw[index + 1], 1)
            continue
        out.append(_TABLE.get(byte, "?"))
        index += 1
    return "".join(out)


def ends_in_prompt(raw: bytes) -> bool:
    """Whether a string's last character is a scroll or new-page prompt, which waits for a press."""
    end = raw.find(bytes([END]))
    return end > 0 and raw[end - 1] in (0xFA, 0xFB)


LINE_BREAK, SCROLL, NEW_PAGE = 0xFE, 0xFA, 0xFB


def screens(raw: bytes) -> list[tuple[str, int]]:
    """What a text box shows each time its printer waits for a press, in order, as (text, index of the wait).

    A box holds two lines. A scroll prompt (FA) moves the box up one line, so the line above stays
    on screen; a new-page prompt (FB) clears it. The last screen is the one ending at the string's end.
    """
    out: list[tuple[str, int]] = []
    lines: list[list[int]] = [[]]

    def shown() -> str:
        return " ".join(decode(bytes(line)) for line in lines[-2:] if line)

    index = 0
    while index < len(raw) and raw[index] != END:
        byte = raw[index]
        if byte == ESCAPE and index + 1 < len(raw):
            index += 2 + _ESCAPE_ARGS.get(raw[index + 1], 1)
            continue
        if byte == LINE_BREAK:
            lines.append([])
        elif byte in (SCROLL, NEW_PAGE):
            out.append((shown(), index))
            lines = [[]] if byte == NEW_PAGE else lines + [[]]
        else:
            lines[-1].append(byte)
        index += 1
    if lines[-1]:
        out.append((shown(), index))
    return out


def on_screen(raw: bytes, printer_at: int) -> tuple[str, bool]:
    """The text in the box while the printer is `printer_at` bytes into `raw`, and whether more screens follow.

    The printer has already stepped past a prompt when it waits on it, so it is still on that
    prompt's screen until it moves on. A position outside the string reads as the first screen.
    """
    shown = screens(raw)
    if not shown:
        return "", False
    for number, (text, wait) in enumerate(shown):
        if wait >= printer_at - 1:
            return text, number < len(shown) - 1
    return shown[-1][0], False
