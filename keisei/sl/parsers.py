"""Game record parsers for supervised learning data."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

logger = logging.getLogger(__name__)


class GameOutcome(Enum):
    WIN_BLACK = "win_black"
    WIN_WHITE = "win_white"
    DRAW = "draw"


@dataclass(slots=True)
class ParsedMove:
    move_usi: str


@dataclass
class GameRecord:
    moves: list[ParsedMove]
    outcome: GameOutcome
    metadata: dict[str, str] = field(default_factory=dict)
    start_position: str = "startpos"


@dataclass
class GameFilter:
    """Filter for game quality before SL encoding."""

    min_ply: int = 40
    min_rating: int | None = None

    def accepts(self, record: GameRecord) -> bool:
        if len(record.moves) < self.min_ply:
            return False
        if self.min_rating is not None:
            for key in ("rating", "black_rating", "white_rating"):
                rating = record.metadata.get(key, "")
                if rating.isdecimal():
                    try:
                        value = int(rating)
                    except ValueError:  # exceeds Python's decimal conversion limit
                        return False
                    if value < self.min_rating:
                        return False
        return True


class GameParser(ABC):
    separator: str

    @abstractmethod
    def supported_extensions(self) -> set[str]: ...

    @abstractmethod
    def _parse_single_game(self, lines: list[str]) -> GameRecord: ...

    def _read(self, path: Path) -> str:
        return path.read_text(encoding="utf-8-sig")

    def _blocks(self, text: str) -> Iterator[list[str]]:
        block: list[str] = []
        for raw in text.splitlines():
            line = raw.strip()
            if line == self.separator:
                if block:
                    yield block
                    block = []
            elif line:
                block.append(line)
        if block:
            yield block

    def parse_records(self, path: Path) -> Iterator[GameRecord | None]:
        """Preserve error slots for preparation statistics and record numbers."""
        try:
            text = self._read(path)
        except (OSError, UnicodeError) as exc:
            logger.warning("Skipping unreadable file %s: %s", path, exc)
            yield None
            return
        for number, block in enumerate(self._blocks(text), 1):
            try:
                yield self._parse_single_game(block)
            except ValueError as exc:
                logger.warning("Skipping %s record %d: %s", path, number, exc)
                yield None

    def parse(self, path: Path) -> Iterator[GameRecord]:
        for record in self.parse_records(path):
            if record is not None:
                yield record


class SFENParser(GameParser):
    """Blank-line separated blocks: metadata, starting position, one USI move per line."""

    separator = ""

    def supported_extensions(self) -> set[str]:
        return {".sfen"}

    def _parse_single_game(self, lines: list[str]) -> GameRecord:
        metadata: dict[str, str] = {}
        for index, line in enumerate(lines):
            key, sep, value = line.partition(":")
            if not sep:
                break
            key = key.strip().lower()
            if key == "result" and key in metadata:
                raise ValueError("multiple results")
            metadata[key] = value.strip()
        else:
            raise ValueError("missing starting position")

        outcome = GameOutcome(metadata.get("result", ""))
        start = line.removeprefix("position ").removeprefix("sfen ").strip()
        if start != "startpos" and "/" not in start:
            raise ValueError(f"invalid starting position: {line}")
        moves = [ParsedMove(move) for move in lines[index + 1 :]]
        if not moves:
            raise ValueError("game has no moves")
        return GameRecord(moves, outcome, metadata, start)


# CSA coordinates are two digits (file, rank). Signed piece codes retain the
# owner and whether a piece was already promoted before the recorded move.
_Board = dict[str, str]
_INITIAL_RANKS = {
    "1": "-KY-KE-GI-KI-OU-KI-GI-KE-KY",
    "2": " * -HI *  *  *  *  * -KA * ",
    "3": "-FU" * 9,
    "7": "+FU" * 9,
    "8": " * +KA *  *  *  *  * +HI * ",
    "9": "+KY+KE+GI+KI+OU+KI+GI+KE+KY",
}
_PIECES = {
    "FU": "P", "KY": "L", "KE": "N", "GI": "S", "KI": "G", "KA": "B", "HI": "R", "OU": "K",
    "TO": "+P", "NY": "+L", "NK": "+N", "NG": "+S", "UM": "+B", "RY": "+R",
}
_HAND_LIMITS = {"R": 2, "B": 2, "G": 4, "S": 4, "N": 4, "L": 4, "P": 18}
_OTHER = {"+": "-", "-": "+"}
_WIN = {"+": GameOutcome.WIN_BLACK, "-": GameOutcome.WIN_WHITE}


def _sfen_piece(token: str) -> str:
    piece = _PIECES.get(token[1:])
    if piece is None or token[0] not in _OTHER:
        raise ValueError(f"invalid CSA piece: {token}")
    return piece if token[0] == "+" else piece.lower()


def _position_entries(line: str) -> Iterator[tuple[str, str]]:
    """Iterate PI removals or P+/P- placements, including hand entries."""
    if (len(line) - 2) % 4:
        raise ValueError(f"incomplete CSA position entry: {line}")
    for i in range(2, len(line), 4):
        square, piece = line[i : i + 2], line[i + 2 : i + 4]
        if square != "00" and not re.fullmatch(r"[1-9]{2}", square):
            raise ValueError(f"invalid CSA square: {square}")
        yield square, piece


def _position_sfen(board: _Board, hands: Counter[str], turn: str) -> str:
    ranks: list[str] = []
    for rank in "123456789":
        row = ""
        empty = 0
        for file in "987654321":
            token = board.get(file + rank)
            if token is None:
                empty += 1
                continue
            if empty:
                row += str(empty)
                empty = 0
            row += _sfen_piece(token)
        ranks.append(row + (str(empty) if empty else ""))
    hand = ""
    for piece in "RBGSNLPrbgsnlp":
        count = hands[piece]
        if count:
            hand += (str(count) if count > 1 else "") + piece
    side = "b" if turn == "+" else "w"
    return f"{'/'.join(ranks)} {side} {hand or '-'} 1"


def _initial_position(lines: list[str], turn: str) -> tuple[_Board, str]:
    ranks: dict[str, str] = {}
    initial: str | None = None
    placements: list[str] = []
    for line in lines:
        kind = line[1:2]
        if kind == "I" and initial is None:
            initial = line
        elif kind in _OTHER:
            placements.append(line)
        elif kind and kind in "123456789" and kind not in ranks:
            ranks[kind] = line[2:]
        else:
            raise ValueError(f"invalid or duplicate position line: {line}")
    if ranks and (initial is not None or len(ranks) != 9):
        raise ValueError("expected either PI or all nine CSA ranks")
    if initial is not None or not lines:
        ranks = _INITIAL_RANKS

    board: _Board = {}
    for rank, row in ranks.items():
        # strip() removes the final space in an empty rightmost cell.
        if len(row) == 26 and row.endswith(" *"):
            row += " "
        if len(row) != 27:
            raise ValueError(f"wrong width for CSA rank {rank}")
        for i in range(9):
            token = row[3 * i : 3 * i + 3]
            if token != " * ":
                _sfen_piece(token)
                board[str(9 - i) + rank] = token
    if initial is not None:
        for square, piece in _position_entries(initial):
            if square not in board or board[square][1:] != piece:
                raise ValueError(f"invalid PI removal: {square}{piece}")
            del board[square]

    hands: Counter[str] = Counter()
    remaining_for: str | None = None
    for line in placements:
        for square, piece in _position_entries(line):
            if square == "00" and piece == "AL" and remaining_for is None:
                remaining_for = line[1]
                continue
            token = line[1] + piece
            symbol = _sfen_piece(token)
            if square == "00":
                if symbol.upper() not in _HAND_LIMITS:
                    raise ValueError(f"invalid piece in hand: {token}")
                hands[symbol] += 1
            elif square in board:
                raise ValueError(f"duplicate CSA placement: {square}")
            else:
                board[square] = token
    if remaining_for is not None:
        used = Counter(_PIECES[token[1:]][-1] for token in board.values())
        for symbol, total in _HAND_LIMITS.items():
            left = total - used[symbol] - hands[symbol] - hands[symbol.lower()]
            if left < 0:
                raise ValueError(f"too many pieces: {symbol}")
            hands[symbol if remaining_for == "+" else symbol.lower()] += left

    if turn == "+" and (not lines or lines == ["PI"]):
        return board, "startpos"
    return board, _position_sfen(board, hands, turn)


def _outcome(result: str, turn: str) -> GameOutcome:
    if result[:2] in ("+%", "-%"):
        if result[0] != turn:
            raise ValueError(f"wrong player for result {result}")
        result = result[1:]
    if result in ("%TORYO", "%TIME_UP", "%ILLEGAL_MOVE", "%TSUMI"):
        return _WIN[_OTHER[turn]]
    if result in ("%+ILLEGAL_ACTION", "%-ILLEGAL_ACTION"):
        return _WIN[_OTHER[result[1]]]
    if result == "%KACHI":
        return _WIN[turn]  # the player to move declares victory
    if result in ("%SENNICHITE", "%HIKIWAKE", "%JISHOGI"):
        return GameOutcome.DRAW
    raise ValueError(f"no usable result: {result}")


class CSAParser(GameParser):
    """Computer Shogi Association V2.2 records, including Floodgate archives."""

    separator = "/"

    def supported_extensions(self) -> set[str]:
        return {".csa"}

    def _read(self, path: Path) -> str:
        try:
            return super()._read(path)
        except UnicodeDecodeError:
            raw = path.read_bytes()
            try:
                import chardet
            except ImportError:
                encoding = "shift_jis"
            else:
                encoding = chardet.detect(raw).get("encoding") or "shift_jis"
            logger.info("Decoding %s as %s", path, encoding)
            return raw.decode(encoding, errors="replace")

    @staticmethod
    def _statements(lines: list[str]) -> Iterator[str]:
        for line in lines:
            for statement in line.split(","):
                statement = statement.strip()
                if statement.startswith("'"):
                    break  # comments extend to the end of the physical line
                if statement and not re.fullmatch(r"T[0-9]+(?:\.[0-9]+)?", statement):
                    yield statement

    @staticmethod
    def _csa_move_to_usi(line: str, board: _Board) -> str:
        """Check the stated piece transition before discarding it in USI notation."""
        if not re.fullmatch(r"[+-](?:00|[1-9]{2})[1-9]{2}[A-Z]{2}", line):
            raise ValueError(f"malformed CSA move: {line}")
        origin, dest, code = line[1:3], line[3:5], line[5:]
        piece = _PIECES.get(code)
        if piece is None:
            raise ValueError(f"unknown CSA piece: {line}")
        target = dest[0] + " abcdefghi"[int(dest[1])]
        if origin == "00":
            if piece not in _HAND_LIMITS:
                raise ValueError(f"invalid drop: {line}")
            return f"{piece}*{target}"
        source = board.get(origin)
        if not source or source[0] != line[0]:
            raise ValueError(f"wrong source piece: {line}")
        before = _PIECES[source[1:]]
        if piece != before and piece != "+" + before:
            raise ValueError(f"wrong destination piece: {line}")
        suffix = "+" if piece != before else ""
        return origin[0] + " abcdefghi"[int(origin[1])] + target + suffix

    def _parse_single_game(self, lines: list[str]) -> GameRecord:
        metadata: dict[str, str] = {}
        position: list[str] = []
        moves: list[ParsedMove] = []
        turn: str | None = None
        result = ""
        for line in self._statements(lines):
            if result:
                raise ValueError(f"unexpected statement after result: {line}")
            if line.startswith("%") or line[:2] in ("+%", "-%"):
                result = line
            elif line in _OTHER and turn is None:
                turn = line
            elif line[0] in _OTHER:
                if not moves:
                    turn = turn or line[0]
                    board, start = _initial_position(position, turn)
                if line[0] != turn:
                    raise ValueError(f"out-of-turn move: {line}")
                usi = self._csa_move_to_usi(line, board)
                moves.append(ParsedMove(usi))
                board.pop(line[1:3], None)
                board[line[3:5]] = line[0] + line[5:]
                turn = _OTHER[line[0]]
            elif moves:
                raise ValueError(f"unexpected statement in move list: {line}")
            elif line.startswith("P"):
                position.append(line)
            elif line.startswith("N+"):
                metadata["player_black"] = line[2:]
            elif line.startswith("N-"):
                metadata["player_white"] = line[2:]
            elif line.startswith("$"):
                key, _, value = line[1:].partition(":")
                metadata[key.lower()] = value.strip()
            elif not line.startswith("V"):
                raise ValueError(f"unknown CSA statement: {line}")

        if not moves or turn is None:
            raise ValueError("game has no moves")
        return GameRecord(moves, _outcome(result, turn), metadata, start)
