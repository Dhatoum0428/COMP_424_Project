"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import *
from constants import *
import constants
import numpy as np
import time

TIME_BUDGET = 1.5
LINE_SCORE = [0, 1, 10, 100, 0]
FULL = 0xFFFF               # all 16 cells, as a bitmask (bit r * 4 + c = cell (r, c))

class SearchTimeout(Exception):
    pass

def search_root(eng, lines, depth, player, opponent, deadline, first_move=None):
    moves = eng.moves(player)
    if first_move in moves:
        moves.remove(first_move)
        moves.insert(0, first_move)

    best_move = moves[0]
    best_score = -float('inf')
    alpha, beta = -float('inf'), float('inf')

    for move in moves:
        if time.perf_counter() > deadline:
            raise SearchTimeout
        eng.play(player, move)
        winner = eng.winner(player)
        if winner == player:
            eng.undo(player, move)
            return move, 10000 + depth
        elif winner == opponent:
            score = -10000 - depth
        else:
            try:
                score = alphabeta(eng, lines, depth-1, alpha, beta, False, player, opponent, deadline)
            except SearchTimeout:
                eng.undo(player, move)
                raise
        eng.undo(player, move)

        if score > best_score:
            best_score = score
            best_move = move
        alpha = max(alpha, best_score)

    return best_move, best_score

def line_masks(length):
    """Return every line of `length` cells as a bitmask, in the order of helpers.LINES."""
    masks = []
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cells = [(r + i * dr, c + i * dc) for i in range(length)]
                if all(0 <= a < BOARD_SIZE and 0 <= b < BOARD_SIZE for a, b in cells):
                    m = 0
                    for a, b in cells:
                        m |= 1 << (a * BOARD_SIZE + b)
                    masks.append(m)
    return tuple(masks)


def win_table(masks):
    """Return a 65536-byte table: table[t] == 1 iff the cell set t contains a whole line.

    Every superset of each line is marked by walking the subsets of the line's complement.
    """
    table = bytearray(1 << 16)
    for m in masks:
        comp = FULL & ~m
        sub = comp
        while True:
            table[m | sub] = 1
            if sub == 0:
                break
            sub = (sub - 1) & comp
    return bytes(table)


_WIN_TABLES = {}    # win_length -> table, built once per process by the first agent


def get_win_table(length):
    """Return the win table for `length` (3 or 4), building it on first use."""
    if length not in _WIN_TABLES:
        _WIN_TABLES[length] = win_table(line_masks(length))
    return _WIN_TABLES[length]


class Engine:
    """A Goblet Gobblers position with fast move generation, play/undo and win checks."""

    __slots__ = ("occ", "res", "free", "allow_moves", "win")

    def __init__(self, board, reserves, allow_moves, win):
        """Build the position from the referee's numpy arrays.

        Takes: board, reserves - the arrays passed to step().
               allow_moves     - the ALLOW_MOVES rule flag.
               win             - the table from get_win_table(WIN_LENGTH).
        """
        occ = [0] * 6
        obstacle = 0
        rows = board.tolist()
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                bit = 1 << (r * BOARD_SIZE + c)
                stack = rows[r][c]
                if stack[0] == OBSTACLE:
                    obstacle |= bit
                    continue
                for s in range(NUM_SIZES):
                    v = stack[s]
                    if v == PLAYER_1:
                        occ[s] |= bit
                    elif v == PLAYER_2:
                        occ[3 + s] |= bit
        self.occ = occ
        self.res = [int(reserves[p, s]) for p in (PLAYER_1, PLAYER_2) for s in range(NUM_SIZES)]
        self.free = FULL & ~obstacle          # every cell except the obstacle
        self.allow_moves = bool(allow_moves)
        self.win = win

    def tops(self):
        """Return (t1, t2): the cells whose top piece belongs to player 1 / player 2."""
        o = self.occ
        L = o[2] | o[5]
        ML = o[1] | o[4] | L
        t1 = o[2] | (o[1] & ~L) | (o[0] & ~ML)
        t2 = o[5] | (o[4] & ~L) | (o[3] & ~ML)
        return t1, t2

    def winner(self, last_mover):
        """Return the winner right after `last_mover` moved (same rule as helpers.check_winner):
        the opponent if it has a line (a lifted piece uncovered it), else last_mover if it has
        one, else 0."""
        t1, t2 = self.tops()
        w = self.win
        if last_mover == PLAYER_1:
            if w[t2]:
                return PLAYER_2
            if w[t1]:
                return PLAYER_1
        else:
            if w[t1]:
                return PLAYER_1
            if w[t2]:
                return PLAYER_2
        return 0

    def key(self, player):
        """Return an int that identifies the whole position and the player to move."""
        o, r = self.occ, self.res
        return (o[0] | o[1] << 16 | o[2] << 32 | o[3] << 48 | o[4] << 64 | o[5] << 80
                | r[0] << 96 | r[1] << 98 | r[2] << 100 | r[3] << 102 | r[4] << 104
                | r[5] << 106 | player << 108)

    def moves(self, player):
        """Return every legal move of `player` as (src, dest, size) tuples, in the same order
        as helpers.get_valid_moves: placements S, M, L by cell, then board moves by source
        cell and destination cell."""
        o = self.occ
        base = 0 if player == PLAYER_1 else 3
        L = o[2] | o[5]
        ML = o[1] | o[4] | L
        SML = o[0] | o[3] | ML
        free = self.free
        # dest_ok[s]: the cells a piece of size s may go to (top piece strictly smaller).
        dest_ok = (free & ~SML, free & ~ML, free & ~L)
        out = []
        append = out.append
        res = self.res
        for s in (SMALL, MEDIUM, LARGE):
            if res[base + s] > 0:
                m = dest_ok[s]
                while m:
                    b = m & -m
                    append((-1, b.bit_length() - 1, s))
                    m ^= b
        if not self.allow_moves:
            return out
        my_l = o[base + 2]
        my_m = o[base + 1] & ~L
        my_s = o[base] & ~ML
        m = my_s | my_m | my_l                # my top pieces
        while m:
            b = m & -m
            m ^= b
            src = b.bit_length() - 1
            s = LARGE if my_l & b else (MEDIUM if my_m & b else SMALL)
            d = dest_ok[s]                    # never contains src: its top has size s
            while d:
                db = d & -d
                append((src, db.bit_length() - 1, s))
                d ^= db
        return out

    def play(self, player, mv):
        """Play the legal move `mv` for `player`, in place."""
        src, dest, s = mv
        i = s if player == PLAYER_1 else 3 + s
        if src < 0:
            self.res[i] -= 1
            self.occ[i] |= 1 << dest
        else:
            self.occ[i] ^= (1 << src) | (1 << dest)

    def undo(self, player, mv):
        """Take back `mv`, which `player` has just played with play()."""
        src, dest, s = mv
        i = s if player == PLAYER_1 else 3 + s
        if src < 0:
            self.res[i] += 1
            self.occ[i] &= ~(1 << dest)
        else:
            self.occ[i] ^= (1 << src) | (1 << dest)

    @staticmethod
    def to_move(mv):
        """Convert an engine move (src, dest, size) to a helpers.Move."""
        src, dest, s = mv
        return Move(None if src < 0 else (src >> 2, src & 3), (dest >> 2, dest & 3), s)


# =====================================================================================
# Evaluation and search (on the Engine)
# =====================================================================================

def open_lines(eng, all_lines):
    """Return the lines that do not pass through the obstacle (the others can never be won)."""
    return tuple(m for m in all_lines if m & ~eng.free & FULL == 0)


def evaluate(eng, lines, player, opponent):
    """For each line without the obstacle: +LINE_SCORE[mine] if the opponent has no top in it,
    -LINE_SCORE[theirs] if we have none."""
    t1, t2 = eng.tops()
    me, them = (t1, t2) if player == PLAYER_1 else (t2, t1)
    score = 0
    for m in lines:
        mine = (me & m).bit_count()
        theirs = (them & m).bit_count()
        if theirs == 0:
            score += LINE_SCORE[mine]
        if mine == 0:
            score -= LINE_SCORE[theirs]
    return score


def alphabeta(eng, lines, depth, alpha, beta, maximizing, player, opponent, deadline):
    if time.perf_counter() > deadline:
        raise SearchTimeout
    if depth == 0:
        return evaluate(eng, lines, player, opponent)

    mover = player if maximizing else opponent

    moves = eng.moves(mover)

    if not moves:
        return -10000 if maximizing else 10000

    if maximizing:
        best = -float('inf')
        for move in moves:
            eng.play(mover, move)
            winner = eng.winner(mover)
            if winner == player:
                score = 10000 + depth
            elif winner == opponent:
                score = -10000 - depth
            else:
                score = alphabeta(eng, lines, depth-1, alpha, beta, False, player, opponent, deadline)
            eng.undo(mover, move)

            if score > best:
                best = score
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best

    else:
        best = float('inf')
        for move in moves:
            eng.play(mover, move)
            winner = eng.winner(mover)
            if winner == player:
                score = 10000 + depth
            elif winner == opponent:
                score = -10000 - depth
            else:
                score = alphabeta(eng, lines, depth-1, alpha, beta, True, player, opponent, deadline)
            eng.undo(mover, move)

            if score < best:
                best = score
            beta = min(beta, best)
            if alpha >= beta:
                break
        return best


def opponent_can_win(eng, opponent):
    """True if the opponent has a move that wins immediately."""
    for om in eng.moves(opponent):
        eng.play(opponent, om)
        won = eng.winner(opponent) == opponent
        eng.undo(opponent, om)
        if won:
            return True
    return False


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.rng = np.random.default_rng()
        self.allow_moves = bool(constants.ALLOW_MOVES)
        self.win = get_win_table(int(constants.WIN_LENGTH))
        self.all_lines = line_masks(int(constants.WIN_LENGTH))

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # The Engine respects both. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        eng = Engine(board, reserves, self.allow_moves, self.win)
        lines = open_lines(eng, self.all_lines)
        deadline = start + TIME_BUDGET

        best_move = eng.moves(player)[0]
        depth = 1
        while depth <= 20:
            try:
                move, score = search_root(eng, lines, depth, player, opponent, deadline, best_move)
            except SearchTimeout:
                break
            best_move = move
            if score >= 9000:
                break
            depth += 1

        return Engine.to_move(best_move)
