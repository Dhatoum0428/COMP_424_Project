"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import *
from constants import *
import constants
import numpy as np
import time

TIME_BUDGET = 1.8 # seconds per move, under the step time limit
REPEAT_PENALTY = 30 # discourages returning to positions already played
WIN_SCORE = 10000
# Value of a line by how many of our tops it holds (0-4), depending on the
# strongest enemy top in that line: none / a small / a medium.
OPEN_LINE = (0, 4, 16, 60, 0)
COVER_S = (0, 2, 10, 45, 0)
COVER_M = (0, 1, 5, 25, 0)
TOP = (3, 6, 12)  # value of a visible top piece: small, medium, large

# Bitboards: cell (r, c) is bit r * 4 + c, so a 16-bit int is a set of cells.
FULL = 0xFFFF
EXACT, LOWER, UPPER = 0, 1, 2 # transposition table score types
TT_MAX = 300_000 # clear the table past this size to bound memory

class SearchTimeout(Exception):
    pass

def search_root(eng, lines, depth, player, opponent, deadline, tt, first_move=None, history=None):
    """Search `depth` plies and return (best move, score).

    On timeout, raises SearchTimeout(best move so far, number of moves fully searched),
    so the caller can still use a partial result from this depth.
    """
    moves = order_moves(eng, lines, player, eng.moves(player))
    if first_move in moves: # best move from the previous depth goes first
        moves.remove(first_move)
        moves.insert(0, first_move)

    best_move = moves[0]
    best_score = -float('inf')
    alpha, beta = -float('inf'), float('inf')
    searched = 0

    for move in moves:
        if time.perf_counter() > deadline:
            raise SearchTimeout(best_move, searched)
        eng.play(player, move)
        winner = eng.winner(player)
        if winner == player:
            eng.undo(player, move)
            return move, WIN_SCORE + depth
        elif winner == opponent:
            score = -WIN_SCORE - depth
        else:
            try:
                score = alphabeta(eng, lines, depth-1, alpha, beta, False, player, opponent, deadline, tt)
            except SearchTimeout:
                eng.undo(player, move)
                raise SearchTimeout(best_move, searched)
            if history: # avoid repeating earlier positions
                seen = history.get(eng.key(opponent), 0)
                if seen and 0 <= score < 9000:
                    score -= REPEAT_PENALTY * seen
        eng.undo(player, move)

        if score > best_score:
            best_score = score
            best_move = move
        alpha = max(alpha, best_score)
        searched += 1

    return best_move, best_score

def line_masks(length):
    """Return every row, column and diagonal of `length` cells as a bitmask."""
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
    """Precompute a lookup: table[cells] == 1 iff that set of cells contains a full line.

    A win check then becomes a single index instead of a loop over lines.
    """
    table = bytearray(1 << 16)
    for m in masks:
        comp = FULL & ~m
        sub = comp
        while True: # mark every superset of the line
            table[m | sub] = 1
            if sub == 0:
                break
            sub = (sub - 1) & comp
    return bytes(table)


_WIN_TABLES = {} # built once per process, shared by all agents


def get_win_table(length):
    if length not in _WIN_TABLES:
        _WIN_TABLES[length] = win_table(line_masks(length))
    return _WIN_TABLES[length]


class Engine:
    """Game state as bitboards, with fast move generation, play/undo and win checks.

    occ[0..2]: player 1's small/medium/large pieces; occ[3..5]: player 2's.
    res: reserves in the same order. Moves are (src, dest, size), src = -1 for a placement.
    """

    __slots__ = ("occ", "res", "free", "allow_moves", "win")

    def __init__(self, board, reserves, allow_moves, win):
        """Build the bitboards from the referee's numpy arrays."""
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
        """Return (t1, t2): cells whose visible top piece is player 1's / player 2's."""
        o = self.occ
        L = o[2] | o[5]
        ML = o[1] | o[4] | L
        t1 = o[2] | (o[1] & ~L) | (o[0] & ~ML)
        t2 = o[5] | (o[4] & ~L) | (o[3] & ~ML)
        return t1, t2

    def winner(self, last_mover):
        """Return the winner after `last_mover` moved, or 0.

        Same rule as helpers.check_winner: if lifting a piece reveals an opponent line,
        the opponent wins even if the mover also has a line.
        """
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
        """Pack the whole position and the side to move into one int (transposition key)."""
        o, r = self.occ, self.res
        return (o[0] | o[1] << 16 | o[2] << 32 | o[3] << 48 | o[4] << 64 | o[5] << 80
                | r[0] << 96 | r[1] << 98 | r[2] << 100 | r[3] << 102 | r[4] << 104
                | r[5] << 106 | player << 108)

    def moves(self, player):
        """Return all legal moves: placements (larges first), then board moves if allowed."""
        o = self.occ
        base = 0 if player == PLAYER_1 else 3
        L = o[2] | o[5]
        ML = o[1] | o[4] | L
        SML = o[0] | o[3] | ML
        free = self.free
        # dest_ok[s]: cells a piece of size s may go to (empty or topped by a smaller piece)

        dest_ok = (free & ~SML, free & ~ML, free & ~L)
        out = []
        append = out.append
        res = self.res
        for s in (LARGE, MEDIUM, SMALL):
            if res[base + s] > 0:
                m = dest_ok[s]
                while m: # loop over set bits
                    b = m & -m
                    append((-1, b.bit_length() - 1, s))
                    m ^= b
        if not self.allow_moves:
            return out
        my_l = o[base + 2]
        my_m = o[base + 1] & ~L
        my_s = o[base] & ~ML
        m = my_s | my_m | my_l # my visible pieces, which may be moved
        while m:
            b = m & -m
            m ^= b
            src = b.bit_length() - 1
            s = LARGE if my_l & b else (MEDIUM if my_m & b else SMALL)
            d = dest_ok[s]
            while d:
                db = d & -d
                append((src, db.bit_length() - 1, s))
                d ^= db
        return out

    def play(self, player, mv):
        src, dest, s = mv
        i = s if player == PLAYER_1 else 3 + s
        if src < 0:
            self.res[i] -= 1
            self.occ[i] |= 1 << dest
        else:
            self.occ[i] ^= (1 << src) | (1 << dest)

    def undo(self, player, mv):
        src, dest, s = mv
        i = s if player == PLAYER_1 else 3 + s
        if src < 0:
            self.res[i] += 1
            self.occ[i] &= ~(1 << dest)
        else:
            self.occ[i] ^= (1 << src) | (1 << dest)

    @staticmethod
    def to_move(mv):
        """Convert an engine move to a helpers.Move."""
        src, dest, s = mv
        return Move(None if src < 0 else (src >> 2, src & 3), (dest >> 2, dest & 3), s)

# Evaluation and search (on the Engine)

def open_lines(eng, all_lines):
    """Return the lines that avoid the obstacle (the others can never be won)."""
    return tuple(m for m in all_lines if m & ~eng.free & FULL == 0)


def order_moves(eng, lines, mover, moves):
    """Put likely-best moves first so alpha-beta prunes more: wins, then blocks, then the rest."""
    t1, t2 = eng.tops()
    mine, theirs = (t1, t2) if mover == PLAYER_1 else (t2, t1)
    win_cells = 0
    block_cells = 0
    for m in lines:
        gap = m & ~mine
        if gap and not gap & (gap - 1): # exactly one cell missing for me
            win_cells |= gap
        gap = m & ~theirs
        if gap and not gap & (gap - 1): # exactly one cell missing for them
            block_cells |= m
    if not (win_cells or block_cells):
        return moves
    wins, blocks, rest = [], [], []
    for mv in moves:
        b = 1 << mv[1]
        if b & win_cells:
            wins.append(mv)
        elif b & block_cells:
            blocks.append(mv)
        else:
            rest.append(mv)
    return wins + blocks + rest


def wins_now(eng, lines, mover, me, them, all_l, all_ml):
    """True if `mover` can complete a line with one move.

    Board moves are actually played, since lifting a piece can reveal an opponent line.
    """

    base = 0 if mover == PLAYER_1 else 3
    res, occ = eng.res, eng.occ
    for m in lines:
        if (me & m).bit_count() != m.bit_count() - 1:
            continue
        hole = m & ~me
        if hole & all_l:
            continue # a large can't be covered
        small_ok = not hole & (all_ml | them)         # the hole is empty
        medium_ok = not hole & all_ml                 # empty, or topped by a small
        if (res[base + 2] or (medium_ok and res[base + 1])
                or (small_ok and res[base])):
            return True # a placement from reserve fills the hole
        dest = hole.bit_length() - 1
        cands = [(occ[base + 2] & me, LARGE)]
        if medium_ok:
            cands.append((occ[base + 1] & me & ~all_l, MEDIUM))
        if small_ok:
            cands.append((occ[base] & me & ~all_ml, SMALL))
        for c, s in cands:
            while c:
                b = c & -c
                c ^= b
                mv = (b.bit_length() - 1, dest, s)
                eng.play(mover, mv)
                won = eng.winner(mover) == mover
                eng.undo(mover, mv)
                if won:
                    return True
    return False


def evaluate(eng, lines, player, opponent, mover):
    """Heuristic score for `player`, with `mover` to move.

    1. If the side to move can win immediately, return +/-WIN_SCORE.
    2. Each line scores for a side unless it holds an enemy large (which can't be covered).
    3. Each visible piece scores TOP[size].
    """

    o = eng.occ
    all_l = o[2] | o[5]
    all_ml = o[1] | o[4] | all_l
    t1 = o[2] | (o[1] & ~all_l) | (o[0] & ~all_ml)
    t2 = o[5] | (o[4] & ~all_l) | (o[3] & ~all_ml)
    if player == PLAYER_1:
        me, them, my_l, their_l = t1, t2, o[2], o[5]
    else:
        me, them, my_l, their_l = t2, t1, o[5], o[2]

    if mover == player:
        if wins_now(eng, lines, player, me, them, all_l, all_ml):
            return WIN_SCORE
    else:
        if wins_now(eng, lines, opponent, them, me, all_l, all_ml):
            return -WIN_SCORE

    score = 0
    mine_ml = me & all_ml
    theirs_ml = them & all_ml
    for m in lines:
        a = me & m
        b = them & m
        if a and not b & their_l:
            score += (OPEN_LINE if not b else COVER_M if b & theirs_ml else COVER_S)[a.bit_count()]
        if b and not a & my_l:
            score -= (OPEN_LINE if not a else COVER_M if a & mine_ml else COVER_S)[b.bit_count()]
    k, j = (0, 3) if player == PLAYER_1 else (3, 0)
    for s in range(NUM_SIZES):
        score += TOP[s] * ((o[k + s] & me).bit_count() - (o[j + s] & them).bit_count())
    return score


def alphabeta(eng, lines, depth, alpha, beta, maximizing, player, opponent, deadline, tt):
    """Minimax with alpha-beta pruning and a transposition table.

    tt maps a position key to (depth, score, EXACT/LOWER/UPPER, best move). A stored score
    is reused only if it was searched at least as deep; its best move is tried first.
    """

    if time.perf_counter() > deadline:
        raise SearchTimeout
    if depth == 0:
        return evaluate(eng, lines, player, opponent, player if maximizing else opponent)

    mover = player if maximizing else opponent

    # 1. Look the position up.
    key = eng.key(mover)
    tt_move = None
    entry = tt.get(key)
    if entry is not None:
        e_depth, e_score, e_flag, tt_move = entry
        if e_depth >= depth:
            if e_flag == EXACT:
                return e_score
            if e_flag == LOWER and e_score >= beta:
                return e_score
            if e_flag == UPPER and e_score <= alpha:
                return e_score

    moves = eng.moves(mover)

    if not moves:
        return -WIN_SCORE if maximizing else WIN_SCORE

    # 2. Order the moves: wins, then blocks, then the rest; the stored best move goes first.
    moves = order_moves(eng, lines, mover, moves)
    if tt_move in moves:
        moves.remove(tt_move)
        moves.insert(0, tt_move)

    alpha0, beta0 = alpha, beta       # the window before the search, to label the result
    best_move = moves[0]

    if maximizing:
        best = -float('inf')
        for move in moves:
            eng.play(mover, move)
            winner = eng.winner(mover)
            if winner == player:
                score = WIN_SCORE + depth
            elif winner == opponent:
                score = -WIN_SCORE - depth
            else:
                score = alphabeta(eng, lines, depth-1, alpha, beta, False, player, opponent, deadline, tt)
            eng.undo(mover, move)

            if score > best:
                best = score
                best_move = move
            alpha = max(alpha, best)
            if alpha >= beta:
                break

    else:
        best = float('inf')
        for move in moves:
            eng.play(mover, move)
            winner = eng.winner(mover)
            if winner == player:
                score = WIN_SCORE + depth
            elif winner == opponent:
                score = -WIN_SCORE - depth
            else:
                score = alphabeta(eng, lines, depth-1, alpha, beta, True, player, opponent, deadline, tt)
            eng.undo(mover, move)

            if score < best:
                best = score
                best_move = move
            beta = min(beta, best)
            if alpha >= beta:
                break

    # 3. Store the result with what kind of score it is.
    if best <= alpha0:
        flag = UPPER
    elif best >= beta0:
        flag = LOWER
    else:
        flag = EXACT
    tt[key] = (depth, best, flag, best_move)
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
        self.tt = {} # transposition table, kept across moves
        self.history = {} # positions reached so far, to penalize repetition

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
        if len(self.tt) > TT_MAX:
            self.tt.clear()

        best_move = eng.moves(player)[0]
        depth = 1
        while depth <= 20:
            try:
                move, score = search_root(eng, lines, depth, player, opponent, deadline, self.tt, best_move, self.history)
            except SearchTimeout as t:
                # Use the partial result only if it beat the previous best at this deeper depth.
                if t.args and t.args[1] >= 1 and t.args[0] != best_move:
                    best_move = t.args[0]
                break
            best_move = move
            if score >= 9000: # forced win found, no need to search deeper
                break
            depth += 1

        # Record the resulting position for the repetition penalty.
        eng = Engine(board, reserves, self.allow_moves, self.win)
        eng.play(player, best_move)
        k = eng.key(opponent)
        self.history[k] = self.history.get(k, 0) + 1

        return Engine.to_move(best_move)