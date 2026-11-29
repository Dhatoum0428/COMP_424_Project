"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import *
from constants import *
import numpy as np
import time

TIME_BUDGET = 1.5
LINE_SCORE = [0, 1, 10, 100, 0]

def evaluate(board, player, opponent):
    owners, size = top_view(board)
    score = 0

    for line in LINES[WIN_LENGTH]:
        mine = theirs = 0
        blocked = False
        for (r,c) in line:
            o = owners[r, c]
            if o == player:
                mine += 1
            elif o == opponent:
                theirs += 1
            elif o == OBSTACLE:
                blocked = True
                break

        if blocked:
            continue
        if theirs == 0:
            score += LINE_SCORE[mine]
        if mine == 0:
            score -= LINE_SCORE[theirs]
    return score

def alphabeta(board, reserves, depth, alpha, beta, maximizing, player, opponent):
    if depth == 0:
        return evaluate(board, player, opponent)

    mover = player if maximizing else opponent

    moves = get_valid_moves(board, reserves, mover)

    if not moves:
        return -10000 if maximizing else 10000

    if maximizing:
        best = -float('inf')
        for move in moves:
            new_board, new_reserves = copy_state(board, reserves)
            execute_move(new_board, new_reserves, mover, move)

            winner = check_winner(new_board, mover)
            if winner == player:
                score = 10000 + depth
            elif winner == opponent:
                score = -10000 - depth
            else:
                score = alphabeta(new_board, new_reserves, depth-1, alpha, beta, False, player, opponent)

            if score > best:
                best = score
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best

    else:
        best = float('inf')
        for move in moves:
            new_board, new_reserves = copy_state(board, reserves)
            execute_move(new_board, new_reserves, mover, move)

            winner = check_winner(new_board, mover)
            if winner == player:
                score = 10000 + depth
            elif winner == opponent:
                score = -10000 - depth
            else:
                score = alphabeta(new_board, new_reserves, depth-1, alpha, beta, True, player, opponent)

            if score < best:
                best = score
            beta = min(beta, best)
            if alpha >= beta:
                break
        return best

def play(board, reserves, player, move):
    """Return a copy of the position after `player` plays `move`."""
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r


def opponent_can_win(board, reserves, opponent):
    """True if the opponent has a move that wins immediately."""
    for om in get_valid_moves(board, reserves, opponent):
        b, _ = play(board, reserves, opponent, om)
        if check_winner(b, opponent) == opponent:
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

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        depth = 2

        moves = get_valid_moves(board, reserves, player)
        best_move = moves[0]
        best_score = -float('inf')
        alpha, beta = -float('inf'), float('inf')

        for move in moves:
            b, r = play(board, reserves, player, move)

            winner = check_winner(b, player)
            if winner == player:
                return move
            elif winner == opponent:
                score = -10000 - depth
            else:
                score = alphabeta(b, r, depth-1, alpha, beta, False, player, opponent)

            if score > best_score:
                best_score = score
                best_move = move
            alpha = max(alpha, best_score)

        return best_move