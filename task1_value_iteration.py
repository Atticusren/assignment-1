from itertools import product
from math import exp, prod

import numpy as np
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors


L, X0, H = 20, 30, 41
ALPHA, GAMMA = 0.04, 0.95
ETA = 1e-10

GRID = np.arange(L, H)
UP_PCT, DOWN_PCT = 20, -15
UP_PROB = np.arange(46, 65, 2) / 100

PORTFOLIO_NAMES = ('A', 'B', 'C', 'D')
PORTFOLIOS = np.array([
    [2] * 10,
    [0] * 9 + [20],
    [3] * 10,
    [0] * 9 + [30],
])


def market_outcomes():
    outcomes = []
    for up in product((False, True), repeat=len(UP_PROB)):
        probability = prod(p if rises else 1 - p for p, rises in zip(UP_PROB, up))
        returns_pct = [UP_PCT if rises else DOWN_PCT for rises in up]
        gains_in_cents = PORTFOLIOS @ returns_pct
        outcomes.append((probability, gains_in_cents))
    return outcomes


def build_model():
    outcomes = market_outcomes()
    costs = PORTFOLIOS.sum(axis=1)
    feasible = costs <= GRID[:, None]
    rewards = np.zeros(feasible.shape)
    transitions = np.zeros((*feasible.shape, len(GRID)))

    for state, wealth in enumerate(GRID):
        for action in range(len(PORTFOLIOS)):
            if not feasible[state, action]:
                continue
            for probability, gains in outcomes:
                # Use cents so the grid boundaries are exact.
                next_cents = 100 * wealth + gains[action]
                y = next_cents / 100
                utility = 1 - exp(-ALPHA * y)
                rewards[state, action] += probability * utility

                if L <= y < H:
                    next_state = next_cents // 100 - L
                    transitions[state, action, next_state] += probability

    return rewards, transitions, feasible


def action_values(values, rewards, transitions, feasible):
    scores = rewards + GAMMA * (transitions @ values)
    scores[~feasible] = -np.inf
    return scores


def value_iteration(rewards, transitions, feasible):
    values = np.zeros(len(GRID))
    start = X0 - L
    history = [values[start]]

    while True:
        scores = action_values(values, rewards, transitions, feasible)
        new_values = scores.max(axis=1)
        delta = np.max(np.abs(new_values - values))
        values = new_values
        history.append(values[start])
        if delta <= ETA:
            break

    policy = action_values(values, rewards, transitions, feasible).argmax(axis=1)
    return values, policy, history, delta


def save_figure(history):
    drawing = Drawing(350, 146)
    plot = LinePlot()
    plot.x, plot.y, plot.width, plot.height = 43, 33, 293, 92
    plot.data = [list(enumerate(history))]
    plot.xValueAxis.valueMin = 0
    plot.yValueAxis.valueMin = 0
    plot.yValueAxis.valueMax = 12
    plot.yValueAxis.visibleGrid = 1
    plot.yValueAxis.gridStrokeColor = colors.HexColor('#DCE4EE')
    plot.lines[0].strokeColor = colors.HexColor('#174778')
    plot.lines[0].strokeWidth = 1.6
    drawing.add(plot)
    drawing.add(String(190, 7, 'Sweep k', fontSize=9, textAnchor='middle'))
    drawing.add(String(8, 137, 'Value at x0', fontSize=9))
    renderPDF.drawToFile(drawing, 'value_iteration.pdf')


def main():
    values, policy, history, delta = value_iteration(*build_model())
    action = policy[X0 - L]
    save_figure(history)
    print(f'Sweeps: {len(history) - 1} | Final update: {delta:.3e}')
    print(f'v({X0}) = {values[X0 - L]:.10f}')
    print(f'Greedy portfolio: {PORTFOLIO_NAMES[action]} {PORTFOLIOS[action].tolist()}')
    print('Saved value_iteration.pdf')


if __name__ == '__main__':
    main()
