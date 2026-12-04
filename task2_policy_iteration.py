import numpy as np
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib import colors

from task1_value_iteration import (
    GAMMA, GRID, L, PORTFOLIO_NAMES, X0,
    action_values, build_model, value_iteration,
)


TIE_TOL = 1e-12
COMPARISON_TOL = 1e-8


def evaluate_policy(policy_rewards, policy_transitions):
    system = np.eye(len(policy_rewards)) - GAMMA * policy_transitions
    return np.linalg.solve(system, policy_rewards)


def improve_policy(policy, scores):
    states = np.arange(len(policy))
    improved = scores.argmax(axis=1)
    tied = scores[states, improved] - scores[states, policy] <= TIE_TOL
    improved[tied] = policy[tied]
    return improved


def policy_iteration(rewards, transitions, feasible):
    states = np.arange(len(GRID))
    small = PORTFOLIO_NAMES.index('B')
    large = PORTFOLIO_NAMES.index('D')
    policy = np.where(feasible[:, large], large, small)
    value_history = []
    policy_history = []

    while True:
        values = evaluate_policy(rewards[states, policy], transitions[states, policy])
        value_history.append(values[X0 - L])
        policy_history.append(policy.copy())

        scores = action_values(values, rewards, transitions, feasible)
        new_policy = improve_policy(policy, scores)
        if np.array_equal(new_policy, policy):
            return values, value_history, policy_history
        policy = new_policy


def save_figure(history):
    drawing = Drawing(350, 146)
    plot = LinePlot()
    plot.x, plot.y, plot.width, plot.height = 43, 33, 293, 92
    plot.data = [list(enumerate(history))]
    plot.xValueAxis.valueSteps = list(range(len(history)))
    plot.xValueAxis.valueMin = -0.15
    plot.xValueAxis.valueMax = len(history) - 0.85
    plot.yValueAxis.valueMin = 0
    plot.yValueAxis.valueMax = 12
    plot.yValueAxis.visibleGrid = 1
    plot.yValueAxis.gridStrokeColor = colors.HexColor('#DCE4EE')
    plot.lines[0].strokeColor = colors.HexColor('#174778')
    plot.lines[0].strokeWidth = 1.6
    plot.lines[0].symbol = makeMarker('FilledCircle')
    drawing.add(plot)
    drawing.add(String(190, 7, 'Policy round j', fontSize=9, textAnchor='middle'))
    drawing.add(String(8, 137, 'Value at x0', fontSize=9))
    renderPDF.drawToFile(drawing, 'policy_iteration.pdf')


def main():
    model = build_model()
    values, history, policies = policy_iteration(*model)
    vi_values, vi_policy, _, _ = value_iteration(*model)
    difference = np.max(np.abs(values - vi_values))
    if difference > COMPARISON_TOL:
        raise ValueError('Value iteration and policy iteration differ beyond tolerance.')

    save_figure(history)
    print('Policy round | Value at x0')
    for j, value in enumerate(history):
        print(f'{j:12d} | {value:.10f}')

    print('\nWealth | Initial | First improvement | Final')
    for wealth in (L, X0, GRID[-1]):
        state = wealth - L
        names = [PORTFOLIO_NAMES[p[state]] for p in (policies[0], policies[1], policies[-1])]
        print(f'{wealth:6d} | {names[0]:7s} | {names[1]:17s} | {names[2]}')

    print(f'Largest value difference from Task 1: {difference:.2e}')
    print('Wealth levels with a different portfolio:', GRID[vi_policy != policies[-1]].tolist())
    print('Saved policy_iteration.pdf')


if __name__ == '__main__':
    main()
