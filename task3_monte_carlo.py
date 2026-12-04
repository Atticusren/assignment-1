from math import exp, log10

import numpy as np
from reportlab.graphics import renderPDF
from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib import colors

from task1_value_iteration import (
    ALPHA, GAMMA, H, L, X0, DOWN_PCT, PORTFOLIOS, PORTFOLIO_NAMES,
    UP_PCT, UP_PROB, build_model,
)
from task2_policy_iteration import evaluate_policy, policy_iteration


START = X0 - L
CHECKPOINTS = (100, 1000, 5000, 20000)
RUNS = (
    ('Exploring starts', 0.00, 6832),
    ('Epsilon = 0.05', 0.05, 6833),
    ('Epsilon = 0.20', 0.20, 6834),
)
TEST_EPISODES = 5000


def simulate_episode(greedy, choices, epsilon, rng, state=START, action=None):
    episode = []
    while True:
        if action is None:
            action = greedy[state]
            if epsilon > 0 and rng.random() < epsilon:
                action = choices[state][rng.integers(len(choices[state]))]

        rises = rng.random(len(UP_PROB)) < UP_PROB
        returns_pct = np.where(rises, UP_PCT, DOWN_PCT)
        gain_cents = int(PORTFOLIOS[action] @ returns_pct)
        y_cents = 100 * (state + L) + gain_cents
        reward = 1 - exp(-ALPHA * y_cents / 100)
        episode.append((state, action, reward))

        if y_cents < 100 * L or y_cents >= 100 * H:
            return episode, y_cents >= 100 * H
        state = y_cents // 100 - L
        action = None


def update_first_visits(episode, q, counts):
    returns = []
    total = 0.0
    for _, _, reward in reversed(episode):
        total = reward + GAMMA * total
        returns.append(total)

    seen = set()
    for (state, action, _), total in zip(episode, reversed(returns)):
        pair = (state, action)
        if pair not in seen:
            seen.add(pair)
            counts[pair] += 1
            q[pair] += (total - q[pair]) / counts[pair]


def frozen_value(greedy, epsilon, model):
    rewards, transitions, feasible = model
    probabilities = epsilon * feasible / feasible.sum(axis=1, keepdims=True)
    probabilities[np.arange(len(greedy)), greedy] += 1 - epsilon
    policy_rewards = (probabilities * rewards).sum(axis=1)
    policy_transitions = (probabilities[:, :, None] * transitions).sum(axis=1)
    return evaluate_policy(policy_rewards, policy_transitions)[START]


def train(epsilon, seed, choices, model, benchmark):
    rng = np.random.default_rng(seed)
    feasible = model[2]
    pairs = np.argwhere(feasible)
    q = np.zeros(feasible.shape)
    counts = np.zeros(feasible.shape, dtype=int)
    greedy = np.array([actions[0] for actions in choices])
    gaps, selected = [], []

    for n in range(1, CHECKPOINTS[-1] + 1):
        if epsilon == 0:
            state, action = pairs[rng.integers(len(pairs))]
            episode, _ = simulate_episode(greedy, choices, epsilon, rng, int(state), int(action))
        else:
            episode, _ = simulate_episode(greedy, choices, epsilon, rng)

        update_first_visits(episode, q, counts)
        for state in {state for state, _, _ in episode}:
            actions = choices[state]
            greedy[state] = actions[np.argmax(q[state, actions])]

        if n in CHECKPOINTS:
            gaps.append(benchmark - frozen_value(greedy, epsilon, model))
            selected.append(PORTFOLIO_NAMES[greedy[START]])

    return greedy, gaps, selected


def test_policy(greedy, epsilon, seed, choices):
    rng = np.random.default_rng(seed)
    upper_exits = 0
    weeks = 0
    for _ in range(TEST_EPISODES):
        episode, upper = simulate_episode(greedy, choices, epsilon, rng)
        upper_exits += upper
        weeks += len(episode)
    upper_fraction = upper_exits / TEST_EPISODES
    return 1 - upper_fraction, upper_fraction, weeks / TEST_EPISODES


def save_figure(curves):
    drawing = Drawing(360, 174)
    plot = LinePlot()
    plot.x, plot.y, plot.width, plot.height = 43, 53, 303, 99
    x = [log10(n) for n in CHECKPOINTS]
    plot.data = [list(zip(x, np.maximum(gaps, 0))) for gaps in curves]
    plot.xValueAxis.valueSteps = x
    plot.xValueAxis.labelTextFormat = lambda v: f'{10**v:,.0f}'
    plot.xValueAxis.valueMin, plot.xValueAxis.valueMax = x[0] - 0.08, x[-1] + 0.08
    plot.yValueAxis.valueMin = 0
    plot.yValueAxis.visibleGrid = 1
    plot.yValueAxis.gridStrokeColor = colors.HexColor('#DCE4EE')

    palette = [colors.HexColor(code) for code in ('#174778', '#AD5318', '#237846')]
    for i, marker in enumerate(('FilledCircle', 'FilledSquare', 'FilledDiamond')):
        plot.lines[i].strokeColor = palette[i]
        plot.lines[i].strokeWidth = 1.5
        plot.lines[i].symbol = makeMarker(marker)
    drawing.add(plot)
    drawing.add(String(8, 164, 'Gap at x0', fontSize=9))
    drawing.add(String(190, 28, 'Training episodes (log scale)', fontSize=9, textAnchor='middle'))

    legend = Legend()
    legend.x, legend.y = 34, 16
    legend.columnMaximum = 1
    legend.deltax = 105
    legend.fontSize = 8
    legend.colorNamePairs = [(color, run[0]) for color, run in zip(palette, RUNS)]
    drawing.add(legend)
    renderPDF.drawToFile(drawing, 'exploration_sensitivity.pdf')


def main():
    model = build_model()
    optimal_values, _, _ = policy_iteration(*model)
    benchmark = optimal_values[START]
    choices = [np.flatnonzero(row).tolist() for row in model[2]]
    curves, final_policies = [], []

    print(f'Benchmark v({X0}) = {benchmark:.10f}')
    for label, epsilon, seed in RUNS:
        greedy, gaps, selected = train(epsilon, seed, choices, model, benchmark)
        curves.append(gaps)
        final_policies.append(greedy)
        gap_text = ', '.join(f'{gap:.6f}' for gap in gaps)
        print(f'{label}: gaps [{gap_text}]')
        print(f'  Greedy portfolio at first and last checkpoint: {selected[0]}, {selected[-1]}')

    save_figure(curves)
    print(f'\nFresh episodes per policy: {TEST_EPISODES}')
    print('Policy | Lower exit | Upper exit | Mean weeks')
    for index, seed in ((0, 6835), (2, 6836)):
        label, epsilon, _ = RUNS[index]
        low, high, mean = test_policy(final_policies[index], epsilon, seed, choices)
        print(f'{label} | {low:.4f} | {high:.4f} | {mean:.2f}')
    print('Saved exploration_sensitivity.pdf')


if __name__ == '__main__':
    main()
