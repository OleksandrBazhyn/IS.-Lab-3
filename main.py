import random
import numpy as np
import matplotlib.pyplot as plt

# Мета моєї роботи — показати, як генетичний алгоритм може використовуватися для підтримки прийняття рішень у фінансових та бізнес-задачах.
# Програма моделює ситуацію, коли існує багато проєктів з різною вартістю, прибутковістю та ризиками, а ресурси обмежені.
# Алгоритм автоматично підбирає таку комбінацію проєктів, яка дає максимальний прибуток без перевищення допустимого бюджету та ризику.

# =============================
# ФІКСУЄМО ВИПАДКОВІСТЬ ДЛЯ ПОВТОРЮВАНОСТІ
# =============================
random.seed(42)
np.random.seed(42)

# =============================
# ДАНІ ЗАДАЧІ
# =============================

N_PROJECTS = 200

# випадково генеруємо проєкти
costs = np.random.randint(50, 500, size=N_PROJECTS)      # вартість
profits = np.random.randint(80, 700, size=N_PROJECTS)   # прибуток
risks = np.random.randint(1, 20, size=N_PROJECTS)       # ризик

MAX_BUDGET = int(0.35 * costs.sum())
MAX_RISK = int(0.4 * risks.sum())

# =============================
# ПАРАМЕТРИ ГЕНЕТИЧНОГО АЛГОРИТМУ
# =============================

POP_SIZE = 120
GENERATIONS = 250
TOURNAMENT_K = 3
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.02
ELITISM = 2

# =============================
# ДОПОМІЖНІ ФУНКЦІЇ
# =============================

def random_individual():
    """Випадкова хромосома"""
    return np.random.randint(0, 2, size=N_PROJECTS)

def decode(ind):
    """Розрахунок бюджету, прибутку та ризику"""
    total_profit = (ind * profits).sum()
    total_cost = (ind * costs).sum()
    total_risk = (ind * risks).sum()
    return total_profit, total_cost, total_risk

def fitness(ind):
    """Фітнес-функція (максимізація прибутку + штрафи)"""
    profit, cost, risk = decode(ind)
    penalty = 0

    if cost > MAX_BUDGET:
        penalty += 8 * (cost - MAX_BUDGET)

    if risk > MAX_RISK:
        penalty += 500 * (risk - MAX_RISK)

    return profit - penalty

# =============================
# СЕЛЕКЦІЯ
# =============================

def tournament_selection(pop, scores, k=TOURNAMENT_K):
    ids = random.sample(range(len(pop)), k)
    best = ids[0]
    for i in ids:
        if scores[i] > scores[best]:
            best = i
    return pop[best].copy()

# =============================
# КРОСОВЕР
# =============================

def two_point_crossover(a, b):
    if random.random() > CROSSOVER_RATE:
        return a.copy(), b.copy()

    p1 = random.randint(1, N_PROJECTS - 2)
    p2 = random.randint(p1 + 1, N_PROJECTS - 1)

    child1 = np.concatenate([a[:p1], b[p1:p2], a[p2:]])
    child2 = np.concatenate([b[:p1], a[p1:p2], b[p2:]])

    return child1, child2

# =============================
# МУТАЦІЯ
# =============================

def mutate(ind):
    for i in range(N_PROJECTS):
        if random.random() < MUTATION_RATE:
            ind[i] = 1 - ind[i]
    return ind

# =============================
# ГОЛОВНИЙ ГЕНЕТИЧНИЙ АЛГОРИТМ
# =============================

population = [random_individual() for _ in range(POP_SIZE)]
best_history = []
best_overall = None
best_score = -10**9

for gen in range(GENERATIONS):
    scores = np.array([fitness(ind) for ind in population])

    idx_best = int(np.argmax(scores))
    if scores[idx_best] > best_score:
        best_score = scores[idx_best]
        best_overall = population[idx_best].copy()

    best_history.append(best_score)

    # --- ЕЛІТИЗМ ---
    sorted_idx = np.argsort(-scores)
    new_population = [population[i].copy() for i in sorted_idx[:ELITISM]]

    # --- СТВОРЕННЯ НОВОГО ПОКОЛІННЯ ---
    while len(new_population) < POP_SIZE:
        parent1 = tournament_selection(population, scores)
        parent2 = tournament_selection(population, scores)

        child1, child2 = two_point_crossover(parent1, parent2)
        child1 = mutate(child1)

        if len(new_population) < POP_SIZE:
            new_population.append(child1)

        if len(new_population) < POP_SIZE:
            child2 = mutate(child2)
            new_population.append(child2)

    population = new_population

# =============================
# РЕЗУЛЬТАТИ
# =============================

profit, cost, risk = decode(best_overall)

print("\n" + "=" * 50)
print(" ОПТИМАЛЬНИЙ РОЗПОДІЛ БЮДЖЕТУ")
print("=" * 50)

print(f"Сумарний прибуток: {profit}")
print(f"Використаний бюджет: {cost} / {MAX_BUDGET}")
print(f"Сумарний ризик: {risk} / {MAX_RISK}")

selected_projects = np.where(best_overall == 1)[0]

print("\nВибрані проєкти:")
print("ID | Cost | Profit | Risk")
for i in selected_projects:
    print(f"{i:2d} | {costs[i]:4d} | {profits[i]:4d} | {risks[i]:4d}")

# =============================
# ГРАФІК ЗБІЖНОСТІ
# =============================

plt.figure(figsize=(10, 5))
plt.plot(best_history, linewidth=2)
plt.xlabel("Покоління")
plt.ylabel("Найкращий fitness")
plt.title("Збіжність генетичного алгоритму")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
