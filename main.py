import random
import numpy as np
import matplotlib.pyplot as plt

# Мета моєї роботи — показати, як генетичний алгоритм може використовуватися для підтримки прийняття рішень у фінансових та бізнес-задачах.
# Програма моделює ситуацію, коли існує багато проєктів з різною вартістю, прибутковістю та ризиками, а ресурси обмежені.
# Алгоритм автоматично підбирає таку комбінацію проєктів, яка дає максимальний прибуток без перевищення допустимого бюджету та ризику.

# =============================
# ФІКСАЦІЯ ВИПАДКОВОСТІ
# =============================
random.seed(42)
np.random.seed(42)

# =============================
# ДАНІ ЗАДАЧІ
# =============================

N_PROJECTS = 200

costs = np.random.randint(50, 500, size=N_PROJECTS)
profits = np.random.randint(80, 700, size=N_PROJECTS)
risks = np.random.randint(1, 20, size=N_PROJECTS)

MAX_BUDGET = int(0.35 * costs.sum())
MAX_RISK = int(0.4 * risks.sum())

# =============================
# ПАРАМЕТРИ ГА
# =============================

POP_SIZE = 120
GENERATIONS = 250
TOURNAMENT_K = 3
CROSSOVER_RATE = 0.9
MUTATION_RATE = 0.02
ELITISM = 2

# =============================
# СЛУЖБОВІ ФУНКЦІЇ
# =============================

def color_text(val, limit):
    if val > limit:
        return f"\033[91m{val}\033[0m"
    else:
        return str(val)

# =============================
# ГЕНЕТИЧНІ ОПЕРАЦІЇ
# =============================

def random_individual():
    return np.random.randint(0, 2, size=N_PROJECTS)

def decode(ind):
    total_profit = (ind * profits).sum()
    total_cost = (ind * costs).sum()
    total_risk = (ind * risks).sum()
    return total_profit, total_cost, total_risk

def fitness(ind):
    profit, cost, risk = decode(ind)
    penalty = 0

    if cost > MAX_BUDGET:
        penalty += 100 * (cost - MAX_BUDGET)

    if risk > MAX_RISK:
        penalty += 100 * (risk - MAX_RISK)

    return profit - penalty

def tournament_selection(pop, scores, k=TOURNAMENT_K):
    ids = random.sample(range(len(pop)), k)
    best = ids[0]
    for i in ids:
        if scores[i] > scores[best]:
            best = i
    return pop[best].copy()

def two_point_crossover(a, b):
    if random.random() > CROSSOVER_RATE:
        return a.copy(), b.copy()

    p1 = random.randint(1, N_PROJECTS - 2)
    p2 = random.randint(p1 + 1, N_PROJECTS - 1)

    child1 = np.concatenate([a[:p1], b[p1:p2], a[p2:]])
    child2 = np.concatenate([b[:p1], a[p1:p2], b[p2:]])

    return child1, child2

def mutate(ind):
    for i in range(N_PROJECTS):
        if random.random() < MUTATION_RATE:
            ind[i] = 1 - ind[i]
    return ind

# =============================
# ГЕНЕТИЧНИЙ АЛГОРИТМ
# =============================

population = [random_individual() for _ in range(POP_SIZE)]
best_history = []
best_overall = None
best_score = -10**9
progress_log = []

for gen in range(GENERATIONS):
    scores = np.array([fitness(ind) for ind in population])

    idx_best = int(np.argmax(scores))
    if scores[idx_best] > best_score:
        best_score = scores[idx_best]
        best_overall = population[idx_best].copy()

    best_history.append(best_score)

    # лог кожні 25 поколінь
    if gen % 25 == 0 or gen == GENERATIONS - 1:
        profit, cost, risk = decode(best_overall)
        progress_log.append((gen, best_score, cost, risk))

    sorted_idx = np.argsort(-scores)
    new_population = [population[i].copy() for i in sorted_idx[:ELITISM]]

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
# ФІНАЛЬНІ РЕЗУЛЬТАТИ
# =============================

profit, cost, risk = decode(best_overall)

print("\n" + "=" * 50)
print(" ОПТИМАЛЬНИЙ РОЗПОДІЛ БЮДЖЕТУ")
print("=" * 50)

print(f"Сумарний прибуток: {profit}")
print(f"Використаний бюджет: {color_text(cost, MAX_BUDGET)} / {MAX_BUDGET}")
print(f"Сумарний ризик: {color_text(risk, MAX_RISK)} / {MAX_RISK}")

selected_projects = np.where(best_overall == 1)[0]

print("\nВибрані проєкти:")
print("ID | Cost | Profit | Risk")
for i in selected_projects:
    c = color_text(costs[i], MAX_BUDGET)
    r = color_text(risks[i], MAX_RISK)
    print(f"{i:3d} | {c:5} | {profits[i]:6d} | {r:5}")

# =============================
# ЛОГ ПО ПОКОЛІННЯХ
# =============================

print("\nПрогрес (кожні 25 поколінь):")
for gen, score, c, r in progress_log:
    c_txt = color_text(c, MAX_BUDGET)
    r_txt = color_text(r, MAX_RISK)
    print(f"Generation {gen:3d} | Best fitness: {score:10.2f} | Budget: {c_txt}/{MAX_BUDGET} | Risk: {r_txt}/{MAX_RISK}")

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

