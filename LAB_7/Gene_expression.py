
import numpy as np
import random

# --------------------------------
# 1. Generate sample prediction data
# --------------------------------

np.random.seed(42)
random.seed(42)

n = 100

# Four input features normalized between 0 and 1
X = np.random.rand(n, 4)

# Target: predicted electrical power output
y = (500 - 30*X[:, 0] - 15*X[:, 1]
     - 20*X[:, 2] - 10*X[:, 3]
     + np.random.normal(0, 2, n))

# Split into training and testing data
X_train = X[:80]
y_train = y[:80]

X_test = X[80:]
y_test = y[80:]


# --------------------------------
# 2. GEP parameters
# --------------------------------

FUNCTIONS = ['+', '-', '*', '/']
TERMINALS = ['x0', 'x1', 'x2', 'x3',
             '0.5', '1', '2', '5', '10', '15',
             '20', '30', '50', '100', '500']

HEAD = 10
TAIL = HEAD + 1
GENE_LENGTH = HEAD + TAIL

POPULATION_SIZE = 60
GENERATIONS = 50
CROSSOVER_RATE = 0.7
MUTATION_RATE = 0.05


# --------------------------------
# 3. Create chromosome
# --------------------------------

def create_chromosome():

    head = [
        random.choice(FUNCTIONS + TERMINALS)
        for _ in range(HEAD)
    ]

    tail = [
        random.choice(TERMINALS)
        for _ in range(TAIL)
    ]

    return head + tail


# --------------------------------
# 4. Convert chromosome to expression tree
# --------------------------------

def build_tree(gene, index=0):

    token = gene[index]
    index += 1

    if token in FUNCTIONS:

        left, index = build_tree(gene, index)
        right, index = build_tree(gene, index)

        return (token, left, right), index

    return token, index


# --------------------------------
# 5. Evaluate expression tree
# --------------------------------

def evaluate(tree, X):

    if isinstance(tree, str):

        if tree.startswith('x'):
            return X[:, int(tree[1])]

        return np.full(len(X), float(tree))

    op, left, right = tree

    a = evaluate(left, X)
    b = evaluate(right, X)

    with np.errstate(over='ignore', invalid='ignore',
                     divide='ignore'):

        if op == '+':
            result = a + b

        elif op == '-':
            result = a - b

        elif op == '*':
            result = a * b

        else:
            result = np.where(
                np.abs(b) < 0.001,
                a,
                a / b
            )

    return np.nan_to_num(
        np.clip(result, -1e6, 1e6),
        nan=0.0,
        posinf=1e6,
        neginf=-1e6
    )


# --------------------------------
# 6. Calculate fitness
# --------------------------------

def fitness(chromosome):

    tree, _ = build_tree(chromosome)

    prediction = evaluate(tree, X_train)

    error = np.sqrt(np.mean((y_train - prediction) ** 2))

    return error


# --------------------------------
# 7. Selection using tournament
# --------------------------------

def selection(population):

    candidates = random.sample(population, 3)

    return min(candidates, key=fitness).copy()


# --------------------------------
# 8. Crossover operation
# --------------------------------

def crossover(parent1, parent2):

    child1 = parent1.copy()
    child2 = parent2.copy()

    if random.random() < CROSSOVER_RATE:

        # Crossover in head
        point = random.randint(1, HEAD - 1)

        child1[:HEAD] = (
            parent1[:point] + parent2[point:HEAD]
        )

        child2[:HEAD] = (
            parent2[:point] + parent1[point:HEAD]
        )

        # Crossover in tail
        point = random.randint(1, TAIL - 1)

        child1[HEAD:] = (
            parent1[HEAD:HEAD+point] +
            parent2[HEAD+point:]
        )

        child2[HEAD:] = (
            parent2[HEAD:HEAD+point] +
            parent1[HEAD+point:]
        )

    return child1, child2


# --------------------------------
# 9. Mutation operation
# --------------------------------

def mutation(chromosome):

    for i in range(GENE_LENGTH):

        if random.random() < MUTATION_RATE:

            if i < HEAD:
                chromosome[i] = random.choice(
                    FUNCTIONS + TERMINALS
                )
            else:
                chromosome[i] = random.choice(TERMINALS)

    return chromosome


# --------------------------------
# 10. Initialize population
# --------------------------------

population = [
    create_chromosome()
    for _ in range(POPULATION_SIZE)
]


# --------------------------------
# 11. Evolution process
# --------------------------------

best_chromosome = None

for generation in range(GENERATIONS):

    population.sort(key=fitness)

    best_chromosome = population[0].copy()

    new_population = [best_chromosome]

    while len(new_population) < POPULATION_SIZE:

        parent1 = selection(population)
        parent2 = selection(population)

        child1, child2 = crossover(parent1, parent2)

        child1 = mutation(child1)
        child2 = mutation(child2)

        new_population.append(child1)

        if len(new_population) < POPULATION_SIZE:
            new_population.append(child2)

    population = new_population

    print(
        "Generation:", generation + 1,
        "Best RMSE:", round(fitness(best_chromosome), 4)
    )


# --------------------------------
# 12. Final prediction
# --------------------------------

population.sort(key=fitness)

best_chromosome = population[0]

best_tree, _ = build_tree(best_chromosome)

predictions = evaluate(best_tree, X_test)


# --------------------------------
# 13. Calculate performance
# --------------------------------

rmse = np.sqrt(np.mean((y_test - predictions) ** 2))

mae = np.mean(np.abs(y_test - predictions))

ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
ss_error = np.sum((y_test - predictions) ** 2)

r2 = 1 - (ss_error / ss_total)


# --------------------------------
# 14. Display results
# --------------------------------

print("\n========== GEP RESULTS ==========")

print("Best Chromosome:")
print(best_chromosome)

print("\nPredicted Power Output:")

for i in range(len(predictions)):
    print(
        "Actual:", round(y_test[i], 2),
        "Predicted:", round(predictions[i], 2)
    )

print("\nRMSE:", round(rmse, 4))
print("MAE:", round(mae, 4))
print("R2 Score:", round(r2, 4))

print("\nGEP Prediction Completed Successfully!")
