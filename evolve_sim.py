#!/usr/bin/env python3
"""evolve_sim - Evolutionary simulation with fitness landscapes."""
import random, sys, argparse, json, math

class Organism:
    def __init__(self, genome, species=0):
        self.genome = list(genome); self.species = species; self.fitness = 0

class Population:
    def __init__(self, size, genome_len, fitness_fn):
        self.fitness_fn = fitness_fn; self.genome_len = genome_len
        self.organisms = [Organism([random.random() for _ in range(genome_len)]) for _ in range(size)]
        self.generation = 0; self.history = []
        self._evaluate()

    def _evaluate(self):
        for o in self.organisms: o.fitness = self.fitness_fn(o.genome)

    def select(self, tournament_size=3):
        tournament = random.sample(self.organisms, min(tournament_size, len(self.organisms)))
        return max(tournament, key=lambda o: o.fitness)

    def crossover(self, p1, p2):
        point = random.randint(1, self.genome_len - 1)
        child = Organism(p1.genome[:point] + p2.genome[point:])
        return child

    def mutate(self, org, rate=0.01, sigma=0.1):
        for i in range(len(org.genome)):
            if random.random() < rate:
                org.genome[i] = max(0, min(1, org.genome[i] + random.gauss(0, sigma)))

    def step(self, mutation_rate=0.01):
        new_pop = []
        elite = sorted(self.organisms, key=lambda o: o.fitness, reverse=True)[:2]
        new_pop.extend([Organism(list(e.genome)) for e in elite])
        while len(new_pop) < len(self.organisms):
            p1, p2 = self.select(), self.select()
            child = self.crossover(p1, p2)
            self.mutate(child, mutation_rate)
            new_pop.append(child)
        self.organisms = new_pop; self._evaluate(); self.generation += 1
        best = max(self.organisms, key=lambda o: o.fitness)
        avg = sum(o.fitness for o in self.organisms) / len(self.organisms)
        self.history.append({"gen": self.generation, "best": round(best.fitness, 4), "avg": round(avg, 4)})

    def run(self, generations, mutation_rate=0.01):
        for _ in range(generations): self.step(mutation_rate)

    def stats(self):
        fits = [o.fitness for o in self.organisms]
        return {"generation": self.generation, "best": round(max(fits), 4),
                "avg": round(sum(fits)/len(fits), 4), "worst": round(min(fits), 4),
                "diversity": round(sum(abs(fits[i]-fits[j]) for i in range(len(fits)) for j in range(i+1,len(fits))) / max(1, len(fits)*(len(fits)-1)//2), 4)}

def sphere(genome): return -sum((g - 0.5)**2 for g in genome)
def rastrigin(genome): return -sum((g-0.5)**2 - 0.1*math.cos(2*math.pi*(g-0.5)) for g in genome)
def onemax(genome): return sum(1 if g > 0.5 else 0 for g in genome)

def main():
    p = argparse.ArgumentParser(description="Evolutionary simulation")
    p.add_argument("-n", "--pop-size", type=int, default=100)
    p.add_argument("-g", "--generations", type=int, default=100)
    p.add_argument("-l", "--genome-len", type=int, default=20)
    p.add_argument("-f", "--fitness", choices=["sphere","rastrigin","onemax"], default="sphere")
    p.add_argument("-m", "--mutation-rate", type=float, default=0.05)
    p.add_argument("--demo", action="store_true")
    args = p.parse_args()
    fn = {"sphere": sphere, "rastrigin": rastrigin, "onemax": onemax}[args.fitness]
    pop = Population(args.pop_size, args.genome_len, fn)
    if args.demo:
        for name, f in [("Sphere", sphere), ("Rastrigin", rastrigin), ("OneMax", onemax)]:
            pop = Population(50, 10, f)
            pop.run(50, 0.05)
            print(f"{name}: {pop.stats()}")
    else:
        pop.run(args.generations, args.mutation_rate)
        print(json.dumps(pop.stats(), indent=2))
        best = max(pop.organisms, key=lambda o: o.fitness)
        print(f"Best genome: {[round(g,3) for g in best.genome]}")

if __name__ == "__main__":
    main()
