import os
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ============================================================
# PROYECTO: Algoritmo Genético para generar una rutina de gym
# personalizada y optimizada para hipertrofia en principiante
# Versión de proyecto: 10 corridas + gráficas + reportes
# ============================================================

PERFIL = {
    "objetivo": "hipertrofia",
    "nivel": "principiante",
    "dias": 4,
    "ejercicios_por_dia": 4,
    "max_minutos_sesion": 65,
    "equipo_disponible": {
        "barra", "banco", "mancuernas", "polea", "maquina", "peso_corporal"
    },
    "restricciones": {
        "evitar_carga_lumbar_alta": True,
    },
}

EXERCISES = [
    {"id": 0, "name": "Press banca plano", "groups": {"pecho": 3, "triceps": 1, "hombro": 1},
     "type": "base", "technique": 3, "fatigue": 4, "efficiency": 5, "safety": 3,
     "base_minutes": 3.0, "equipment": {"barra", "banco"}, "lumbar_load": 2},
    {"id": 1, "name": "Press inclinado con mancuernas", "groups": {"pecho": 3, "triceps": 1, "hombro": 1},
     "type": "base", "technique": 2, "fatigue": 3, "efficiency": 4, "safety": 4,
     "base_minutes": 3.0, "equipment": {"mancuernas", "banco"}, "lumbar_load": 1},
    {"id": 2, "name": "Aperturas en polea", "groups": {"pecho": 2},
     "type": "complementario", "technique": 1, "fatigue": 2, "efficiency": 3, "safety": 4,
     "base_minutes": 2.0, "equipment": {"polea"}, "lumbar_load": 1},
    {"id": 3, "name": "Press de pecho en máquina", "groups": {"pecho": 3, "triceps": 1},
     "type": "base", "technique": 1, "fatigue": 3, "efficiency": 4, "safety": 5,
     "base_minutes": 2.5, "equipment": {"maquina"}, "lumbar_load": 1},
    {"id": 4, "name": "Jalón al pecho", "groups": {"espalda": 3, "biceps": 1},
     "type": "base", "technique": 2, "fatigue": 3, "efficiency": 4, "safety": 4,
     "base_minutes": 2.5, "equipment": {"polea"}, "lumbar_load": 1},
    {"id": 5, "name": "Remo sentado en polea", "groups": {"espalda": 3, "biceps": 1},
     "type": "base", "technique": 2, "fatigue": 3, "efficiency": 4, "safety": 4,
     "base_minutes": 2.5, "equipment": {"polea"}, "lumbar_load": 2},
    {"id": 6, "name": "Remo con mancuerna", "groups": {"espalda": 3, "biceps": 1},
     "type": "base", "technique": 2, "fatigue": 3, "efficiency": 4, "safety": 4,
     "base_minutes": 2.5, "equipment": {"mancuernas", "banco"}, "lumbar_load": 2},
    {"id": 7, "name": "Dominadas asistidas", "groups": {"espalda": 3, "biceps": 1},
     "type": "base", "technique": 3, "fatigue": 4, "efficiency": 5, "safety": 3,
     "base_minutes": 3.0, "equipment": {"maquina"}, "lumbar_load": 1},
    {"id": 8, "name": "Prensa de pierna", "groups": {"pierna": 4},
     "type": "base", "technique": 2, "fatigue": 4, "efficiency": 5, "safety": 4,
     "base_minutes": 3.0, "equipment": {"maquina"}, "lumbar_load": 2},
    {"id": 9, "name": "Sentadilla goblet", "groups": {"pierna": 3, "core": 1},
     "type": "base", "technique": 2, "fatigue": 3, "efficiency": 4, "safety": 4,
     "base_minutes": 3.0, "equipment": {"mancuernas"}, "lumbar_load": 2},
    {"id": 10, "name": "Curl femoral", "groups": {"pierna": 2},
     "type": "complementario", "technique": 1, "fatigue": 2, "efficiency": 3, "safety": 5,
     "base_minutes": 2.0, "equipment": {"maquina"}, "lumbar_load": 1},
    {"id": 11, "name": "Extensión de cuadriceps", "groups": {"pierna": 2},
     "type": "complementario", "technique": 1, "fatigue": 2, "efficiency": 3, "safety": 4,
     "base_minutes": 2.0, "equipment": {"maquina"}, "lumbar_load": 1},
    {"id": 12, "name": "Hip thrust en máquina", "groups": {"pierna": 2, "core": 1},
     "type": "base", "technique": 2, "fatigue": 3, "efficiency": 4, "safety": 4,
     "base_minutes": 3.0, "equipment": {"maquina"}, "lumbar_load": 2},
    {"id": 13, "name": "Zancadas caminando", "groups": {"pierna": 3, "core": 1},
     "type": "base", "technique": 3, "fatigue": 4, "efficiency": 4, "safety": 3,
     "base_minutes": 3.0, "equipment": {"mancuernas"}, "lumbar_load": 2},
    {"id": 14, "name": "Peso muerto rumano", "groups": {"pierna": 3, "espalda": 1},
     "type": "base", "technique": 4, "fatigue": 5, "efficiency": 5, "safety": 2,
     "base_minutes": 3.0, "equipment": {"barra"}, "lumbar_load": 5},
    {"id": 15, "name": "Press de hombro en máquina", "groups": {"hombro": 3, "triceps": 1},
     "type": "base", "technique": 2, "fatigue": 3, "efficiency": 4, "safety": 4,
     "base_minutes": 2.5, "equipment": {"maquina"}, "lumbar_load": 1},
    {"id": 16, "name": "Elevaciones laterales", "groups": {"hombro": 2},
     "type": "complementario", "technique": 1, "fatigue": 1, "efficiency": 3, "safety": 5,
     "base_minutes": 1.5, "equipment": {"mancuernas"}, "lumbar_load": 1},
    {"id": 17, "name": "Face pull", "groups": {"hombro": 2, "espalda": 1},
     "type": "complementario", "technique": 1, "fatigue": 1, "efficiency": 3, "safety": 5,
     "base_minutes": 1.5, "equipment": {"polea"}, "lumbar_load": 1},
    {"id": 18, "name": "Curl de bíceps con mancuerna", "groups": {"biceps": 2},
     "type": "complementario", "technique": 1, "fatigue": 1, "efficiency": 3, "safety": 5,
     "base_minutes": 1.5, "equipment": {"mancuernas"}, "lumbar_load": 1},
    {"id": 19, "name": "Curl martillo", "groups": {"biceps": 2},
     "type": "complementario", "technique": 1, "fatigue": 1, "efficiency": 3, "safety": 5,
     "base_minutes": 1.5, "equipment": {"mancuernas"}, "lumbar_load": 1},
    {"id": 20, "name": "Jalón de tríceps con cuerda", "groups": {"triceps": 2},
     "type": "complementario", "technique": 1, "fatigue": 1, "efficiency": 3, "safety": 5,
     "base_minutes": 1.5, "equipment": {"polea"}, "lumbar_load": 1},
    {"id": 21, "name": "Fondos asistidos en máquina", "groups": {"triceps": 2, "pecho": 1},
     "type": "base", "technique": 3, "fatigue": 3, "efficiency": 4, "safety": 3,
     "base_minutes": 2.5, "equipment": {"maquina"}, "lumbar_load": 1},
    {"id": 22, "name": "Plancha", "groups": {"core": 2},
     "type": "complementario", "technique": 1, "fatigue": 1, "efficiency": 3, "safety": 5,
     "base_minutes": 1.0, "equipment": {"peso_corporal"}, "lumbar_load": 1},
    {"id": 23, "name": "Crunch en polea", "groups": {"core": 2},
     "type": "complementario", "technique": 1, "fatigue": 1, "efficiency": 3, "safety": 4,
     "base_minutes": 1.5, "equipment": {"polea"}, "lumbar_load": 1},
    {"id": 24, "name": "Press declinado en máquina", "groups": {"pecho": 3, "triceps": 1},
     "type": "base", "technique": 1, "fatigue": 3, "efficiency": 4, "safety": 5,
     "base_minutes": 2.5, "equipment": {"maquina"}, "lumbar_load": 1},
    {"id": 25, "name": "Pullover en polea", "groups": {"espalda": 2, "pecho": 1},
     "type": "complementario", "technique": 1, "fatigue": 2, "efficiency": 3, "safety": 4,
     "base_minutes": 2.0, "equipment": {"polea"}, "lumbar_load": 1},
    {"id": 26, "name": "Sentadilla búlgara", "groups": {"pierna": 3, "core": 1},
     "type": "base", "technique": 3, "fatigue": 4, "efficiency": 4, "safety": 3,
     "base_minutes": 3.0, "equipment": {"mancuernas", "banco"}, "lumbar_load": 2},
    {"id": 27, "name": "Elevación de pantorrilla en máquina", "groups": {"pierna": 2},
     "type": "complementario", "technique": 1, "fatigue": 1, "efficiency": 3, "safety": 5,
     "base_minutes": 1.5, "equipment": {"maquina"}, "lumbar_load": 1},
    {"id": 28, "name": "Pájaros con mancuerna", "groups": {"hombro": 2, "espalda": 1},
     "type": "complementario", "technique": 1, "fatigue": 1, "efficiency": 3, "safety": 5,
     "base_minutes": 1.5, "equipment": {"mancuernas"}, "lumbar_load": 1},
    {"id": 29, "name": "Curl de bíceps en polea", "groups": {"biceps": 2},
     "type": "complementario", "technique": 1, "fatigue": 1, "efficiency": 3, "safety": 5,
     "base_minutes": 1.5, "equipment": {"polea"}, "lumbar_load": 1},
    {"id": 30, "name": "Extensión de tríceps sobre cabeza", "groups": {"triceps": 2},
     "type": "complementario", "technique": 1, "fatigue": 1, "efficiency": 3, "safety": 4,
     "base_minutes": 1.5, "equipment": {"polea"}, "lumbar_load": 1},
    {"id": 31, "name": "Elevación de piernas", "groups": {"core": 2},
     "type": "complementario", "technique": 1, "fatigue": 2, "efficiency": 3, "safety": 4,
     "base_minutes": 1.5, "equipment": {"peso_corporal"}, "lumbar_load": 1},
]

EXERCISE_COUNT = len(EXERCISES)

TARGET_WEEKLY_VOLUME = {
    "pecho": 30,
    "espalda": 30,
    "pierna": 36,
    "hombro": 20,
    "biceps": 16,
    "triceps": 16,
    "core": 14,
}

BITS_EXERCISE = 5
BITS_SERIES = 2
BITS_REPS = 2
BITS_REST = 2
BITS_PER_SLOT = BITS_EXERCISE + BITS_SERIES + BITS_REPS + BITS_REST
TOTAL_SLOTS = PERFIL["dias"] * PERFIL["ejercicios_por_dia"]
CHROMOSOME_LENGTH = TOTAL_SLOTS * BITS_PER_SLOT

SERIES_OPTIONS = [2, 3, 4, 5]
REPS_OPTIONS = [(6, 8), (8, 10), (10, 12), (12, 15)]
REST_OPTIONS = [45, 60, 90, 120]


# ======================== UTILIDADES ========================
def bits_to_int(bits):
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def init_population(n, rng):
    return rng.integers(0, 2, size=(n, CHROMOSOME_LENGTH), dtype=np.uint8)


def rep_midpoint(rep_range):
    return 0.5 * (rep_range[0] + rep_range[1])


def rep_factor(rep_range):
    midpoint = rep_midpoint(rep_range)
    if 8 <= midpoint <= 12:
        return 1.15
    if 6 <= midpoint < 8:
        return 1.0
    return 0.95


def format_reps(rep_range):
    return f"{rep_range[0]}-{rep_range[1]}"


# ======================== DECODIFICACIÓN ========================
def decode_slot(slot_bits):
    p0 = 0
    p1 = BITS_EXERCISE
    p2 = p1 + BITS_SERIES
    p3 = p2 + BITS_REPS
    p4 = p3 + BITS_REST

    ex_raw = bits_to_int(slot_bits[p0:p1])
    series_raw = bits_to_int(slot_bits[p1:p2])
    reps_raw = bits_to_int(slot_bits[p2:p3])
    rest_raw = bits_to_int(slot_bits[p3:p4])

    ex_id = ex_raw % EXERCISE_COUNT

    return {
        "exercise_id": ex_id,
        "exercise_raw": ex_raw,
        "series": SERIES_OPTIONS[series_raw],
        "reps": REPS_OPTIONS[reps_raw],
        "rest": REST_OPTIONS[rest_raw],
    }


def decode_chromosome(chrom):
    routine = []
    idx = 0
    for _ in range(PERFIL["dias"]):
        day = []
        for _ in range(PERFIL["ejercicios_por_dia"]):
            slot = decode_slot(chrom[idx: idx + BITS_PER_SLOT])
            day.append(slot)
            idx += BITS_PER_SLOT
        routine.append(day)
    return routine


# ======================== EVALUACIÓN ========================
def score_exercise(ex, perfil, slot):
    score = 0.0
    score += 3.0 * ex["efficiency"]
    score += 2.0 * ex["safety"]
    if perfil["nivel"] == "principiante":
        score += 1.2 * (6 - ex["technique"])
    else:
        score += 0.6 * (6 - ex["technique"])

    if perfil["objetivo"] == "hipertrofia":
        score += 2.0 if ex["type"] == "base" else 1.0
        score += 2.0 * rep_factor(slot["reps"])

    if slot["series"] == 4:
        score += 2.5
    elif slot["series"] == 3:
        score += 2.0
    elif slot["series"] == 5:
        score += 1.0
    else:
        score += 0.5

    if slot["rest"] in (60, 90):
        score += 1.0
    elif slot["rest"] == 45:
        score += 0.3
    else:
        score += 0.5

    return score


def estimate_slot_minutes(ex, slot):
    avg_rep_time_sec = 4.0
    set_duration_min = (rep_midpoint(slot["reps"]) * avg_rep_time_sec) / 60.0
    rest_total_min = (slot["series"] - 1) * (slot["rest"] / 60.0)
    work_total_min = slot["series"] * set_duration_min
    return ex["base_minutes"] + work_total_min + rest_total_min


def daily_main_groups(day):
    main = []
    for slot in day:
        ex = EXERCISES[slot["exercise_id"]]
        main_group = max(ex["groups"], key=ex["groups"].get)
        main.append(main_group)
    return main


def evaluate_chromosome(chrom, perfil):
    routine = decode_chromosome(chrom)

    fitness = 0.0
    penalty = 0.0
    weekly_volume = {g: 0.0 for g in TARGET_WEEKLY_VOLUME}
    day_group_loads = []
    used_ids = []

    for day in routine:
        minutes_day = 0.0
        base_count = 0
        seen_today = set()
        group_load = {g: 0.0 for g in TARGET_WEEKLY_VOLUME}

        for slot in day:
            ex = EXERCISES[slot["exercise_id"]]
            used_ids.append(ex["id"])
            minutes_slot = estimate_slot_minutes(ex, slot)
            minutes_day += minutes_slot

            fitness += score_exercise(ex, perfil, slot)

            if ex["type"] == "base":
                base_count += 1

            if ex["id"] in seen_today:
                penalty += 10.0
            seen_today.add(ex["id"])

            if not ex["equipment"].issubset(perfil["equipo_disponible"]):
                penalty += 25.0

            if perfil["restricciones"]["evitar_carga_lumbar_alta"] and ex["lumbar_load"] >= 4:
                penalty += 22.0

            volume_multiplier = slot["series"] * rep_factor(slot["reps"])
            for g, w in ex["groups"].items():
                if g in weekly_volume:
                    add = w * volume_multiplier
                    weekly_volume[g] += add
                    group_load[g] += add * ex["fatigue"]

        if base_count < 2:
            penalty += 8.0

        if minutes_day > perfil["max_minutos_sesion"]:
            penalty += 1.8 * (minutes_day - perfil["max_minutos_sesion"])
        elif minutes_day < 35:
            penalty += 0.8 * (35 - minutes_day)

        main_groups = daily_main_groups(day)
        group_counter = Counter(main_groups)
        if max(group_counter.values()) >= 4:
            penalty += 6.0

        day_group_loads.append(group_load)

    covered = 0
    for group, target in TARGET_WEEKLY_VOLUME.items():
        v = weekly_volume[group]
        if v > 0:
            covered += 1
        ratio = v / target if target > 0 else 1.0
        closeness = max(0.0, 1.0 - abs(ratio - 1.0))
        fitness += 24.0 * closeness

        if ratio < 0.5:
            penalty += 12.0 * (0.5 - ratio)
        elif ratio > 1.6:
            penalty += 12.0 * (ratio - 1.6)

    fitness += 2.0 * covered

    unique_ex = len(set(used_ids))
    fitness += 1.2 * unique_ex

    freq = Counter(used_ids)
    for _, count in freq.items():
        if count > 2:
            penalty += 4.0 * (count - 2)

    for d in range(len(day_group_loads) - 1):
        for g in TARGET_WEEKLY_VOLUME:
            if day_group_loads[d][g] >= 22 and day_group_loads[d + 1][g] >= 22:
                penalty += 7.0

    return fitness - penalty


def evaluate_population(pop, perfil):
    return np.array([evaluate_chromosome(ind, perfil) for ind in pop], dtype=float)


# ======================== OPERADORES ========================
def tournament_selection(pop, fit, rng, k=3):
    n = len(pop)
    selected = np.empty_like(pop)
    for i in range(n):
        idx = rng.integers(0, n, size=k)
        winner = idx[np.argmax(fit[idx])]
        selected[i] = pop[winner]
    return selected


def two_point_crossover(parent1, parent2, rng):
    length = len(parent1)
    c1, c2 = sorted(rng.choice(np.arange(1, length), size=2, replace=False))
    child1 = parent1.copy()
    child2 = parent2.copy()
    child1[c1:c2] = parent2[c1:c2]
    child2[c1:c2] = parent1[c1:c2]
    return child1, child2


def mutate_bitflip(chrom, rng, pm=0.01):
    child = chrom.copy()
    mask = rng.random(len(child)) < pm
    child[mask] = 1 - child[mask]
    return child, int(np.sum(mask))


# ======================== AG ========================
def run_ga(pop_size=100, generations=100, pc=0.90, pm=0.012, elitism=True, seed=2025, run_label=None, verbose=True):
    rng = np.random.default_rng(seed)
    pop = init_population(pop_size, rng)
    fit = evaluate_population(pop, PERFIL)

    history = {
        "best": [],
        "worst": [],
        "mean": [],
        "std": [],
        "crossovers": [],
        "mutations": [],
    }

    best_global = pop[int(np.argmax(fit))].copy()
    best_global_fit = float(np.max(fit))

    for gen in range(generations):
        current_best = float(np.max(fit))
        current_worst = float(np.min(fit))
        current_mean = float(np.mean(fit))
        current_std = float(np.std(fit))

        parents = tournament_selection(pop, fit, rng, k=3)
        new_pop = np.empty_like(pop)
        crossover_count = 0
        mutation_count = 0

        for i in range(0, pop_size, 2):
            p1 = parents[i]
            p2 = parents[i + 1] if i + 1 < pop_size else parents[0]

            if rng.random() < pc:
                c1, c2 = two_point_crossover(p1, p2, rng)
                crossover_count += 1
            else:
                c1, c2 = p1.copy(), p2.copy()

            c1, m1 = mutate_bitflip(c1, rng, pm)
            c2, m2 = mutate_bitflip(c2, rng, pm)
            mutation_count += m1 + m2

            new_pop[i] = c1
            if i + 1 < pop_size:
                new_pop[i + 1] = c2

        history["best"].append(current_best)
        history["worst"].append(current_worst)
        history["mean"].append(current_mean)
        history["std"].append(current_std)
        history["crossovers"].append(crossover_count)
        history["mutations"].append(mutation_count)

        if verbose:
            prefix = f"[Corrida {run_label}] " if run_label is not None else ""
            print(
                f"{prefix}Gen {gen + 1:03d} | best={current_best:8.4f} | "
                f"worst={current_worst:8.4f} | mean={current_mean:8.4f} | std={current_std:7.4f} | "
                f"cross={crossover_count:3d} | mut={mutation_count:4d}"
            )

        if elitism:
            new_fit = evaluate_population(new_pop, PERFIL)
            worst_idx = int(np.argmin(new_fit))
            new_pop[worst_idx] = best_global.copy()

        pop = new_pop
        fit = evaluate_population(pop, PERFIL)

        gen_best_idx = int(np.argmax(fit))
        if fit[gen_best_idx] > best_global_fit:
            best_global_fit = float(fit[gen_best_idx])
            best_global = pop[gen_best_idx].copy()

    return best_global, best_global_fit, history


# ======================== RESÚMENES ========================
def summarize_routine_data(chrom):
    routine = decode_chromosome(chrom)
    weekly_volume = {g: 0.0 for g in TARGET_WEEKLY_VOLUME}
    total_week_minutes = 0.0
    per_day_minutes = []

    for day in routine:
        day_minutes = 0.0
        for slot in day:
            ex = EXERCISES[slot["exercise_id"]]
            day_minutes += estimate_slot_minutes(ex, slot)
            mult = slot["series"] * rep_factor(slot["reps"])
            for g, w in ex["groups"].items():
                if g in weekly_volume:
                    weekly_volume[g] += w * mult
        per_day_minutes.append(day_minutes)
        total_week_minutes += day_minutes

    return {
        "routine": routine,
        "weekly_volume": weekly_volume,
        "total_week_minutes": total_week_minutes,
        "per_day_minutes": per_day_minutes,
        "fitness": evaluate_chromosome(chrom, PERFIL),
    }


def routine_to_text(chrom):
    data = summarize_routine_data(chrom)
    routine = data["routine"]
    lines = []
    lines.append("========== MEJOR RUTINA ENCONTRADA ==========")
    lines.append(f"Fitness final: {data['fitness']:.4f}")
    lines.append("")

    for day_idx, day in enumerate(routine, start=1):
        lines.append(f"DÍA {day_idx}")
        day_minutes = 0.0
        for slot in day:
            ex = EXERCISES[slot['exercise_id']]
            slot_minutes = estimate_slot_minutes(ex, slot)
            day_minutes += slot_minutes
            lines.append(
                f"  - {ex['name']:<30} | {slot['series']} series | {format_reps(slot['reps'])} reps | "
                f"descanso {slot['rest']} s | {slot_minutes:.1f} min"
            )
        lines.append(f"  Tiempo estimado del día: {day_minutes:.1f} min")
        lines.append("")

    lines.append(f"Tiempo estimado total semanal: {data['total_week_minutes']:.1f} min")
    lines.append("")
    lines.append("------ RESUMEN DE VOLUMEN SEMANAL ------")
    for g, target in TARGET_WEEKLY_VOLUME.items():
        lines.append(f"{g:8s} -> {data['weekly_volume'][g]:6.1f} / objetivo {target}")
    return "\n".join(lines)


# ======================== GRÁFICAS ========================
def save_single_run_plot(history, run_index, output_dir):
    gens = np.arange(1, len(history["best"]) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(gens, history["best"], label="Fitness máximo")
    plt.plot(gens, history["mean"], label="Fitness promedio")
    plt.plot(gens, history["std"], label="Desv. estándar")
    plt.xlabel("Generación")
    plt.ylabel("Fitness")
    plt.title(f"Corrida {run_index}: evolución del fitness")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    path = os.path.join(output_dir, f"corrida_{run_index:02d}.png")
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def save_overlay_best_plot(histories, output_dir):
    plt.figure(figsize=(10, 5))
    for i, history in enumerate(histories, start=1):
        gens = np.arange(1, len(history["best"]) + 1)
        plt.plot(gens, history["best"], label=f"Corrida {i}")
    plt.xlabel("Generación")
    plt.ylabel("Fitness máximo")
    plt.title("10 corridas: mejor fitness por generación")
    plt.grid(True)
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    path = os.path.join(output_dir, "comparativa_best_10_corridas.png")
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def save_average_plot(histories, output_dir):
    best_mat = np.array([h["best"] for h in histories], dtype=float)
    mean_mat = np.array([h["mean"] for h in histories], dtype=float)
    std_mat = np.array([h["std"] for h in histories], dtype=float)
    gens = np.arange(1, best_mat.shape[1] + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(gens, best_mat.mean(axis=0), label="Promedio fitness máximo")
    plt.plot(gens, mean_mat.mean(axis=0), label="Promedio fitness medio")
    plt.plot(gens, std_mat.mean(axis=0), label="Promedio desv. estándar")
    plt.xlabel("Generación")
    plt.ylabel("Fitness")
    plt.title("Promedio de las 10 corridas")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    path = os.path.join(output_dir, "promedio_10_corridas.png")
    plt.savefig(path, dpi=180)
    plt.close()
    return path


def save_final_fitness_plot(best_fitnesses, output_dir):
    runs = np.arange(1, len(best_fitnesses) + 1)
    plt.figure(figsize=(10, 5))
    plt.bar(runs, best_fitnesses)
    plt.xlabel("Corrida")
    plt.ylabel("Mejor fitness final")
    plt.title("Mejor fitness final por corrida")
    plt.grid(True, axis='y')
    plt.xticks(runs)
    plt.tight_layout()
    path = os.path.join(output_dir, "fitness_final_por_corrida.png")
    plt.savefig(path, dpi=180)
    plt.close()
    return path


# ======================== LOGS POR CORRIDA ========================
def save_run_log(result, output_dir):
    path = os.path.join(output_dir, f"corrida_{result['run']:02d}_detalle.txt")
    h = result["history"]
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"DETALLE DE LA CORRIDA {result['run']}\n")
        f.write("=" * 90 + "\n")
        f.write(f"Seed: {result['seed']}\n")
        f.write(f"Población: {result['params']['pop_size']}\n")
        f.write(f"Generaciones: {result['params']['generations']}\n")
        f.write(f"Pc: {result['params']['pc']}\n")
        f.write(f"Pm: {result['params']['pm']}\n")
        f.write(f"Elitismo: {result['params']['elitism']}\n\n")

        f.write("Gen |       Best |      Worst |       Mean |      Std | Cruzas | Mutaciones\n")
        f.write("-" * 90 + "\n")
        for i in range(len(h['best'])):
            f.write(
                f"{i + 1:3d} | {h['best'][i]:10.4f} | {h['worst'][i]:10.4f} | {h['mean'][i]:10.4f} | "
                f"{h['std'][i]:8.4f} | {h['crossovers'][i]:6d} | {h['mutations'][i]:10d}\n"
            )

        f.write("\nRESUMEN DE LA CORRIDA\n")
        f.write("-" * 90 + "\n")
        f.write(f"Mejor aptitud observada: {result['best_fitness']:.4f}\n")
        f.write(f"Peor aptitud observada: {min(h['worst']):.4f}\n")
        f.write(f"Aptitud final de la última generación: {result['last_gen_best']:.4f}\n")
        f.write(f"Promedio final: {h['mean'][-1]:.4f}\n")
        f.write(f"Desv. estándar final: {h['std'][-1]:.4f}\n")
        f.write(f"Cruzas totales: {sum(h['crossovers'])}\n")
        f.write(f"Mutaciones totales: {sum(h['mutations'])}\n")
        f.write(f"Tiempo semanal estimado: {result['summary']['total_week_minutes']:.1f} min\n\n")
        f.write(routine_to_text(result['chrom']))
        f.write("\n")
    return path


# ======================== EXPORTACIÓN ========================
def save_results_table(results, path):
    header = (
        "corrida,seed,best_fitness,fitness_generacion_final,"
        "minutos_semana,min_dia_1,min_dia_2,min_dia_3,min_dia_4\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for r in results:
            mins = r["summary"]["per_day_minutes"]
            f.write(
                f"{r['run']},{r['seed']},{r['best_fitness']:.6f},{r['last_gen_best']:.6f},"
                f"{r['summary']['total_week_minutes']:.2f},"
                f"{mins[0]:.2f},{mins[1]:.2f},{mins[2]:.2f},{mins[3]:.2f}\n"
            )


def save_summary_text(results, best_overall, output_dir, params):
    path = os.path.join(output_dir, "resumen_10_corridas.txt")
    fitnesses = np.array([r["best_fitness"] for r in results], dtype=float)

    with open(path, "w", encoding="utf-8") as f:
        f.write("ALGORITMO GENÉTICO BINARIO PARA RUTINA DE GIMNASIO\n")
        f.write("=" * 70 + "\n\n")
        f.write("Parámetros usados en las 10 corridas:\n")
        f.write(f"  Población: {params['pop_size']}\n")
        f.write(f"  Generaciones: {params['generations']}\n")
        f.write(f"  Prob. de cruza Pc: {params['pc']}\n")
        f.write(f"  Prob. de mutación Pm: {params['pm']}\n")
        f.write(f"  Elitismo: {params['elitism']}\n")
        f.write(f"  Longitud del cromosoma: {CHROMOSOME_LENGTH} bits\n\n")

        f.write("Resumen por corrida:\n")
        for r in results:
            f.write(
                f"  Corrida {r['run']:2d} | seed={r['seed']} | best_fitness={r['best_fitness']:.4f} | "
                f"minutos_semana={r['summary']['total_week_minutes']:.1f}\n"
            )

        f.write("\n")
        f.write(f"Mejor fitness: {fitnesses.max():.4f}\n")
        f.write(f"Peor fitness: {fitnesses.min():.4f}\n")
        f.write(f"Promedio fitness: {fitnesses.mean():.4f}\n")
        f.write(f"Desv. estándar fitness: {fitnesses.std():.4f}\n\n")

        f.write("MEJOR RUTINA GLOBAL\n")
        f.write("-" * 70 + "\n")
        f.write(routine_to_text(best_overall["chrom"]))
        f.write("\n")
    return path


# ======================== 10 CORRIDAS ========================
def run_10_experiments(num_runs=10, pop_size=50, generations=50, pc=0.90, pm=0.012,
                       elitism=True, base_seed=2025, output_dir=r"C:\Users\pnove\Documents\Tareas\Inteligencia Artificial\proyecto"):
    os.makedirs(output_dir, exist_ok=True)

    results = []
    histories = []
    best_overall = None

    for i in range(num_runs):
        seed = base_seed + i
        print("\n" + "=" * 90)
        print(f"INICIANDO CORRIDA {i + 1}/{num_runs} | seed={seed} | N={pop_size} | G={generations} | Pc={pc} | Pm={pm}")
        print("=" * 90)

        best_chrom, best_fit, history = run_ga(
            pop_size=pop_size,
            generations=generations,
            pc=pc,
            pm=pm,
            elitism=elitism,
            seed=seed,
            run_label=i + 1,
            verbose=True,
        )

        summary = summarize_routine_data(best_chrom)
        last_gen_best = history["best"][-1]
        results.append({
            "run": i + 1,
            "seed": seed,
            "chrom": best_chrom,
            "best_fitness": best_fit,
            "last_gen_best": last_gen_best,
            "history": history,
            "summary": summary,
            "params": {
                "pop_size": pop_size,
                "generations": generations,
                "pc": pc,
                "pm": pm,
                "elitism": elitism,
            },
        })

        print(f"\nRESUMEN CORRIDA {i + 1}")
        print(f"  Mejor aptitud observada: {best_fit:.4f}")
        print(f"  Peor aptitud observada:  {min(history['worst']):.4f}")
        print(f"  Aptitud final generación: {last_gen_best:.4f}")
        print(f"  Tiempo semanal estimado:  {summary['total_week_minutes']:.1f} min")
        print(f"  Aptitud mejor rutina recalculada: {summary['fitness']:.4f}")
        histories.append(history)

        if best_overall is None or best_fit > best_overall["fitness"]:
            best_overall = {
                "run": i + 1,
                "seed": seed,
                "fitness": best_fit,
                "chrom": best_chrom.copy(),
            }

        save_single_run_plot(history, i + 1, output_dir)

    overlay_path = save_overlay_best_plot(histories, output_dir)
    avg_path = save_average_plot(histories, output_dir)
    final_path = save_final_fitness_plot([r["best_fitness"] for r in results], output_dir)
    csv_path = os.path.join(output_dir, "resultados_10_corridas.csv")
    save_results_table(results, csv_path)
    summary_path = save_summary_text(results, best_overall, output_dir, {
        "pop_size": pop_size,
        "generations": generations,
        "pc": pc,
        "pm": pm,
        "elitism": elitism,
    })

    best_routine_path = os.path.join(output_dir, "mejor_rutina_global.txt")
    with open(best_routine_path, "w", encoding="utf-8") as f:
        f.write(routine_to_text(best_overall["chrom"]))

    return {
        "results": results,
        "best_overall": best_overall,
        "output_dir": output_dir,
        "overlay_plot": overlay_path,
        "average_plot": avg_path,
        "final_plot": final_path,
        "csv_path": csv_path,
        "summary_path": summary_path,
        "best_routine_path": best_routine_path,
    }


def main():
    print(r"Guardando resultados en: C:\Users\pnove\Documents\Tareas\Inteligencia Artificial\proyecto")
    report = run_10_experiments(
        num_runs=10,
        pop_size=50,
        generations=50,
        pc=0.90,
        pm=0.01,
        elitism=True,
        base_seed=2025,
        output_dir=r"C:\Users\pnove\Documents\Tareas\Inteligencia Artificial\proyecto"
    )


    print(f"Mejor corrida global: {report['best_overall']['run']} (seed={report['best_overall']['seed']})")
    print(f"Fitness global: {report['best_overall']['fitness']:.4f}")
    print("\n===== MEJOR RUTINA GLOBAL =====")
    print(routine_to_text(report['best_overall']['chrom']))


if __name__ == "__main__":
    main()
