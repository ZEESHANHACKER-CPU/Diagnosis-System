from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# =============================
# 1. Network Structure
# ============================= 
model = DiscreteBayesianNetwork([
    ('Disease', 'Fever'),
    ('Disease', 'Cough'),
    ('Disease', 'BreathDifficulty'),
    ('Disease', 'LossOfSmell')
])

# =============================
# 2. CPDs
# =============================
cpd_disease = TabularCPD(
    'Disease', 3,
    [[0.4], [0.35], [0.25]]
)

cpd_fever = TabularCPD(
    'Fever', 2,
    [[0.4, 0.1, 0.15],
     [0.6, 0.9, 0.85]],
    evidence=['Disease'], evidence_card=[3]
)

cpd_cough = TabularCPD(
    'Cough', 2,
    [[0.3, 0.2, 0.1],
     [0.7, 0.8, 0.9]],
    evidence=['Disease'], evidence_card=[3]
)

cpd_breath = TabularCPD(
    'BreathDifficulty', 2,
    [[0.85, 0.5, 0.2],
     [0.15, 0.5, 0.8]],
    evidence=['Disease'], evidence_card=[3]
)

cpd_smell = TabularCPD(
    'LossOfSmell', 2,
    [[0.95, 0.2, 0.9],
     [0.05, 0.8, 0.1]],
    evidence=['Disease'], evidence_card=[3]
)

model.add_cpds(cpd_disease, cpd_fever, cpd_cough, cpd_breath, cpd_smell)
assert model.check_model()

# =============================
# 3. Inference Engine
# =============================
inference = VariableElimination(model)

diseases = ['Flu', 'COVID-19', 'Pneumonia']

# =============================
# 4. Predefined Queries
# =============================
queries = [
    {'Fever': f, 'Cough': c, 'BreathDifficulty': b, 'LossOfSmell': s}
    for f in [0, 1] for c in [0, 1] for b in [0, 1] for s in [0, 1]
]

# =============================
# 5. Menu
# =============================
print("\n1. Run all 16 predefined queries")
print("2. Enter symptoms manually")
choice = int(input("Choose option (1/2): "))

# =============================
# Option 1: All Queries
# =============================
if choice == 1:
    for i, evidence in enumerate(queries, start=1):
        print(f"\n=== Query {i} ===")
        print("Evidence:", evidence)

        result = inference.query(['Disease'], evidence=evidence)
        for j, disease in enumerate(diseases):
            print(f"{disease}: {result.values[j]*100:.2f}%")

        print("Most Likely Disease:", diseases[result.values.argmax()])

# =============================
# Option 2: User Input
# =============================
elif choice == 2:
    print("\nEnter symptoms (0 = No, 1 = Yes)")

    evidence = {
        'Fever': int(input("Fever: ")),
        'Cough': int(input("Cough: ")),
        'BreathDifficulty': int(input("Breath Difficulty: ")),
        'LossOfSmell': int(input("Loss of Smell: "))
    }

    result = inference.query(['Disease'], evidence=evidence)

    print("\n=== Diagnosis Result ===")
    for i, disease in enumerate(diseases):
        print(f"{disease}: {result.values[i]*100:.2f}%")

    print("Most Likely Disease:", diseases[result.values.argmax()])

else:
    print("Invalid choice!")