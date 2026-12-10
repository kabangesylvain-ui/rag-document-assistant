import os
import pandas as pd
import matplotlib.pyplot as plt
from fpdf import FPDF

# --- 1. Données d'évaluation (déjà calculées lors de l'évaluation précédente) ---
results = [
    {"Regime": "Texte -> Texte", "Requetes": 2, "Recall@10": 1.000, "MRR": 0.750, "nDCG@10": 0.815},
    {"Regime": "Texte -> Image", "Requetes": 1, "Recall@10": 1.000, "MRR": 1.000, "nDCG@10": 1.000},
]

df = pd.DataFrame(results)

# --- 2. Génération du graphique ---
plt.figure(figsize=(10, 5))
plt.bar(df["Regime"], df["nDCG@10"], color=['#1f77b4', '#ff7f0e', '#2ca02c'])
plt.title("Performance par régime (nDCG@10)")
plt.ylabel("nDCG@10")
plt.ylim(0, 1.1)
for i, v in enumerate(df["nDCG@10"]):
    plt.text(i, v + 0.02, str(v), ha='center', fontweight='bold')
plt.tight_layout()

os.makedirs("data/benchmarks", exist_ok=True)
plt.savefig("data/benchmarks/graphique.png", dpi=150)
plt.close()

# --- 3. Génération du PDF ---
class PDF(FPDF):
    def header(self):
        self.set_font("Arial", "B", 16)
        self.cell(0, 10, "Rapport d'evaluation - PFE-434 RAG Multimodal", 0, 1, "C")
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("Arial", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", 0, 0, "C")

pdf = PDF()
pdf.add_page()

# Titre
pdf.set_font("Arial", "B", 14)
pdf.cell(0, 10, "1. Resultats de l'evaluation", 0, 1)
pdf.ln(5)

# Tableau des résultats
pdf.set_font("Arial", "B", 10)
pdf.set_fill_color(200, 220, 255)
pdf.cell(40, 10, "Regime", 1, 0, "C", True)
pdf.cell(20, 10, "Req.", 1, 0, "C", True)
pdf.cell(30, 10, "Recall@10", 1, 0, "C", True)
pdf.cell(30, 10, "MRR", 1, 0, "C", True)
pdf.cell(30, 10, "nDCG@10", 1, 1, "C", True)

pdf.set_font("Arial", "", 10)
for _, row in df.iterrows():
    pdf.cell(40, 10, str(row["Regime"]), 1, 0, "C")
    pdf.cell(20, 10, str(row["Requetes"]), 1, 0, "C")
    pdf.cell(30, 10, str(row["Recall@10"]), 1, 0, "C")
    pdf.cell(30, 10, str(row["MRR"]), 1, 0, "C")
    pdf.cell(30, 10, str(row["nDCG@10"]), 1, 1, "C")

pdf.ln(10)

# Graphique
pdf.set_font("Arial", "B", 14)
pdf.cell(0, 10, "2. Visualisation", 0, 1)
pdf.ln(5)
if os.path.exists("data/benchmarks/graphique.png"):
    pdf.image("data/benchmarks/graphique.png", x=10, w=180)

pdf.ln(10)
pdf.set_font("Arial", "I", 9)
pdf.multi_cell(0, 5, "Ce rapport a ete genere automatiquement par le systeme PFE-434. Les metriques sont calculees sur le jeu de reference annote.")

# Sauvegarde
pdf.output("data/benchmarks/rapport_evaluation.pdf")
print("Rapport PDF genere : data/benchmarks/rapport_evaluation.pdf")