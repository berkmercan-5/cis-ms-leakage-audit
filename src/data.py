"""Data loading and preparation.

Only deterministic, row-wise recoding happens here. Anything that learns from
data (imputation, scaling) lives inside the model pipeline (src/pipeline.py).
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# --- Feature set definitions -------------------------
F_COMMON = [
    "age", "female", "ocb", "vep", "baep",
    "periventricular", "infratentorial", "spinal", "cortical_juxtacortical",
]
MX_EXTRA = [
    "schooling", "breastfeeding", "varicella", "llssep", "ulssep",
    "polysymptomatic", "onset_visual", "onset_sensory", "onset_motor", "onset_other",
]
LT_EXAM = [
    "fatigue", "general_weakness", "pain", "focal_symptoms", "cn",
    "cn_iii", "cn_iv", "cn_v", "cn_vi", "cn_viii",
    "pathological_reflexes", "babinski", "rossolimo", "muscle_strength",
    "reflex_asymmetry", "muscle_tone", "proprioception", "superficial_sensation",
    "coordination", "balance", "urinary_incontinence", "urine_retention", "vertigo",
]
LT_CSF = ["csf_protein_gl", "csf_pleocytosis", "csf_igg"]
F_MX_FULL = F_COMMON + MX_EXTRA
F_LT_FULL = F_COMMON + LT_EXAM + LT_CSF

# Variables kept aside for Experiment A only.
MX_LEAKY = ["edss_initial", "edss_final"]
LT_LEAKY = ["mri_specific_ms"]

CONTINUOUS = {"age", "schooling", "csf_protein_gl", "csf_pleocytosis", "csf_igg",
              "edss_initial", "edss_final"}

# Initial-symptom code -> (visual, sensory, motor, other), from the MX legend.
ONSET_MAP = {
    1: (1, 0, 0, 0), 2: (0, 1, 0, 0), 3: (0, 0, 1, 0), 4: (0, 0, 0, 1),
    5: (1, 1, 0, 0), 6: (1, 0, 1, 0), 7: (1, 0, 0, 1), 8: (0, 1, 1, 0),
    9: (0, 1, 0, 1), 10: (0, 0, 1, 1), 11: (1, 1, 1, 0), 12: (1, 1, 0, 1),
    13: (1, 0, 1, 1), 14: (0, 1, 1, 1), 15: (1, 1, 1, 1),
}


def load_mx() -> pd.DataFrame:
    """Mexican cohort, n = 273. Header in row 4; trailing legend rows dropped."""
    raw = pd.read_excel(RAW / "mx_data_base.xlsx", header=3)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw[pd.to_numeric(raw["Patient"], errors="coerce").notna()].copy()
    raw = raw.apply(pd.to_numeric, errors="coerce")

    d = pd.DataFrame(index=raw.index)
    d["y"] = (raw["group"] == 1).astype(int)          # 1 = CDMS
    d["age"] = raw["Age (y)"]
    d["female"] = (raw["Gender"] == 2).astype(float)  # 1 = male, 2 = female
    # Unknown codes -> NaN
    d["ocb"] = raw["Oligoclonal bands"].where(raw["Oligoclonal bands"].isin([0, 1]))
    d["vep"] = raw["VEP"]
    d["baep"] = raw["BAEP"]
    d["periventricular"] = raw["Periventricular MRI"]
    d["infratentorial"] = raw["Infratentorial MRI"]
    d["spinal"] = raw["Spinal cord MRI"]
    d["cortical_juxtacortical"] = raw["Cortical MRI"]
    d["schooling"] = raw["Schooling (y)"]
    d["breastfeeding"] = raw["Breastfeeding"].map({1: 1.0, 2: 0.0})   # 3 -> NaN
    d["varicella"] = raw["Varicella"].map({1: 1.0, 2: 0.0})           # 3 -> NaN
    d["llssep"] = raw["LLSSEP"]
    d["ulssep"] = raw["ULSSEP"]
    d["polysymptomatic"] = raw["Mono or polysymptomatic"].map({1: 0.0, 2: 1.0})  # 3 -> NaN
    onset = raw["initial symptom"].map(ONSET_MAP)
    for i, name in enumerate(["onset_visual", "onset_sensory", "onset_motor", "onset_other"]):
        d[name] = onset.map(lambda t, i=i: np.nan if not isinstance(t, tuple) else float(t[i]))
    d["edss_initial"] = raw["initial EDSS"]
    d["edss_final"] = raw["final EDSS"]
    d["cohort"] = "MX"
    return d.reset_index(drop=True)


def load_lt() -> pd.DataFrame:
    """Lithuanian cohort, n = 138. Trailing totals row dropped."""
    raw = pd.read_excel(RAW / "lt_database.xlsx", header=0)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw.replace(r"^\s*$", np.nan, regex=True)
    raw = raw[pd.to_numeric(raw["Nr"], errors="coerce").notna()].copy()
    raw = raw.apply(pd.to_numeric, errors="coerce")

    d = pd.DataFrame(index=raw.index)
    d["y"] = raw["MS"].astype(int)
    d["age"] = raw["Age"]
    d["female"] = 1.0 - raw["Sex"]  # 1 = male; checked against Balnytė et al. 2022 (92 women)
    d["ocb"] = raw["OGB + in CSF"]
    d["vep"] = raw["VEP +"]
    d["baep"] = raw["BAEP +"]
    d["periventricular"] = raw["Periventricular"]
    d["infratentorial"] = raw["MRI lesion localisation: infratentorally"]
    d["spinal"] = raw["MRI spinal lesions"]
    d["cortical_juxtacortical"] = raw["Juxtacortical"]
    exam_src = [
        "Fatigue", "General weakness", "Pain", "Focal symptoms", "CN",
        "3", "4", "5", "6", "8",
        "Pathological reflexes", "Babinski's", "Rossolimo", "Muscle strength",
        "Reflex asymmetry", "Muscle tone abnormalities", "Proprioception",
        "Superficial sensation", "Coordination", "Balance",
        "Urinary incontinence", "Urine retention", "Vertigo",
    ]
    for src, dst in zip(exam_src, LT_EXAM):
        d[dst] = raw[src]
    d["csf_protein_gl"] = raw["Increased protein (g/l)"]
    d["csf_pleocytosis"] = raw["Pleocytosis.1"]
    d["csf_igg"] = raw["IgG levels in CSF"]
    d["mri_specific_ms"] = raw["MRI lesions specific to MS"]
    d["cohort"] = "LT"
    return d.reset_index(drop=True)


def load(cohort: str) -> pd.DataFrame:
    return {"MX": load_mx, "LT": load_lt}[cohort]()
