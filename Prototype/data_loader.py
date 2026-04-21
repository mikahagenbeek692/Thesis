from dataclasses import dataclass
from typing import Dict, List
import json
import re


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s\-\+\/]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


@dataclass
class LabRule:
    test_name: str
    expected_pattern: str
    role: str
    test_stage: str = "disease_specific"


@dataclass
class Disease:
    disease_id: str
    disease_name: str
    typical_phenotypes_raw: List[str]
    discriminative_phenotypes_raw: List[str]
    recommended_lab_tests: List[LabRule]


@dataclass
class ObservedLab:
    value: str
    pattern: str


@dataclass
class PatientCase:
    case_id: str
    ground_truth_disease: str
    phenotypes_raw: List[str]
    labs_observed: Dict[str, ObservedLab]


def load_kb(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    diseases = []
    for d in data["diseases"]:
        rules = []
        for r in d["recommended_lab_tests"]:
            rules.append(
                LabRule(
                    test_name=r["test_name"],
                    expected_pattern=r["expected_pattern"],
                    role=r.get("role", "supporting"),
                    test_stage=r.get("test_stage", "disease_specific"),
                )
            )

        diseases.append(
            Disease(
                d["disease_id"],
                d["disease_name"],
                d["typical_phenotypes_raw"],
                d["discriminative_phenotypes_raw"],
                rules,
            )
        )
    return diseases


def load_cases(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cases = []
    for c in data["cases"]:
        labs = {
            k: ObservedLab(**v)
            for k, v in c["labs_observed"].items()
        }
        cases.append(
            PatientCase(
                c["case_id"],
                c["ground_truth_disease"],
                c["phenotypes_raw"],
                labs,
            )
        )
    return cases
