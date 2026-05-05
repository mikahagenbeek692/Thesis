from dataclasses import dataclass
from typing import Dict, List, Optional
import json
import re


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s\-\+\/]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


@dataclass
class Phenotype:
    label: str
    hpo_id: Optional[str] = None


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
    typical_phenotypes: List[Phenotype]
    discriminative_phenotypes: List[Phenotype]
    recommended_lab_tests: List[LabRule]


@dataclass
class ObservedLab:
    value: str
    pattern: str


@dataclass
class PatientCase:
    case_id: str
    source_id: str
    ground_truth_disease: str
    phenotypes: List[Phenotype]
    labs_observed: Dict[str, ObservedLab]


def load_phenotypes(items):
    """
    Supports both new HPO-style format:
      {"label": "vomiting", "hpo_id": "HP:0002013"}

    and old string format:
      "vomiting"
    """
    phenotypes = []

    for item in items:
        if isinstance(item, str):
            phenotypes.append(Phenotype(label=item, hpo_id=None))
        else:
            phenotypes.append(
                Phenotype(
                    label=item["label"],
                    hpo_id=item.get("hpo_id")
                )
            )

    return phenotypes


def load_kb(path):
    with open(path, "r") as f:
        data = json.load(f)

    diseases = []
    for d in data["diseases"]:
        rules = [LabRule(**r) for r in d["recommended_lab_tests"]]

        diseases.append(
            Disease(
                disease_id=d["disease_id"],
                disease_name=d["disease_name"],
                typical_phenotypes=load_phenotypes(
                    d.get("typical_phenotypes", d.get("typical_phenotypes_raw", []))
                ),
                discriminative_phenotypes=load_phenotypes(
                    d.get("discriminative_phenotypes", d.get("discriminative_phenotypes_raw", []))
                ),
                recommended_lab_tests=rules
            )
        )

    return diseases


def load_cases(path):
    with open(path, "r") as f:
        data = json.load(f)

    cases = []
    for c in data["cases"]:
        labs = {
            k: ObservedLab(**v)
            for k, v in c["labs_observed"].items()
        }

        cases.append(
            PatientCase(
                case_id=c["case_id"],
                source_id=c.get("source_id", "unknown_source"),
                ground_truth_disease=c["ground_truth_disease"],
                phenotypes=load_phenotypes(
                    c.get("phenotypes", c.get("phenotypes_raw", []))
                ),
                labs_observed=labs
            )
        )

    return cases