import csv
from reasoner import (
    initial_scores,
    rank,
    recommend_test,
    explain_test_choice,
    explain_observed_result_against_top_hypotheses,
    update,
)

def get_rank_of_truth(ranking, truth):
    """
    Return the 1-based rank of the true disease.
    """
    for i, (disease_name, _) in enumerate(ranking, start=1):
        if disease_name == truth:
            return i
    return None


def run_phenotype_only(case, diseases):
    """
    Baseline 1:
    Use phenotypes only, no lab tests.
    """
    scores = initial_scores(case, diseases)
    ranking = rank(scores)

    return {
        "method": "phenotype_only",
        "ranking": ranking,
        "rank_of_truth": get_rank_of_truth(ranking, case.ground_truth_disease),
        "top1_correct": ranking[0][0] == case.ground_truth_disease,
        "num_tests_used": 0
    }


def run_all_tests(case, diseases):
    """
    Baseline 2:
    Reveal all available tests at once.

    This acts like an upper-bound comparison:
    what happens if the system gets all available lab information immediately?
    """
    scores = initial_scores(case, diseases)

    for test_name, lab in case.labs_observed.items():
        scores = update(scores, diseases, test_name, lab.pattern)

    ranking = rank(scores)

    return {
        "method": "all_tests",
        "ranking": ranking,
        "rank_of_truth": get_rank_of_truth(ranking, case.ground_truth_disease),
        "top1_correct": ranking[0][0] == case.ground_truth_disease,
        "num_tests_used": len(case.labs_observed)
    }


def run_stepwise(case, diseases, max_steps=10, stop_when_truth_reaches_top1=True):
    """
    Stepwise lab-aware reasoning.

    Workflow:
    1. Start from phenotype-only ranking
    2. Recommend one test
    3. Reveal observed result from the case dataset
    4. Update ranking
    5. Repeat

    """
    scores = initial_scores(case, diseases)
    used = set()
    available_tests = set(case.labs_observed.keys())

    history = []

    initial_ranking = rank(scores)

    if initial_ranking[0][0] == case.ground_truth_disease:
        tests_until_truth_top1 = 0
        if stop_when_truth_reaches_top1:
            return {
                "method": "stepwise",
                "ranking": initial_ranking,
                "rank_of_truth": 1,
                "top1_correct": True,
                "num_tests_used": 0,
                "tests_until_truth_top1": 0,
                "history": [],
            }
    else:
        tests_until_truth_top1 = None

    for i in range(max_steps):
        current_ranking = rank(scores)

        test = recommend_test(scores, diseases, used, available_tests)

        if not test:
            break

        choice_explanation = explain_test_choice(scores, diseases, test)

        observed_value = case.labs_observed[test].value
        observed_pattern = case.labs_observed[test].pattern

        comparison_explanation = explain_observed_result_against_top_hypotheses(
            scores, diseases, test, observed_pattern
        )

        scores = update(scores, diseases, test, observed_pattern)
        used.add(test)

        updated_ranking = rank(scores)

        history.append({
            "step": i + 1,
            "test": test,
            "observed_value": observed_value,
            "observed_pattern": observed_pattern,
            "choice_explanation": choice_explanation,
            "comparison_explanation": comparison_explanation,
            "ranking_after_step": updated_ranking
        })

        # Record the first moment the correct disease becomes top-1
        if tests_until_truth_top1 is None and updated_ranking[0][0] == case.ground_truth_disease:
            tests_until_truth_top1 = len(used)

        # Evaluation-only stopping rule
        if stop_when_truth_reaches_top1 and updated_ranking[0][0] == case.ground_truth_disease:
            break

    final_ranking = rank(scores)

    return {
        "method": "stepwise",
        "ranking": final_ranking,
        "rank_of_truth": get_rank_of_truth(final_ranking, case.ground_truth_disease),
        "top1_correct": final_ranking[0][0] == case.ground_truth_disease,
        "num_tests_used": len(used),
        "tests_until_truth_top1": tests_until_truth_top1,
        "history": history
    }


def run_all_experiments(cases, diseases):
    """
    Run all methods for every case.
    """
    all_results = []

    for case in cases:
        phenotype_result = run_phenotype_only(case, diseases)
        all_tests_result = run_all_tests(case, diseases)
        stepwise_result = run_stepwise(case, diseases)

        case_result = {
            "case_id": case.case_id,
            "ground_truth": case.ground_truth_disease,
            "phenotype_only": phenotype_result,
            "all_tests": all_tests_result,
            "stepwise": stepwise_result
        }

        all_results.append(case_result)

    return all_results


def export_case_results(results, output_csv="case_results.csv"):
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            "case_id",
            "ground_truth",
            "phenotype_only_rank_of_truth",
            "phenotype_only_top1_correct",
            "all_tests_rank_of_truth",
            "all_tests_top1_correct",
            "all_tests_num_tests_used",
            "stepwise_rank_of_truth",
            "stepwise_top1_correct",
            "stepwise_num_tests_used",
            "stepwise_tests_until_truth_top1"
        ])

        for r in results:
            writer.writerow([
                r["case_id"],
                r["ground_truth"],
                r["phenotype_only"]["rank_of_truth"],
                r["phenotype_only"]["top1_correct"],
                r["all_tests"]["rank_of_truth"],
                r["all_tests"]["top1_correct"],
                r["all_tests"]["num_tests_used"],
                r["stepwise"]["rank_of_truth"],
                r["stepwise"]["top1_correct"],
                r["stepwise"]["num_tests_used"],
                r["stepwise"]["tests_until_truth_top1"]
            ])


def export_step_history(results, output_csv="step_history.csv"):
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            "case_id",
            "step",
            "test",
            "observed_value",
            "observed_pattern",
            "choice_explanation",
            "comparison_explanation",
            "top_ranked_disease_after_step",
            "top_ranked_score_after_step"
        ])

        for r in results:
            for h in r["stepwise"]["history"]:
                top_disease, top_score = h["ranking_after_step"][0]
                writer.writerow([
                    r["case_id"],
                    h["step"],
                    h["test"],
                    h["observed_value"],
                    h["observed_pattern"],
                    h["choice_explanation"],
                    h["comparison_explanation"],
                    top_disease,
                    top_score
                ])


def export_summary(results, output_csv="summary_results.csv"):
    n = len(results)

    phenotype_top1 = sum(1 for r in results if r["phenotype_only"]["top1_correct"])
    all_tests_top1 = sum(1 for r in results if r["all_tests"]["top1_correct"])
    stepwise_top1 = sum(1 for r in results if r["stepwise"]["top1_correct"])

    avg_all_tests_used = sum(r["all_tests"]["num_tests_used"] for r in results) / n
    avg_stepwise_used = sum(r["stepwise"]["num_tests_used"] for r in results) / n

    stepwise_until_truth_values = [
        r["stepwise"]["tests_until_truth_top1"]
        for r in results
        if r["stepwise"]["tests_until_truth_top1"] is not None
    ]
    avg_stepwise_until_truth_top1 = sum(stepwise_until_truth_values) / len(stepwise_until_truth_values)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow(["metric", "value"])
        writer.writerow(["num_cases", n])
        writer.writerow(["phenotype_only_top1_accuracy", phenotype_top1 / n])
        writer.writerow(["all_tests_top1_accuracy", all_tests_top1 / n])
        writer.writerow(["stepwise_top1_accuracy", stepwise_top1 / n])
        writer.writerow(["avg_all_tests_used", avg_all_tests_used])
        writer.writerow(["avg_stepwise_tests_used", avg_stepwise_used])
        writer.writerow(["avg_stepwise_tests_until_truth_top1", avg_stepwise_until_truth_top1])


def print_readable_report(results):
    """
    Compact prototype report.
    Show:
    - disease legend once
    - score explanation once
    - phenotype-only + stepwise only
    Keep all-tests for CSV/summary
    """
    disease_alias = {
        "Ornithine Transcarbamylase (OTC) Deficiency": "OTC",
        "Primary Carnitine Deficiency (SLC22A5/OCTN2)": "PCD",
        "Glycogen Storage Disease Type IIIa (GSD IIIa)": "GSDIII",
        "Lysinuric Protein Intolerance (LPI; SLC7A7)": "LPI",
    }

    def short_name(name):
        return disease_alias.get(name, name)

    def format_ranking(ranking):
        lines = []
        for i, (name, score) in enumerate(ranking, start=1):
            lines.append(f"  {i}. {short_name(name)} ({score})")
        return "\n".join(lines)

    print("=" * 72)
    print("PROTOTYPE OVERVIEW")
    print("=" * 72)
    print("Disease legend:")
    for full, short in disease_alias.items():
        print(f"- {short} = {full}")

    print("\nShown methods:")
    print("- Phenotype-only: rank diseases from phenotype input only")
    print("- Stepwise: recommend one lab at a time and update ranking")
    print("- All-tests baseline is still computed, but only exported to CSV")

    print("\nScore meaning:")
    print("- typical phenotype match = +0.5")
    print("- discriminative phenotype match = +1.0")
    print("- unique matching lab result = strong positive evidence")
    print("- shared matching lab result = smaller positive evidence")
    print("- mismatching lab result = negative evidence")
    print("- primary tests count more than supporting tests")
    print("- scores are rule-based comparison values, not probabilities")

    print("\nCurrent limitations:")
    print("- small manually curated dataset")
    print("- possible overlap between KB and evaluation sources")
    print("- raw phenotype strings (no HPO yet)")
    print("- lab values simplified to high/low/normal")
    print("- tie-breaking depends on disease order")
    print("- stopping rule uses ground truth (evaluation only)")
    print("=" * 72)

    for r in results:
        print(f"\nCASE: {r['case_id']} | Truth: {short_name(r['ground_truth'])}")

        print("Phenotype-only:")
        print(format_ranking(r["phenotype_only"]["ranking"]))

        print("Stepwise:")
        print(format_ranking(r["stepwise"]["ranking"]))

        tests_needed = r["stepwise"]["tests_until_truth_top1"]
        print(f"Tests until truth reaches rank 1: {tests_needed}")

        if r["stepwise"]["history"]:
            print("Step summary:")
            for h in r["stepwise"]["history"]:
                top_after = short_name(h["ranking_after_step"][0][0])

                # shorter explanation line
                reason = h["choice_explanation"]
                reason = reason.replace("Test '", "")
                reason = reason.replace("' selected because ", ": ")
                reason = reason.replace("it helps differentiate the current top hypotheses: ", "")
                reason = reason.replace("it is specifically modeled for ", "")
                reason = reason.replace(" and not for ", " vs ")
                reason = reason.replace(".", "")

                print(
                    f"  Step {h['step']}: {h['test']} -> {h['observed_pattern']} | "
                    f"{top_after} now rank 1"
                )
                print(f"    {reason}")
        else:
            print("  Correct disease is ranked first, so no additional tests needed.")