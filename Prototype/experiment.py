import csv
from collections import defaultdict

from sqlalchemy import case
from reasoner import (
    initial_scores,
    rank,
    recommend_test,
    explain_test_choice,
    explain_observed_result_against_top_hypotheses,
    update,
    should_stop_stepwise,
    score_gap,
)

OUT_OF_SCOPE_SCORE_THRESHOLD = 2.0

def group_cases_by_source(cases):
    grouped = defaultdict(list)
    for c in cases:
        grouped[c.source_id].append(c)
    return grouped

def run_source_split_evaluation(cases, diseases):
    """
    Evaluation over the final selected case set.
    Source IDs are preserved in exported results, but not printed as folds.
    """
    results = run_all_experiments(cases, diseases)

    for r in results:
        r["evaluation_source"] = getattr(
            next(c for c in cases if c.case_id == r["case_id"]),
            "source_id",
            ""
        )

    return results

    


def is_known_case(case, diseases):
    known_diseases = {d.disease_name for d in diseases}
    return case.ground_truth_disease in known_diseases


def has_strong_stepwise_support(result, diseases):
    """
    True only if the predicted top disease was supported by at least one
    disease_specific or confirmatory test during stepwise reasoning.
    """
    if not result.get("history"):
        return False

    top_disease_name = result["ranking"][0][0]
    top_disease = next((d for d in diseases if d.disease_name == top_disease_name), None)

    if top_disease is None:
        return False

    used_tests = [h["test"] for h in result["history"]]

    for test_name in used_tests:
        for rule in top_disease.recommended_lab_tests:
            if rule.test_name == test_name:
                stage = getattr(rule, "test_stage", "disease_specific")
                if stage in ["disease_specific", "confirmatory"]:
                    return True

    return False


def add_open_set_fields(result, known_case, diseases):
    """
    For known cases:
    - predicted label is the top-ranked KB disease
    - correctness means top-1 disease equals ground truth

    For unknown/out-of-scope cases:
    - predicted label becomes 'out_of_scope' if the best score is low
    - correctness means the system does NOT confidently force a known diagnosis
    """
    ranking = result["ranking"]
    top_disease, top_score = ranking[0]

    if known_case:
        result["predicted_label"] = top_disease
        result["open_set_correct"] = result["top1_correct"]
        result["case_type"] = "known"
    else:
        strong_support = has_strong_stepwise_support(result, diseases)

        if top_score < OUT_OF_SCOPE_SCORE_THRESHOLD or not strong_support:
            result["predicted_label"] = "out_of_scope"
            result["open_set_correct"] = True
        else:
            result["predicted_label"] = top_disease
            result["open_set_correct"] = False

    return result


def get_rank_of_truth(ranking, truth):
    """
    Return the 1-based rank of the true disease.
    """
    for i, (disease_name, _) in enumerate(ranking, start=1):
        if disease_name == truth:
            return i
    return None


def run_phenotype_only(case, diseases):
    scores = initial_scores(case, diseases)
    ranking = rank(scores)
    known_case = is_known_case(case, diseases)

    result = {
        "method": "phenotype_only",
        "ranking": ranking,
        "rank_of_truth": get_rank_of_truth(ranking, case.ground_truth_disease),
        "top1_correct": ranking[0][0] == case.ground_truth_disease,
        "num_tests_used": 0
    }

    return add_open_set_fields(result, known_case,diseases)


def run_all_tests(case, diseases):
    scores = initial_scores(case, diseases)

    for test_name, lab in case.labs_observed.items():
        scores = update(scores, diseases, test_name, lab.pattern)

    ranking = rank(scores)
    known_case = is_known_case(case, diseases)

    result = {
        "method": "all_tests",
        "ranking": ranking,
        "rank_of_truth": get_rank_of_truth(ranking, case.ground_truth_disease),
        "top1_correct": ranking[0][0] == case.ground_truth_disease,
        "num_tests_used": len(case.labs_observed)
    }

    return add_open_set_fields(result, known_case, diseases)

def run_stepwise(case, diseases, max_steps=10, confidence_threshold=2.0):
    """
    Stepwise lab-aware reasoning with realistic stopping rule.
    """
    scores = initial_scores(case, diseases)
    used = set()
    available_tests = set(case.labs_observed.keys())

    history = []
    stop_reason = None

    initial_ranking = rank(scores)

    if initial_ranking[0][0] == case.ground_truth_disease:
        tests_until_truth_top1 = 0
    else:
        tests_until_truth_top1 = None

    for i in range(max_steps):

        stop_now, stop_reason = should_stop_stepwise(
            scores, diseases, used, available_tests, confidence_threshold=confidence_threshold
        )
        if stop_now:
            break

        test = recommend_test(scores, diseases, used, available_tests)

        if not test:
            stop_reason = "no_tests_remaining"
            break

        choice_explanation = explain_test_choice(scores, diseases, test, used)

        observed_value = case.labs_observed[test].value
        observed_pattern = case.labs_observed[test].pattern

        rules_for_test = [
            rule
            for disease in diseases
            for rule in disease.recommended_lab_tests
            if rule.test_name == test
        ]

        stage_rank = {
            "screening": 0,
            "disease_specific": 1,
            "confirmatory": 2
        }

        if rules_for_test:
            best_rule = max(
                rules_for_test,
                key=lambda rule: stage_rank.get(getattr(rule, "test_stage", "disease_specific"), 1)
            )
            test_stage = getattr(best_rule, "test_stage", "disease_specific")
            test_role = getattr(best_rule, "role", "supporting")
        else:
            test_stage = "not_modeled"
            test_role = "not_modeled"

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
            "ranking_after_step": updated_ranking,
            "test_stage": test_stage,
            "test_role": test_role
        })

        if tests_until_truth_top1 is None and updated_ranking[0][0] == case.ground_truth_disease:
            tests_until_truth_top1 = len(used)

        if len(used) >= len(available_tests):
            stop_reason = "no_tests_remaining"
            break

    final_ranking = rank(scores)

    if stop_reason is None:
        if len(history) >= max_steps:
            stop_reason = "max_steps_reached"
        else:
            stop_reason = "completed"

    known_case = is_known_case(case, diseases)

    result = {
        "method": "stepwise",
        "ranking": final_ranking,
        "rank_of_truth": get_rank_of_truth(final_ranking, case.ground_truth_disease),
        "top1_correct": final_ranking[0][0] == case.ground_truth_disease,
        "num_tests_used": len(used),
        "tests_until_truth_top1": tests_until_truth_top1,
        "score_gap_at_stop": score_gap(final_ranking),
        "stop_reason": stop_reason,
        "history": history
    }

    return add_open_set_fields(result, known_case, diseases)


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
            "case_type": "known" if is_known_case(case, diseases) else "out_of_scope",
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
            "case_type",
            "phenotype_only_rank_of_truth",
            "phenotype_only_top1_correct",
            "all_tests_rank_of_truth",
            "all_tests_top1_correct",
            "all_tests_num_tests_used",
            "stepwise_rank_of_truth",
            "stepwise_top1_correct",
            "stepwise_predicted_label",
            "stepwise_open_set_correct",
            "stepwise_num_tests_used",
            "stepwise_tests_until_truth_top1",
            "stepwise_score_gap_at_stop",
            "stepwise_stop_reason"
        ])

        for r in results:
            writer.writerow([
                r["case_id"],
                r["ground_truth"],
                r["case_type"],
                r["phenotype_only"]["rank_of_truth"],
                r["phenotype_only"]["top1_correct"],
                r["all_tests"]["rank_of_truth"],
                r["all_tests"]["top1_correct"],
                r["all_tests"]["num_tests_used"],
                r["stepwise"]["rank_of_truth"],
                r["stepwise"]["top1_correct"],
                r["stepwise"]["predicted_label"],
                r["stepwise"]["open_set_correct"],
                r["stepwise"]["num_tests_used"],
                r["stepwise"]["tests_until_truth_top1"],
                r["stepwise"]["score_gap_at_stop"],
                r["stepwise"]["stop_reason"]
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
            "top_ranked_score_after_step",
            "test_stage",
            "test_role"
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
                    top_score,
                    h.get("test_stage", ""),
                    h.get("test_role", "")
                ])


def export_summary(results, output_csv="summary_results.csv"):
    n = len(results)

    known_results = [r for r in results if r["case_type"] == "known"]
    out_scope_results = [r for r in results if r["case_type"] == "out_of_scope"]

    phenotype_top1 = sum(1 for r in results if r["phenotype_only"]["top1_correct"])
    all_tests_top1 = sum(1 for r in results if r["all_tests"]["top1_correct"])
    stepwise_top1 = sum(1 for r in results if r["stepwise"]["top1_correct"])

    avg_all_tests_used = sum(r["all_tests"]["num_tests_used"] for r in results) / n
    avg_stepwise_used = sum(r["stepwise"]["num_tests_used"] for r in results) / n
    avg_stepwise_gap = sum(r["stepwise"]["score_gap_at_stop"] for r in results) / n

    stepwise_until_truth_values = [
        r["stepwise"]["tests_until_truth_top1"]
        for r in results
        if r["stepwise"]["tests_until_truth_top1"] is not None
    ]
    avg_stepwise_until_truth_top1 = (
        sum(stepwise_until_truth_values) / len(stepwise_until_truth_values)
        if stepwise_until_truth_values else None
    )

    difficult_cases = [r for r in results if not r["phenotype_only"]["top1_correct"]]
    num_difficult = len(difficult_cases)

    if num_difficult > 0:
        difficult_stepwise_top1 = sum(1 for r in difficult_cases if r["stepwise"]["top1_correct"])
        avg_difficult_tests = sum(r["stepwise"]["num_tests_used"] for r in difficult_cases) / num_difficult
        difficult_stepwise_accuracy = difficult_stepwise_top1 / num_difficult
    else:
        difficult_stepwise_accuracy = None
        avg_difficult_tests = None

    improved_cases = sum(
        1 for r in results
        if (not r["phenotype_only"]["top1_correct"]) and r["stepwise"]["top1_correct"]
    )

    stop_reason_counts = {}
    for r in results:
        reason = r["stepwise"]["stop_reason"]
        stop_reason_counts[reason] = stop_reason_counts.get(reason, 0) + 1

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow(["metric", "value"])

        writer.writerow(["num_known_cases", len(known_results)])
        writer.writerow(["num_out_of_scope_cases", len(out_scope_results)])

        if known_results:
            writer.writerow([
                "known_stepwise_top1_accuracy",
                sum(1 for r in known_results if r["stepwise"]["top1_correct"]) / len(known_results)
            ])

        if out_scope_results:
            writer.writerow([
                "out_of_scope_detection_accuracy",
                sum(1 for r in out_scope_results if r["stepwise"]["open_set_correct"]) / len(out_scope_results)
            ])

        # existing metrics
        writer.writerow(["num_cases", n])
        writer.writerow(["phenotype_only_top1_accuracy", phenotype_top1 / n])
        writer.writerow(["all_tests_top1_accuracy", all_tests_top1 / n])
        writer.writerow(["stepwise_top1_accuracy", stepwise_top1 / n])
        writer.writerow(["avg_all_tests_used", avg_all_tests_used])
        writer.writerow(["avg_stepwise_tests_used", avg_stepwise_used])
        writer.writerow(["avg_stepwise_score_gap_at_stop", avg_stepwise_gap])
        writer.writerow(["avg_stepwise_tests_until_truth_top1", avg_stepwise_until_truth_top1])
        writer.writerow(["num_difficult_cases", num_difficult])
        writer.writerow(["difficult_cases_stepwise_top1_accuracy", difficult_stepwise_accuracy])
        writer.writerow(["avg_stepwise_tests_used_difficult_cases", avg_difficult_tests])
        writer.writerow(["num_cases_improved_by_stepwise", improved_cases])
        writer.writerow([
            "cases_needing_more_than_1_test",
            sum(1 for r in results if r["stepwise"]["num_tests_used"] > 1)
        ])

        for reason, count in sorted(stop_reason_counts.items()):
            writer.writerow([f"stop_reason_{reason}", count])

def export_source_summary(results, output_csv="source_summary.csv"):
    """
    Summary grouped per held-out source.
    """
    grouped = defaultdict(list)
    for r in results:
        grouped[r["evaluation_source"]].append(r)

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow([
            "source_id",
            "num_cases",
            "phenotype_only_accuracy",
            "stepwise_accuracy",
            "avg_stepwise_tests"
        ])

        for source_id, cases in grouped.items():
            n = len(cases)

            phenotype_acc = sum(
                1 for r in cases if r["phenotype_only"]["top1_correct"]
            ) / n

            stepwise_acc = sum(
                1 for r in cases if r["stepwise"]["top1_correct"]
            ) / n

            avg_tests = sum(
                r["stepwise"]["num_tests_used"] for r in cases
            ) / n

            writer.writerow([
                source_id,
                n,
                phenotype_acc,
                stepwise_acc,
                avg_tests
            ])


def run_full_source_split_pipeline(cases, diseases):
    results = run_source_split_evaluation(cases, diseases)

    export_case_results(results, "source_case_results.csv")
    export_step_history(results, "source_step_history.csv")
    export_summary(results, "source_global_summary.csv")
    export_source_summary(results, "source_summary.csv")

    return results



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

    stop_reason_labels = {
    "no_tests_remaining": "No further reported tests available",
    "no_informative_tests_remaining": "No further informative modeled tests available",
    "confidence_threshold_reached": "Supported diagnosis reached",
    "clear_phenotype_only_result": "Phenotype-only evidence sufficient",
    "single_hypothesis_remaining": "Single hypothesis remaining",
    "max_steps_reached": "Maximum steps reached"
    }

    def short_name(name):
        return disease_alias.get(name, name)

    def format_ranking(ranking):
        lines = []
        for i, (name, score) in enumerate(ranking, start=1):
            lines.append(f"  {i}. {short_name(name)} ({score:.2f})")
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
    print("- tests are now staged as screening / disease-specific / confirmatory")
    print("- scores are rule-based comparison values, not probabilities")

    print("\nCurrent limitations:")
    print("- small manually curated dataset")
    print("- possible overlap between KB and evaluation sources")
    print("- phenotypes are now mapped to HPO IDs where available")
    print("- no full HPO ontology similarity yet; exact ID matching with label fallback is used")
    print("- lab values simplified to high/low/normal")
    print("- tie-breaking depends on disease order")
    print("- stopping rule uses score confidence / lack of informative tests")
    print("=" * 72)

    known_results = [r for r in results if r["case_type"] == "known"]
    out_scope_results = [r for r in results if r["case_type"] == "out_of_scope"]

    known_correct = sum(1 for r in known_results if r["stepwise"]["top1_correct"])
    out_scope_correct = sum(1 for r in out_scope_results if r["stepwise"]["open_set_correct"])
    overall_correct = sum(1 for r in results if r["stepwise"]["open_set_correct"])

    print("\nFINAL EVALUATION SUMMARY")
    print("-" * 72)
    print(f"Known unseen cases: {len(known_results)}")
    print(f"Out-of-scope cases: {len(out_scope_results)}")
    print(f"Known accuracy: {known_correct}/{len(known_results)}")
    print(f"Out-of-scope detection: {out_scope_correct}/{len(out_scope_results)}")
    print(f"Overall open-set correctness: {overall_correct}/{len(results)}")
    print("=" * 72)

    for r in results:

        shown_stop_reason = stop_reason_labels.get(
        r["stepwise"]["stop_reason"],
        r["stepwise"]["stop_reason"]
        )

        print(f"\nCASE: {r['case_id']} | Truth: {short_name(r['ground_truth'])} | Type: {r['case_type']}")

        print("Phenotype-only:")
        print(format_ranking(r["phenotype_only"]["ranking"]))

        print("Stepwise:")
        print(format_ranking(r["stepwise"]["ranking"]))

        tests_needed = r["stepwise"]["tests_until_truth_top1"]
        print(f"Tests until truth reaches rank 1: {tests_needed}")
        print(f"Stop reason: {shown_stop_reason}")
        print(f"Predicted label: {short_name(r['stepwise']['predicted_label'])}")
        print(f"Open-set correct: {r['stepwise']['open_set_correct']}")

        if r["stepwise"]["history"]:
            print("Step summary:")
            for h in r["stepwise"]["history"]:
                stage = h.get("test_stage", "")
                role = h.get("test_role", "")
                top_after = short_name(h["ranking_after_step"][0][0])

                reason = h["choice_explanation"]
                reason = reason.replace("distinguishes the top hypotheses: ", "")
                reason = reason.replace(" is modeled for ", ": ")
                reason = reason.replace(" but not for ", " vs ")
                reason = reason.replace(" is shared by both top hypotheses, but is still available as supporting evidence.", ": shared supporting evidence")

                print(
                    f"  Step {h['step']}: [{stage} / {role}] {h['test']} -> {h['observed_pattern']} | "
                    f"{top_after} now rank 1"
                )
                print(f"    {reason}")
        else:
            if r["stepwise"]["top1_correct"] and r["stepwise"]["rank_of_truth"] == 1 and len(r["stepwise"]["history"]) == 0:
                print("  Correct disease is ranked first, so no additional tests needed.")
            else:
                print("  No additional tests were selected before stopping.")
