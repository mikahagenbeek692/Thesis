from data_loader import normalize_text

MIN_TOP_SCORE_TO_DIAGNOSE = 3.0
MIN_SCORE_GAP_TO_DIAGNOSE = 1.0


def match_phenotype(case_phenotype, disease_phenotype):
    """
    HPO-based phenotype matching with safe fallback.

    Main logic:
    - exact HPO ID match if IDs are equal
    - fallback to normalized label containment for related labels
      such as 'dilated cardiomyopathy' and 'cardiomyopathy'
    """
    if case_phenotype.hpo_id and disease_phenotype.hpo_id:
        if case_phenotype.hpo_id == disease_phenotype.hpo_id:
            return True

    a = normalize_text(case_phenotype.label)
    b = normalize_text(disease_phenotype.label)

    return a in b or b in a


def initial_scores(case, diseases):
    """
    Build the initial disease ranking from phenotypes only.

    Scoring:
    - typical HPO phenotype match = +1
    - discriminative HPO phenotype match = +2
    """
    scores = {}

    for d in diseases:
        score = 0

        for p in d.typical_phenotypes:
            if any(match_phenotype(cp, p) for cp in case.phenotypes):
                score += 1

        for p in d.discriminative_phenotypes:
            if any(match_phenotype(cp, p) for cp in case.phenotypes):
                score += 2

        scores[d.disease_name] = score

    return scores


def rank(scores):
    """
    Sort diseases from highest score to lowest score.

    Tie-breaking:
    - alphabetical disease name
    """
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def get_disease_by_name(diseases, name):
    return next(d for d in diseases if d.disease_name == name)


def get_rule_for_test(disease, test_name):
    return next((r for r in disease.recommended_lab_tests if r.test_name == test_name), None)

def get_test_stage(rule):
    return getattr(rule, "test_stage", "disease_specific")


def get_best_stage_for_test(diseases, test_name):
    """
    If a test appears in multiple diseases, return the strongest stage.
    confirmatory > disease_specific > screening.
    """
    stage_rank = {
        "screening": 0,
        "disease_specific": 1,
        "confirmatory": 2
    }

    best_stage = "screening"
    best_value = -1

    for d in diseases:
        rule = get_rule_for_test(d, test_name)
        if rule:
            stage = get_test_stage(rule)
            value = stage_rank.get(stage, 1)
            if value > best_value:
                best_stage = stage
                best_value = value

    return best_stage


def available_confirmatory_test_for_top(scores, diseases, used, available_tests):
    """
    If the current top disease has an unused confirmatory test available
    in this case report, return it.
    """
    ranking = rank(scores)

    if not ranking:
        return None

    top_disease = get_disease_by_name(diseases, ranking[0][0])

    for rule in top_disease.recommended_lab_tests:
        if (
            get_test_stage(rule) == "confirmatory"
            and rule.test_name in available_tests
            and rule.test_name not in used
        ):
            return rule.test_name

    return None


def has_confirmatory_support_for_top(scores, diseases, used):
    ranking = rank(scores)

    if not ranking:
        return False

    top_disease = get_disease_by_name(diseases, ranking[0][0])

    for test_name in used:
        rule = get_rule_for_test(top_disease, test_name)
        if rule and get_test_stage(rule) == "confirmatory":
            return True

    return False

def get_candidate_diseases(scores, diseases, threshold=0.5, min_candidates=3):
    """
    Return candidate diseases for next-test selection.

    Logic:
    - always include at least the top 2 diseases
    - also include any extra diseases within a small score margin of the top score

    This prevents tied / near-tied diseases from being ignored,
    while also avoiding over-narrowing after one test.
    """
    ranking = rank(scores)

    if not ranking:
        return []

    top_score = ranking[0][1]

    # start with top 2 always
    candidate_names = [name for name, _ in ranking[:min_candidates]]

    # add near-top diseases
    for name, score in ranking[min_candidates:]:
        if (top_score - score) <= threshold:
            candidate_names.append(name)

    # remove duplicates while keeping order
    seen = set()
    candidate_names = [n for n in candidate_names if not (n in seen or seen.add(n))]

    return [get_disease_by_name(diseases, name) for name in candidate_names]


def rule_role_weight(rule):
    """
    Primary tests should matter more than supporting tests.
    """
    if not rule:
        return 0.0
    return 1.5 if getattr(rule, "role", "supporting") == "primary" else 1.0


def stage_preference_bonus(rule, num_used, scores=None):
    """
    Soft stage preference:
    - first test: prefer screening unless phenotype evidence is already strong
    - second test: prefer disease-specific
    - later: prefer confirmatory
    """
    if not rule:
        return 0.0

    stage = get_test_stage(rule)

    phenotype_gap = 0.0
    if scores is not None:
        phenotype_gap = score_gap(rank(scores))

    if num_used == 0:
        if stage == "screening":
            return 1.5

        if stage == "disease_specific":
            # Allow direct disease-specific testing only if phenotypes already narrow the diagnosis.
            if phenotype_gap >= 2.0:
                return 1.25
            return 0.25

        if stage == "confirmatory":
            # Avoid jumping straight to confirmatory unless phenotype evidence is very strong.
            if phenotype_gap >= 2.0:
                return 0.75
            return -1.0

    if num_used == 1:
        if stage == "disease_specific":
            return 1.5
        if stage == "confirmatory":
            return 1.25
        if stage == "screening":
            return 0.25

    if stage == "confirmatory":
        return 2.0
    if stage == "disease_specific":
        return 1.0
    if stage == "screening":
        return 0.0

    return 0.0


def current_diagnostic_phase(scores, used):
    """
    Determine which type of test should be preferred next.
    """
    ranking = rank(scores)
    gap = score_gap(ranking)

    if len(used) == 0:
        return "screening"

    if gap < MIN_SCORE_GAP_TO_DIAGNOSE:
        return "disease_specific"

    return "confirmatory"



def stage_allowed(stage, phase):
    """
    Hard gate for staged workflow.
    """
    if phase == "screening":
        return stage in ["screening", "disease_specific"]

    if phase == "disease_specific":
        return stage in ["disease_specific", "confirmatory", "screening"]

    if phase == "confirmatory":
        return stage in ["confirmatory", "disease_specific"]

    return True

def test_selection_score_for_top_pair(test_name, d1, d2, num_used):
    """
    Score how useful a test is for distinguishing the current top 2 diseases.
    """
    r1 = get_rule_for_test(d1, test_name)
    r2 = get_rule_for_test(d2, test_name)

    score = 0.0

    if r1 and r2:
        if r1.expected_pattern != r2.expected_pattern:
            score += 8.0
        else:
            score -= 5.0
    elif (r1 and not r2) or (r2 and not r1):
        score += 5.0

    score += rule_role_weight(r1)
    score += rule_role_weight(r2)

    score += stage_preference_bonus(r1, num_used)
    score += stage_preference_bonus(r2, num_used)

    return score


def recommend_test(scores, diseases, used, available_tests):
    """
    Recommend the next test.

    Use:
    - top 2 diseases always
    - plus any other diseases close to the top score
    """
    candidate_diseases = diseases

    if len(candidate_diseases) < 2:
        return None

    candidate_tests = set()
    for d in candidate_diseases:
        candidate_tests.update(r.test_name for r in d.recommended_lab_tests)

    candidate_tests = [t for t in candidate_tests if t not in used and t in available_tests]

    if not candidate_tests:
        return None

    # If the system is already close to a diagnosis and a confirmatory test
    # for the top disease is available, perform it before final stopping.
    ranking = rank(scores)
    gap = score_gap(ranking)

    if ranking:
        top_score = ranking[0][1]
        confirmatory_test = available_confirmatory_test_for_top(
            scores, diseases, used, available_tests
        )

        if (
            confirmatory_test
            and len(used) > 0
            and top_score >= MIN_TOP_SCORE_TO_DIAGNOSE
            and gap >= MIN_SCORE_GAP_TO_DIAGNOSE
        ):
            return confirmatory_test

    num_used = len(used)
    phase = current_diagnostic_phase(scores, used)
    scored_tests = []

    for test_name in candidate_tests:
        test_score = 0.0

        test_stage = "screening"
        test_stage_value = -1

        for d in candidate_diseases:
            r = get_rule_for_test(d, test_name)
            if r:
                stage = getattr(r, "test_stage", "disease_specific")
                value = {"screening": 0, "disease_specific": 1, "confirmatory": 2}.get(stage, 1)
                if value > test_stage_value:
                    test_stage = stage
                    test_stage_value = value

        if not stage_allowed(test_stage, phase):
            continue

        rules = [get_rule_for_test(d, test_name) for d in candidate_diseases]
        rules = [r for r in rules if r is not None]

        if len(rules) == 1:
            test_score += 8.0
        elif len(rules) >= 2:
            expected_patterns = {r.expected_pattern for r in rules}
            if len(expected_patterns) > 1:
                test_score += 12.0
            else:
                test_score -= 5.0

        for r in rules:
            test_score += rule_role_weight(r)
            test_score += stage_preference_bonus(r, num_used, scores)

        scored_tests.append((test_name, test_score))

    if not scored_tests:
        return None
    
    discriminative_tests = [(t, s) for t, s in scored_tests if s > 0]

    if discriminative_tests:
        discriminative_tests.sort(key=lambda x: (-x[1], x[0]))
        return discriminative_tests[0][0]

    scored_tests.sort(key=lambda x: (-x[1], x[0]))
    return scored_tests[0][0]


def explain_test_choice(scores, diseases, test_name, used=None):
    """
    Explain WHY the current test was selected.
    """
    candidate_diseases = get_candidate_diseases(scores, diseases, threshold=0.5)

    if not candidate_diseases:
        stage = get_best_stage_for_test(diseases, test_name)
        return f"[{stage}] '{test_name}' was selected because it is available and provides the strongest remaining modeled evidence."

    disease_names = [d.disease_name for d in candidate_diseases]
    rules = [(d, get_rule_for_test(d, test_name)) for d in candidate_diseases]
    rules = [(d, r) for d, r in rules if r is not None]

    if not rules:
        return f"'{test_name}' selected as an available informative test."

    stage = getattr(rules[0][1], "test_stage", "disease_specific")
    stage_text = f"[{stage}] "

    if len(rules) == 1:
        return f"{stage_text}'{test_name}' is modeled for {rules[0][0].disease_name} but not for the other near-top diseases."

    expected_patterns = {r.expected_pattern for _, r in rules}

    if len(expected_patterns) > 1:
        pattern_text = ", ".join(
            f"{d.disease_name}='{r.expected_pattern}'" for d, r in rules
        )
        return f"{stage_text}'{test_name}' distinguishes the near-top hypotheses: {pattern_text}."

    return f"{stage_text}'{test_name}' is shared across the near-top hypotheses ({', '.join(disease_names)}), but is still available as supporting evidence."


def explain_observed_result_against_top_hypotheses(scores, diseases, test_name, observed_pattern):
    ranking = rank(scores)
    names = [d[0] for d in ranking]

    if len(names) < 2:
        return f"Observed '{test_name} = {observed_pattern}'."

    d1 = get_disease_by_name(diseases, names[0])
    d2 = get_disease_by_name(diseases, names[1])

    r1 = get_rule_for_test(d1, test_name)
    r2 = get_rule_for_test(d2, test_name)

    exp1 = r1.expected_pattern if r1 else "not modeled"
    exp2 = r2.expected_pattern if r2 else "not modeled"

    return (
        f"Observed '{test_name} = {observed_pattern}'. "
        f"{d1.disease_name} expects '{exp1}', "
        f"{d2.disease_name} expects '{exp2}'."
    )


def best_remaining_test_score(scores, diseases, used, available_tests):
    candidate_diseases = diseases

    if len(candidate_diseases) < 2:
        return None

    candidate_tests = set()
    for d in candidate_diseases:
        candidate_tests.update(r.test_name for r in d.recommended_lab_tests)

    candidate_tests = [t for t in candidate_tests if t not in used and t in available_tests]

    if not candidate_tests:
        return None

    num_used = len(used)
    phase = current_diagnostic_phase(scores, used)
    test_scores = []

    for test_name in candidate_tests:
        score = 0.0

        rules = [get_rule_for_test(d, test_name) for d in candidate_diseases]
        rules = [r for r in rules if r is not None]

        if len(rules) == 1:
            score += 8.0
        elif len(rules) >= 2:
            expected_patterns = {r.expected_pattern for r in rules}
            if len(expected_patterns) > 1:
                score += 12.0
            else:
                score -= 5.0

        for r in rules:
            score += rule_role_weight(r)
            score += stage_preference_bonus(r, num_used, scores)

        test_scores.append(score)

    return max(test_scores) if test_scores else None


def score_gap(ranking):
    if len(ranking) < 2:
        return float("inf")
    return ranking[0][1] - ranking[1][1]


def has_strong_lab_support_for_top_disease(scores, diseases, used):
    """
    Only allow confidence-threshold stopping if the current top disease
    has already been supported by at least one disease_specific or confirmatory test.

    This prevents stopping after only broad screening evidence.
    """
    ranking = rank(scores)

    if not ranking:
        return False

    top_disease = get_disease_by_name(diseases, ranking[0][0])

    for test_name in used:
        rule = get_rule_for_test(top_disease, test_name)

        if not rule:
            continue

        stage = getattr(rule, "test_stage", "disease_specific")

        if stage in ["disease_specific", "confirmatory"]:
            return True

    return False


def should_stop_stepwise(scores, diseases, used, available_tests, confidence_threshold=2.0):
    """
    Realistic stopping rule:
    - clear phenotype-only result
    - confidence threshold reached
    - no tests remain
    - no discriminative tests remain
    """
    ranking = rank(scores)

    if len(ranking) < 2:
        return True, "single_hypothesis_remaining"

    top_score = ranking[0][1]
    second_score = ranking[1][1]
    gap = score_gap(ranking)

    best_test_score = best_remaining_test_score(scores, diseases, used, available_tests)

    if best_test_score is None:
        return True, "no_tests_remaining"

    if best_test_score <= 0:
        return True, "no_informative_tests_remaining"

    if len(used) == 0:
        first_place_count = sum(1 for _, s in ranking if s == top_score)
        if top_score >= 1.0 and second_score == 0 and first_place_count == 1:
            return True, "clear_phenotype_only_result"
        return False, None

    if (
        top_score >= MIN_TOP_SCORE_TO_DIAGNOSE
        and gap >= MIN_SCORE_GAP_TO_DIAGNOSE
        and has_strong_lab_support_for_top_disease(scores, diseases, used)
    ):
        pending_confirmatory = available_confirmatory_test_for_top(
            scores, diseases, used, available_tests
        )

        if pending_confirmatory:
            return False, None

        return True, "confidence_threshold_reached"

    return False, None

def update(scores, diseases, test, observed):
    """
    Update disease scores after one observed lab result.

    logic:
    - unique matching evidence matters more than shared matching evidence
    - primary tests matter more than supporting tests
    - mismatches still penalize the disease
    """
    modeled_rules = []
    for d in diseases:
        rule = get_rule_for_test(d, test)
        if rule:
            modeled_rules.append((d, rule))

    matching_diseases = []
    for d, rule in modeled_rules:
        if rule.expected_pattern == observed:
            matching_diseases.append(d.disease_name)

    num_matching = len(matching_diseases)

    for d, rule in modeled_rules:
        role_weight = rule_role_weight(rule)

        if rule.expected_pattern == observed:
            stage = get_test_stage(rule)

            stage_weight = 1.0
            if stage == "disease_specific":
                stage_weight = 1.2
            elif stage == "confirmatory":
                stage_weight = 1.5

            if num_matching == 1:
                scores[d.disease_name] += 3.0 * role_weight * stage_weight
            else:
                scores[d.disease_name] += 1.0 * role_weight * stage_weight

    return scores

def mismatch_penalty(rule):
    stage = getattr(rule, "test_stage", "disease_specific")

    if stage == "screening":
        return 0.5
    if stage == "disease_specific":
        return 1.0
    if stage == "confirmatory":
        return 1.5
    return 1.0
