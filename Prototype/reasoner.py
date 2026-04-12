from data_loader import normalize_text


def match(a, b):
    """
    Simple phenotype matching.

    this is still string-based, not HPO-based
    """
    a = normalize_text(a)
    b = normalize_text(b)
    return a in b or b in a


def initial_scores(case, diseases):
    """
    Build initial disease ranking from phenotypes only.

     scoring:
    - typical phenotype match = +0.5
    - discriminative phenotype match = +1.0

    """
    scores = {}

    for d in diseases:
        score = 0.0

        for p in d.typical_phenotypes_raw:
            if any(match(cp, p) for cp in case.phenotypes_raw):
                score += 0.5

        for p in d.discriminative_phenotypes_raw:
            if any(match(cp, p) for cp in case.phenotypes_raw):
                score += 1.0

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


def rule_role_weight(rule):
    """
    Primary tests should matter more than supporting tests.
    """
    if not rule:
        return 0.0
    return 1.5 if getattr(rule, "role", "supporting") == "primary" else 1.0


def test_selection_score_for_top_pair(test_name, d1, d2):
    """
    Score how useful a test is for distinguishing the current top 2 diseases.

    priorities:
    1. Best: both diseases model the test and expect different patterns
    2. Next best: only one disease models the test
    3. Worst: both diseases model the test and expect the same pattern

    Shared supporting tests should be strongly deprioritized.
    """
    r1 = get_rule_for_test(d1, test_name)
    r2 = get_rule_for_test(d2, test_name)

    score = 0.0

    if r1 and r2:
        # Strongly prefer tests with opposite expectations
        if r1.expected_pattern != r2.expected_pattern:
            score += 12.0
        else:
            # Shared same-pattern test: almost useless for discrimination
            score -= 5.0

    elif (r1 and not r2) or (r2 and not r1):
        # Good discriminative test: only one disease models it
        score += 8.0

    # Primary tests matter more
    score += rule_role_weight(r1)
    score += rule_role_weight(r2)

    return score


def recommend_test(scores, diseases, used, available_tests):
    """
    Recommend the next test.

    logic:
    - look at current top 2 diseases
    - consider only available + unused tests
    - strongly prefer differentiating tests
    - do NOT waste steps on shared same-pattern tests if anything better exists
    """
    ranking = rank(scores)
    names = [d[0] for d in ranking]

    if len(names) < 2:
        return None

    d1 = get_disease_by_name(diseases, names[0])
    d2 = get_disease_by_name(diseases, names[1])

    candidate_tests = set(
        [r.test_name for r in d1.recommended_lab_tests] +
        [r.test_name for r in d2.recommended_lab_tests]
    )

    candidate_tests = [t for t in candidate_tests if t not in used and t in available_tests]

    if not candidate_tests:
        return None

    scored_tests = []
    for test_name in candidate_tests:
        score = test_selection_score_for_top_pair(test_name, d1, d2)
        scored_tests.append((test_name, score))

    # Prefer only genuinely discriminative tests if they exist
    discriminative_tests = [(t, s) for t, s in scored_tests if s > 0]

    if discriminative_tests:
        discriminative_tests.sort(key=lambda x: (-x[1], x[0]))
        return discriminative_tests[0][0]

    # Fallback only if nothing discriminative exists
    scored_tests.sort(key=lambda x: (-x[1], x[0]))
    return scored_tests[0][0]


def explain_test_choice(scores, diseases, test_name):
    """
    Explain WHY the current test was selected.

    Short explanation focused on the current top 2 diseases.
    """
    ranking = rank(scores)
    names = [d[0] for d in ranking]

    if len(names) < 2:
        return f"'{test_name}' selected because only one disease remains under consideration."

    d1 = get_disease_by_name(diseases, names[0])
    d2 = get_disease_by_name(diseases, names[1])

    r1 = get_rule_for_test(d1, test_name)
    r2 = get_rule_for_test(d2, test_name)

    if r1 and r2:
        if r1.expected_pattern != r2.expected_pattern:
            return (
                f"'{test_name}' distinguishes the top hypotheses: "
                f"{d1.disease_name} expects '{r1.expected_pattern}', "
                f"{d2.disease_name} expects '{r2.expected_pattern}'."
            )
        return (
            f"'{test_name}' is shared by both top hypotheses, but is still available "
            f"as supporting evidence."
        )

    if r1 and not r2:
        return f"'{test_name}' is modeled for {d1.disease_name} but not for {d2.disease_name}."

    if r2 and not r1:
        return f"'{test_name}' is modeled for {d2.disease_name} but not for {d1.disease_name}."

    return f"'{test_name}' selected as an available informative test."


def explain_observed_result_against_top_hypotheses(scores, diseases, test_name, observed_pattern):
    """
    Explain how the observed result compares with the current top 2 diseases.
    """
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


def update(scores, diseases, test, observed):
    """
    Update disease scores after one observed lab result.

    logic:
    - unique matching evidence matters more than shared matching evidence
    - primary tests matter more than supporting tests
    - mismatches still penalize the disease

    """
    # Which diseases have a rule for this test?
    modeled_rules = []
    for d in diseases:
        rule = get_rule_for_test(d, test)
        if rule:
            modeled_rules.append((d, rule))

    # Which diseases match the observed pattern?
    matching_diseases = []
    for d, rule in modeled_rules:
        if rule.expected_pattern == observed:
            matching_diseases.append(d.disease_name)

    num_matching = len(matching_diseases)

    for d, rule in modeled_rules:
        role_weight = rule_role_weight(rule)

        if rule.expected_pattern == observed:
            # Stronger reward when the observed result is unique / more discriminative
            if num_matching == 1:
                scores[d.disease_name] += 3.0 * role_weight
            else:
                scores[d.disease_name] += 1.0 * role_weight
        else:
            # Penalize mismatch
            scores[d.disease_name] -= 1.0 * role_weight

    return scores