from data_loader import load_kb, load_cases
from experiment import (
    run_all_experiments,
    export_case_results,
    export_step_history,
    export_summary,
    print_readable_report
)

kb = load_kb("Prototype\\KB.json")
cases = load_cases("Prototype\\cases.json")

print("Loaded diseases:")
for d in kb:
    print("-", d.disease_name)

print("\nLoaded cases:")
for c in cases:
    print("-", c.case_id)

print("\nTotal diseases:", len(kb))
print("Total cases:", len(cases))
print()

results = run_all_experiments(cases, kb)

print_readable_report(results)

export_case_results(results, "case_results.csv")
export_step_history(results, "step_history.csv")
export_summary(results, "summary_results.csv")

print("\nDone. Results exported to:")
print("- case_results.csv")
print("- step_history.csv")
print("- summary_results.csv")
