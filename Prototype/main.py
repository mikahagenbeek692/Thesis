from data_loader import load_kb, load_cases
from experiment import (
    run_all_experiments,
    export_case_results,
    export_step_history,
    export_summary,
    print_readable_report,
    run_full_source_split_pipeline
)

cases_known_KB = load_cases("Prototype/cases/cases_kb_known.json")
cases_known = load_cases("Prototype/cases/cases_known_unseen_eval.json")
cases_unknown = load_cases("Prototype/cases/cases_unknown_out_of_scope_eval.json")

cases = cases_known + cases_unknown 
kb = load_kb("Prototype/KB.json")

print("Loaded diseases:")
for d in kb:
    print("-", d.disease_name)

print("\nLoaded cases:")
for c in cases:
    print("-", c.case_id)

print("\nTotal diseases:", len(kb))
print("Total cases:", len(cases))
print()

results = run_full_source_split_pipeline(cases, kb)

print_readable_report(results)

print("\nDone. Results exported to:")
print("- source_case_results.csv")
print("- source_step_history.csv")
print("- source_summary.csv")
print("- source_global_summary.csv")
