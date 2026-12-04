"""Run all data steps in order. Safe to rerun: extraction skips files already present."""
import step1_unzip
import step2_index
import step3_clean
import step4_validate

if __name__ == "__main__":
    for step in (step1_unzip, step2_index, step3_clean, step4_validate):
        print(f"\n=== {step.__name__} ===")
        step.main()
