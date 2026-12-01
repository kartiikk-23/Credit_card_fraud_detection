"""Run the whole Part A pipeline end to end:  python -m src.run_all"""
from . import steps as st


def main():
    S = {}
    for f in [st.step1_eda, st.step2_split, st.step3_4_models, st.step4b_select, st.step6_threshold,
              st.step5_test, st.step6b_test_cost, st.step7_plots, st.step8_exports]:
        print(f"\n######## {f.__name__} ########")
        S = f(S)
    st.checklist()
    return S


if __name__ == "__main__":
    main()
