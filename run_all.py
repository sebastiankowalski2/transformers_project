"""Uruchamia wszystkie eksperymenty po kolei.  python run_all.py [--quick]"""
import subprocess, sys
quick = ["--quick"] if "--quick" in sys.argv else []
steps = [("exp1_models_info.py", []), ("exp2_tokenization.py", []), ("exp3_tasks.py", []),
         ("exp4_qa_compare.py", []), ("exp5_attention.py", []), ("exp6_generation.py", quick),
         ("exp7_benchmark.py", quick)]
for script, args in steps:
    print(f"\n{'=' * 20} {script} {'=' * 20}", flush=True)
    subprocess.run([sys.executable, script, *args], check=True)
