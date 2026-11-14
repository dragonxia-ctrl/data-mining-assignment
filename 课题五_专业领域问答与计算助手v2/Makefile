PY ?= C:/Users/joshu/anaconda3/envs/sem/python.exe

.PHONY: validate build test demo eval retrieval ablation robustness llm figures docs all clean

validate:
	$(PY) tools/validate_data.py

build:
	$(PY) main.py build

test:
	$(PY) -m unittest discover -s tests -v

demo:
	$(PY) main.py demo

eval:
	$(PY) eval/build_eval_set.py
	$(PY) eval/run_eval.py

retrieval:
	$(PY) eval/run_retrieval_eval.py

ablation:
	$(PY) eval/run_ablation.py

robustness:
	$(PY) eval/run_robustness.py

challenge:
	$(PY) eval/build_challenge_set.py
	$(PY) eval/run_challenge.py

llm:
	$(PY) eval/run_llm_baseline.py --mode both --sleep 0.1

figures:
	$(PY) tools/make_figures.py

docs:
	$(PY) tools/build_eval_record.py
	$(PY) tools/make_docx.py

all: validate build test demo eval challenge retrieval ablation robustness figures docs

clean:
	rm -rf src/__pycache__ tests/__pycache__ eval/__pycache__ tools/__pycache__
