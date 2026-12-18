PYTHON ?= python3
PYTHONPATH_ENV := PYTHONPATH=src

.PHONY: test audit doctor reproduce e1 e2 e3 e4 workflow-demo clean

test:
	$(PYTHONPATH_ENV) $(PYTHON) -m pytest -q

audit:
	$(PYTHON) scripts/audit_release.py --root .

doctor:
	$(PYTHONPATH_ENV) $(PYTHON) -m lumifield.cli doctor

e1:
	$(PYTHONPATH_ENV) $(PYTHON) experiments/e1_determinism/run.py

e2:
	$(PYTHONPATH_ENV) $(PYTHON) experiments/e2_difficulty_traversability/run.py

e3:
	$(PYTHONPATH_ENV) $(PYTHON) experiments/e3_ablation/run.py

e4:
	$(PYTHONPATH_ENV) $(PYTHON) experiments/e4_embodied_tasks/run.py

reproduce: e1 e2 e3 e4

workflow-demo:
	$(PYTHONPATH_ENV) $(PYTHON) -m lumifield.cli workflow run workflows/alpine_agent_pipeline.yaml -o out/workflow_demo

clean:
	rm -rf out/ .pytest_cache/ build/ dist/
