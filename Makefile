PYTHON_INTERPRETER := python3

.PHONY: run
run:
	$(PYTHON_INTERPRETER) -m src.main

.PHONY: clean
clean:
	find . -type f -name '*.pyc' -delete
	find . -type d -name '__pycache__' -delete
	find . -type d -name '.pytest_cache' -exec rm -rf {} +
	find . -type d -name 'checkpoints' -exec rm -rf {} +
	find . -type d -name 'figures' -exec rm -rf {} +

.PHONY: requirements
requirements:
	pip install -r requirements.txt

.PHONY: create_venv
create_venv:
	python3 -m venv venv
	./venv/bin/pip install --upgrade pip
	./venv/bin/pip install -r requirements.txt