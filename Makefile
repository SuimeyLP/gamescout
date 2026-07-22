.PHONY: install lint format run test dashboard
install:
	conda env create -f environment.yml || conda env update -f environment.yml --prune
lint:
	flake8 gamescout tests app
format:
	black gamescout tests app
run:
	python -m gamescout.main
test:
	pytest tests
dashboard:
	streamlit run app/dashboard.py
