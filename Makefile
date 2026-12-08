.PHONY: install train test lint serve docker

install:   ## Install the package with dev tools
	pip install -e ".[dev]"

train:     ## Train, compare models and save the best one to models/
	hp-train

test:      ## Run the test suite with coverage
	pytest

lint:      ## Static checks
	ruff check .

serve:     ## Run the API locally on :8000
	gunicorn housing_price.wsgi:app --bind 0.0.0.0:8000 --reload

docker:    ## Build and run the container
	docker build -t housing-price . && docker run --rm -p 8000:8000 housing-price
