"""WSGI entry point for gunicorn: ``gunicorn housing_price.wsgi:app``."""

import logging

from housing_price.app import create_app

logging.basicConfig(level=logging.INFO)
app = create_app()
