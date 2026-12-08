.PHONY: setup data train eval run api

setup:
	pip install -r requirements.txt

data:
	python -m data.prepare_data

train:
	python -m src.train

eval:
	python -m src.evaluate

run:
	streamlit run app/streamlit_app.py

api:
	uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
