export PYTHONPATH := src
all: data train
data:
	python -m diabetes_risk.ingest
	python -m diabetes_risk.dataset
train:
	python -m diabetes_risk.train
	python -m diabetes_risk.figures
test:
	python -m pytest -q
app:
	streamlit run app/streamlit_app.py
