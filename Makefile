.PHONY: all data mine app

all: data mine

data:
	python scraper/fetch.py
	python scraper/clean.py

mine:
	python analysis/eda.py
	python analysis/mining.py
	python analysis/model.py
	python analysis/export.py
	python analysis/extra.py
	python analysis/web.py

app:
	python -m streamlit run app/app.py
