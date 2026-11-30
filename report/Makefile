# Build the report.  `make` -> report.pdf  (copies the shared TikZ figures from ../poster)
FIGS = figures/fig_system.pdf figures/fig_timeline.pdf \
       figures/F1.pdf figures/F7.pdf

all: report.pdf

figures/fig_%.pdf: ../poster/fig_%.pdf
	mkdir -p figures
	cp $< $@

# session C's column-width result figures
figures/F%.pdf: ../figures/col/F%.pdf
	mkdir -p figures
	cp $< $@

tables/numbers.tex tables/main.tex tables/models.tex: ../scripts/table_to_tex.py ../results/summary/main_table.csv ../results/summary/model_table.csv ../results/summary/paired_tests.csv ../results/summary/ablation_table.csv ../results/summary/fast_model_table.csv ../results/summary/latency_table.csv
	cd .. && python scripts/table_to_tex.py

../poster/fig_%.pdf:
	$(MAKE) -C ../poster fig_$*.pdf

report.pdf: report.tex refs.bib $(FIGS) tables/numbers.tex tables/main.tex tables/models.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex

clean:
	latexmk -c report.tex

.PHONY: all clean
