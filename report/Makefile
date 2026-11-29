# Build the report.  `make` -> report.pdf  (copies the shared TikZ figures from ../poster)
FIGS = figures/fig_system.pdf figures/fig_timeline.pdf

all: report.pdf

figures/fig_%.pdf: ../poster/fig_%.pdf
	mkdir -p figures
	cp $< $@

../poster/fig_%.pdf:
	$(MAKE) -C ../poster fig_$*.pdf

report.pdf: report.tex refs.bib $(FIGS)
	latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex

clean:
	latexmk -c report.tex

.PHONY: all clean
