# Build the poster and its figures.  `make` -> poster.pdf, fig_system.pdf, fig_timeline.pdf
FIGS = fig_system.pdf fig_timeline.pdf

all: $(FIGS) poster.pdf

fig_%.pdf: figs_src/fig_%.tex figs_src/figstyle.tex
	cd figs_src && latexmk -pdf -interaction=nonstopmode -halt-on-error fig_$*.tex
	cp figs_src/fig_$*.pdf $@

poster.pdf: poster.tex $(FIGS)
	latexmk -pdf -interaction=nonstopmode -halt-on-error poster.tex

clean:
	latexmk -c poster.tex; cd figs_src && latexmk -c

.PHONY: all clean
