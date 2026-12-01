# Build the poster and its figures.  `make` -> poster.pdf, fig_system.pdf, fig_timeline.pdf
FIGS = fig_system.pdf fig_timeline.pdf fig_system_simple.pdf

all: $(FIGS) img/qr_repo.pdf poster.pdf

img/qr_repo.pdf: figs_src/qr_repo.tex
	cd figs_src && pdflatex -interaction=nonstopmode qr_repo.tex
	cp figs_src/qr_repo.pdf $@

# numbers.tex is generated from the result CSVs
../report/tables/numbers.tex: ../scripts/table_to_tex.py ../results/summary/main_table.csv ../results/summary/model_table.csv
	cd .. && python scripts/table_to_tex.py

fig_%.pdf: figs_src/fig_%.tex figs_src/figstyle.tex
	cd figs_src && latexmk -pdf -interaction=nonstopmode -halt-on-error fig_$*.tex
	cp figs_src/fig_$*.pdf $@

poster.pdf: poster.tex $(FIGS) img/qr_repo.pdf ../report/tables/numbers.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error poster.tex
	cp poster.pdf poster_final.pdf

# v3: simpler poster (plain wording, 6 panels); v2 (poster_final.pdf) is the printed one
v3: fig_system_simple.pdf img/qr_repo.pdf
	cd .. && .venv/bin/python poster/figs_src/make_v3_figs.py
	latexmk -pdf -interaction=nonstopmode -halt-on-error poster_v3.tex

clean:
	latexmk -c poster.tex; cd figs_src && latexmk -c

.PHONY: all clean v3
