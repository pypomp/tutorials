default: pdf-docs

pdf-docs: ms.pdf

PDFLATEX = pdflatex
BIBTEX = bibtex
MAKEIDX = makeindex
RM = rm -f
CP = cp

REXE = R --vanilla
RCMD = $(REXE) CMD
RSCRIPT = Rscript --vanilla

VENV_DIR = ../.venv
PYTHON = python3.14
PIP = $(VENV_DIR)/bin/pip
VENV_PYTHON = $(VENV_DIR)/bin/python
SOURCE = source

# Use the environment managed by the parent uv project for Quarto execution.
export QUARTO_PYTHON ?= $(abspath $(VENV_PYTHON))

.PHONY: venv quant arxiv

# Fetch the pypomp/quant benchmark results at the commit pinned by the
# submodule. To use newer results, check out a new commit in quant/ and
# commit the updated submodule pointer.
quant:
	git submodule update --init quant

ms.pdf: references.bib jmlr-template.tex custom_commands.tex | quant

%.pdf: %.qmd
	quarto render "$*.qmd" --to pdf

%.pdf: %.tex
	$(PDFLATEX) $*
	-$(BIBTEX) $*
	$(PDFLATEX) $*
	$(PDFLATEX) $*

%.tex: %.qmd
	quarto render "$*.qmd" --to latex

%.so: %.c
	$(RCMD) SHLIB -o $*.so $*.c
	$(RM) $*.o

%.tex: %.Rnw
	$(RSCRIPT) -e "library(knitr); knit(\"$*.Rnw\")"

%.R: %.Rnw
	$(RSCRIPT) -e "library(knitr); purl(\"$*.Rnw\")"

%.idx: %.tex
	-$(LATEX) $*

%.ind: %.idx
	$(MAKEIDX) $*

%.pdf: %.eps
	$(EPSTOPDF) $*.eps --outfile=$*.pdf

clean:
	$(RM) *.log *.blg *.ilg *.aux *.lof *.lot *.toc *.idx
	$(RM) *.ttt *.fff *.out *.nav *.snm 
	$(RM) *.o *.so
	$(RM) *.brf
	$(RM) Rplots.ps Rplots.pdf

fresh: clean
	$(RM) *.ps *.bbl *.ind *.dvi 
	$(RM) -r cache/* figure/*

skip_code:
	quarto render ms.qmd --to pdf --no-execute

arxiv: ms.pdf
	$(PDFLATEX) ms
	$(BIBTEX) ms
	$(PDFLATEX) ms
	$(PDFLATEX) ms
	tar -czvf arxiv-submission.tar.gz \
		ms.tex \
		ms.bbl \
		jmlr2e.sty \
		custom_commands.tex \
		ms_files/figure-pdf/*.pdf

# Create or sync virtual Python environment
venv:
	@echo "Synchronizing virtual environment with uv..."
	uv sync --project ..
	@echo "Dependencies installed."




